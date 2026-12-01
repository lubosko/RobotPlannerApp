"""Exercise the standalone OPC UA worker through pipes and a loopback PLC."""

import asyncio
import json
from pathlib import Path
import queue
import socket
import subprocess
import sys
import tempfile
import threading
import time
import unittest

try:
    from asyncua import Client, ua
except Exception as error:
    Client = None
    ASYNCUA_ERROR = f"{type(error).__name__}: {error}"
else:
    ASYNCUA_ERROR = ""


ROOT = Path(__file__).resolve().parents[1]
NAMESPACE = "urn:robot-planner:vision"
EXPECTED_TYPES = {
    "Program": "Int16", "Trigger": "Boolean", "Ready": "Boolean", "Busy": "Boolean",
    "Done": "Boolean", "ResultOK": "Boolean", "ResultNG": "Boolean", "ReasonCode": "Int16",
    "Count": "Int16", "ModelID": "Int16", "ColorID": "Int16", "CodeText": "String",
    "LengthMm": "Float", "Xmm": "Float", "Ymm": "Float", "AngleDeg": "Float",
    "InspectionId": "UInt32", "Heartbeat": "UInt32", "ErrorCode": "Int16",
    "TriggersIgnored": "UInt32",
}
RESULT = {
    "cmd": "result", "ok": True, "reason_code": 0, "count": 2, "model_id": 7,
    "color_id": 3, "code_text": "part-42", "length_mm": 12.5, "x_mm": 120.25,
    "y_mm": -31.5, "angle_deg": 45.5, "inspection_id": 123456,
}


class WorkerProcess:
    def __init__(self, **config):
        self.events = queue.Queue()
        self.stderr = tempfile.TemporaryFile(mode="w+b")
        self.process = subprocess.Popen(
            [sys.executable, "-u", str(ROOT / "robot_planner/opcua_worker.py")],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self.stderr,
            text=True, encoding="utf-8", cwd=ROOT,
        )
        self.reader = threading.Thread(target=self.read_events, daemon=True)
        self.reader.start()
        self.send({"cmd": "config", "host": "127.0.0.1", "namespace": NAMESPACE, **config})

    def read_events(self):
        for line in self.process.stdout:
            try:
                self.events.put(json.loads(line))
            except ValueError:
                self.events.put({"invalid_stdout": line})
        self.events.put({"eof": True})

    def send(self, message):
        self.process.stdin.write(json.dumps(message) + "\n")
        self.process.stdin.flush()

    async def event(self, name, timeout=12):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            try:
                event = self.events.get_nowait()
            except queue.Empty:
                await asyncio.sleep(0.01)
                continue
            if event.get("event") != name:
                raise AssertionError(f"Expected {name}, received {event}; stderr: {self.diagnostics()}")
            return event
        raise AssertionError(f"Timed out waiting for {name}; stderr: {self.diagnostics()}")

    def diagnostics(self):
        self.stderr.seek(0)
        return self.stderr.read().decode("utf-8", errors="replace")

    def cleanup(self):
        if self.process.poll() is None:
            try:
                self.send({"cmd": "stop"})
                self.process.wait(timeout=5)
            except (OSError, subprocess.TimeoutExpired):
                self.process.kill()
                self.process.wait(timeout=5)
        self.process.stdin.close()
        self.reader.join(timeout=2)
        self.process.stdout.close()
        self.stderr.close()


@unittest.skipIf(Client is None, "asyncua is unavailable: " + ASYNCUA_ERROR)
class OpcuaWorkerTests(unittest.IsolatedAsyncioTestCase):
    async def start(self, **config):
        with socket.socket() as probe:
            probe.bind(("127.0.0.1", 0))
            port = probe.getsockname()[1]
        worker = WorkerProcess(port=port, **config)
        self.addCleanup(worker.cleanup)
        started = await worker.event("started")
        self.assertEqual(started, {"event": "started", "endpoint": f"opc.tcp://127.0.0.1:{port}"})
        return worker, started["endpoint"]

    async def nodes(self, client):
        index = await client.get_namespace_index(NAMESPACE)
        vision = await client.nodes.objects.get_child([f"{index}:Vision"])
        return {name: await vision.get_child([f"{index}:{name}"]) for name in EXPECTED_TYPES}

    async def wait_value(self, node, expected, timeout=4):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            value = await node.read_value()
            if value == expected:
                return
            await asyncio.sleep(0.01)
        self.fail(f"{node}: expected {expected!r}, received {value!r}")

    async def ready(self, worker, nodes):
        worker.send({"cmd": "ready", "ready": True})
        await self.wait_value(nodes["Ready"], True)

    async def trigger(self, worker, nodes, program=12):
        await nodes["Program"].write_value(program, ua.VariantType.Int16)
        await nodes["Trigger"].write_value(True)
        event = await worker.event("trigger")
        self.assertEqual(event["program"], program)
        self.assertIsInstance(event["seq"], int)
        self.assertTrue(await nodes["Busy"].read_value())
        self.assertFalse(await nodes["Ready"].read_value())
        self.assertFalse(await nodes["Done"].read_value())
        return event["seq"]

    async def test_started_nodes_and_ready(self):
        worker, endpoint = await self.start()
        async with Client(endpoint) as client:
            nodes = await self.nodes(client)
            for name, node in nodes.items():
                self.assertEqual(await node.read_data_type_as_variant_type(),
                                 getattr(ua.VariantType, EXPECTED_TYPES[name]), name)
            self.assertFalse(await nodes["Ready"].read_value())
            await self.ready(worker, nodes)
            worker.send({"cmd": "ready", "ready": False})
            await self.wait_value(nodes["Ready"], False)

    async def test_full_handshake_and_publication_order(self):
        worker, endpoint = await self.start()
        async with Client(endpoint) as client:
            nodes = await self.nodes(client)
            await self.ready(worker, nodes)
            seq = await self.trigger(worker, nodes)
            worker.send({**RESULT, "seq": seq})
            await self.wait_value(nodes["Done"], True)
            await self.wait_value(nodes["Busy"], False)
            await self.wait_value(nodes["Ready"], True)
            expected = {"ResultOK": True, "ResultNG": False, "ReasonCode": 0, "Count": 2,
                        "ModelID": 7, "ColorID": 3, "CodeText": "part-42", "LengthMm": 12.5,
                        "Xmm": 120.25, "Ymm": -31.5, "AngleDeg": 45.5,
                        "InspectionId": 123456, "ErrorCode": 0}
            done = await nodes["Done"].read_data_value()
            busy = await nodes["Busy"].read_data_value()
            for name, value in expected.items():
                actual = await nodes[name].read_data_value()
                self.assertEqual(actual.Value.Value, value, name)
                self.assertLessEqual(actual.SourceTimestamp, done.SourceTimestamp, name)
            self.assertLessEqual(done.SourceTimestamp, busy.SourceTimestamp)
            await nodes["Trigger"].write_value(False)
            await self.wait_value(nodes["Done"], False)
            seq2 = await self.trigger(worker, nodes)
            self.assertGreater(seq2, seq)
            for name in expected:
                empty = "" if name == "CodeText" else 0
                self.assertEqual(await nodes[name].read_value(), empty, name)
            worker.send({**RESULT, "seq": seq2, "ok": False, "reason_code": 5, "inspection_id": 123457})
            await self.wait_value(nodes["Done"], True)
            self.assertFalse(await nodes["ResultOK"].read_value())
            self.assertTrue(await nodes["ResultNG"].read_value())
            self.assertEqual(await nodes["ReasonCode"].read_value(), 5)

    async def test_error_has_no_verdict(self):
        worker, endpoint = await self.start()
        async with Client(endpoint) as client:
            nodes = await self.nodes(client)
            await self.ready(worker, nodes)
            seq = await self.trigger(worker, nodes)
            worker.send({"cmd": "error", "seq": seq, "error_code": 3})
            await self.wait_value(nodes["Done"], True)
            await self.wait_value(nodes["Busy"], False)
            self.assertFalse(await nodes["ResultOK"].read_value())
            self.assertFalse(await nodes["ResultNG"].read_value())
            self.assertEqual(await nodes["ErrorCode"].read_value(), 3)
            self.assertEqual(await nodes["InspectionId"].read_value(), 0)

    async def test_trigger_while_not_ready(self):
        worker, endpoint = await self.start()
        async with Client(endpoint) as client:
            nodes = await self.nodes(client)
            await nodes["Trigger"].write_value(True)
            await self.wait_value(nodes["Done"], True)
            self.assertEqual(await nodes["ErrorCode"].read_value(), 1)
            self.assertFalse(await nodes["Busy"].read_value())
            self.assertFalse(await nodes["ResultOK"].read_value())
            self.assertFalse(await nodes["ResultNG"].read_value())
            await nodes["Trigger"].write_value(False)
            await self.wait_value(nodes["Done"], False)

    async def test_busy_trigger_is_counted_and_not_started(self):
        worker, endpoint = await self.start()
        async with Client(endpoint) as client:
            nodes = await self.nodes(client)
            await self.ready(worker, nodes)
            seq = await self.trigger(worker, nodes)
            await nodes["Program"].write_value(29, ua.VariantType.Int16)
            await client.write_values([nodes["Trigger"], nodes["Trigger"]], [False, True])
            self.assertEqual(await worker.event("ignored_trigger"),
                             {"event": "ignored_trigger", "program": 29})
            self.assertEqual(await nodes["TriggersIgnored"].read_value(), 1)
            self.assertTrue(await nodes["Busy"].read_value())
            worker.send({**RESULT, "seq": seq})
            await self.wait_value(nodes["Done"], True)

    async def test_quick_pulse_and_program_order(self):
        worker, endpoint = await self.start()
        async with Client(endpoint) as client:
            nodes = await self.nodes(client)
            await self.ready(worker, nodes)
            # A single Write service produces a pulse with no client-side delay,
            # then changes Program before any publishing interval could elapse.
            await client.write_values(
                [nodes["Program"], nodes["Trigger"], nodes["Trigger"], nodes["Program"]],
                [ua.Variant(21, ua.VariantType.Int16), True, False, ua.Variant(22, ua.VariantType.Int16)])
            event = await worker.event("trigger")
            self.assertEqual(event["program"], 21)
            self.assertFalse(await nodes["Trigger"].read_value())
            self.assertTrue(await nodes["Busy"].read_value())
            worker.send({**RESULT, "seq": event["seq"]})
            await self.wait_value(nodes["Done"], True)

    async def test_stale_and_duplicate_responses_are_ignored(self):
        worker, endpoint = await self.start()
        async with Client(endpoint) as client:
            nodes = await self.nodes(client)
            await self.ready(worker, nodes)
            seq = await self.trigger(worker, nodes)
            worker.send({**RESULT, "seq": seq + 1})
            worker.send({"cmd": "ready", "ready": False})
            # The matching response is the only one allowed to publish results.
            await asyncio.sleep(0.1)
            self.assertTrue(await nodes["Busy"].read_value())
            self.assertFalse(await nodes["Done"].read_value())
            self.assertEqual(await nodes["InspectionId"].read_value(), 0)
            worker.send({**RESULT, "seq": seq})
            await self.wait_value(nodes["Done"], True)
            worker.send({"cmd": "error", "seq": seq, "error_code": 9})
            worker.send({"cmd": "ready", "ready": True})
            await self.wait_value(nodes["Ready"], True)
            self.assertEqual(await nodes["ErrorCode"].read_value(), 0)
            self.assertTrue(await nodes["ResultOK"].read_value())

    async def test_heartbeat_increases(self):
        _, endpoint = await self.start()
        async with Client(endpoint) as client:
            nodes = await self.nodes(client)
            initial = await nodes["Heartbeat"].read_value()
            await asyncio.sleep(1.2)
            self.assertGreater(await nodes["Heartbeat"].read_value(), initial)

    async def test_all_outputs_refuse_client_writes(self):
        _, endpoint = await self.start()
        async with Client(endpoint) as client:
            nodes = await self.nodes(client)
            for name, node in nodes.items():
                if name in ("Program", "Trigger"):
                    continue
                with self.subTest(node=name):
                    value = await node.read_value()
                    with self.assertRaises(ua.UaStatusCodeError) as caught:
                        await node.write_value(value, getattr(ua.VariantType, EXPECTED_TYPES[name]))
                    self.assertEqual(caught.exception.code, ua.StatusCodes.BadUserAccessDenied)

    async def test_username_login_and_no_admin_bypass(self):
        _, endpoint = await self.start(username="admin", password="test-password")
        client = Client(endpoint)
        client.set_user("admin")
        client.set_password("test-password")
        async with client:
            nodes = await self.nodes(client)
            await nodes["Program"].write_value(8, ua.VariantType.Int16)
            with self.assertRaises(ua.UaStatusCodeError):
                await nodes["ResultOK"].write_value(True)
        for username, password in (("admin", "wrong-password"), ("other", "test-password"), (None, None)):
            with self.subTest(username=username, password=password):
                rejected = Client(endpoint)
                if username is not None:
                    rejected.set_user(username)
                    rejected.set_password(password)
                with self.assertRaises(ua.UaStatusCodeError):
                    async with rejected:
                        self.fail("Invalid credentials unexpectedly connected")

    async def assert_clean_exit(self, worker):
        started = time.monotonic()
        code = await asyncio.to_thread(worker.process.wait, timeout=5)
        self.assertEqual(code, 0, worker.diagnostics())
        self.assertLess(time.monotonic() - started, 5)
        worker.reader.join(timeout=1)
        remaining = []
        while not worker.events.empty():
            remaining.append(worker.events.get_nowait())
        self.assertEqual(remaining, [{"eof": True}])
        diagnostics = worker.diagnostics()
        self.assertNotIn("Task was destroyed", diagnostics)
        self.assertNotIn("never awaited", diagnostics)
        self.assertNotIn("Traceback", diagnostics)

    async def test_stop_exits_with_stdin_still_open(self):
        worker, endpoint = await self.start()
        # Stop during an active check and with a connected PLC.
        async with Client(endpoint) as client:
            nodes = await self.nodes(client)
            await self.ready(worker, nodes)
            await self.trigger(worker, nodes)
            worker.send({"cmd": "stop"})
            await self.assert_clean_exit(worker)

    async def test_stdin_close_exits(self):
        worker, _ = await self.start()
        worker.process.stdin.close()
        await self.assert_clean_exit(worker)

    async def test_bound_port_reports_failed_and_exit_one(self):
        with socket.socket() as occupied:
            if hasattr(socket, "SO_EXCLUSIVEADDRUSE"):
                occupied.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
            occupied.bind(("127.0.0.1", 0))
            occupied.listen()
            worker = WorkerProcess(port=occupied.getsockname()[1])
            self.addCleanup(worker.cleanup)
            failed = await worker.event("failed")
            self.assertIsInstance(failed["error"], str)
            self.assertTrue(failed["error"])
            self.assertEqual(await asyncio.to_thread(worker.process.wait, timeout=5), 1)


if __name__ == "__main__":
    unittest.main()
