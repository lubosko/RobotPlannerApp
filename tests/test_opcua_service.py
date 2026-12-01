"""Vision stage 4 B on the server: the OPC UA bridge (docs/VISION_TOOLS.md).

The licence gate of stage 4 A was removed on 2026-11-24 (user decision: OPC UA is free).
"""

import io
import json
import threading
import time
import unittest
from unittest import mock

from robot_planner.opcua_service import reason_code
from tests import test_path_commands as base
from tests import test_vision_service as service

BLOB = {"type": "blob"}


class ReasonCodeTests(unittest.TestCase):
    def test_reason_code_order(self):
        self.assertEqual(reason_code({"ok": True}), 0)
        self.assertEqual(reason_code({"ok": False, "reasons": ["PART_NG"],
                                      "part_reasons": [["CODE_MISMATCH", "WRONG_COLOR"]]}), 5)
        self.assertEqual(reason_code({"ok": False, "reasons": ["COUNT_LOW"]}), 2)
        self.assertEqual(reason_code({"ok": False, "reasons": ["PART_NG"], "part_reasons": [["INVALIDATED"]]}), 9)


class FakeWorker:
    """Stands in for the opcua_worker process: records what the server sends."""

    def __init__(self):
        self.stdin = io.StringIO()

    def poll(self):
        return None

    def wait(self, timeout=None):
        return 0

    def kill(self):
        pass

    def sent(self):
        return [json.loads(line) for line in self.stdin.getvalue().splitlines()]


def fields(answer, *names):
    return {name: answer[name] for name in names}


class OpcuaServiceTests(unittest.TestCase):
    setUp = service.VisionServiceTests.setUp
    command = service.VisionServiceTests.command

    def prepare(self):
        core = service.VisionServiceTests.prepare(self)
        # Commands start the worker on a background thread; the tests call
        # _opcua_sync themselves so nothing races with them.
        core._opcua_sync_later = lambda: None
        return core

    def test_no_licence_remains(self):
        self.prepare()
        state = self.client.get("/api/v1/state").json()
        self.assertNotIn("licences", state)
        refused = self.command("licence.activate", {"code": "BetaTesterPlan"}, 422)
        self.assertEqual(refused["detail"], "UNKNOWN_ACTION")

    def test_settings_validation_and_password_never_returned(self):
        core = self.prepare()
        saved = self.command("outputs.opcua.save", {"enabled": True, "host": "0.0.0.0", "port": 4841,
                                                     "username": "plc", "password": "secret-123"})
        self.assertEqual(fields(saved, "enabled", "host", "port", "username", "password_set"),
                         {"enabled": True, "host": "0.0.0.0", "port": 4841, "username": "plc", "password_set": True})
        state = self.client.get("/api/v1/state").json()
        self.assertNotIn("secret-123", json.dumps(state))
        self.assertEqual(state["opcua"]["status"], "starting")
        kept = self.command("outputs.opcua.save", {"port": 4842})
        self.assertTrue(kept["password_set"])
        self.assertEqual(core._opcua_settings()["password"], "secret-123")
        for bad in ({"port": 80}, {"host": "::1"}, {"host": "plc.local"}, {"enabled": "yes"},
                    {"username": "plc", "password": "short"}, {"username": "x" * 41, "password": "secret-123"}):
            refused = self.command("outputs.opcua.save", bad, 422)
            self.assertEqual(refused["detail"], "OPCUA_SETTINGS_INVALID", bad)
        cleared = self.command("outputs.opcua.save", {"username": None})
        self.assertFalse(cleared["password_set"])

    def test_the_worker_starts_when_enabled(self):
        core = self.prepare()
        started = []
        core._opcua_start = lambda settings: started.append(settings)
        core._opcua_sync()
        self.assertEqual((core.opcua_state()["status"], started), ("off", []))
        self.command("outputs.opcua.save", {"enabled": True})
        core._opcua_sync()
        self.assertEqual(len(started), 1)

    def test_concurrent_syncs_start_one_worker(self):
        # End-to-end check 2026-11-24: the start-up thread and a second sync
        # started two workers; the second failed on the bound port.
        core = self.prepare()
        self.command("outputs.opcua.save", {"enabled": True})
        started = []

        def start(settings):
            time.sleep(0.2)
            started.append(settings)
            core.opcua_runtime = {"status": "running", "settings": settings}
            core.opcua_process = FakeWorker()

        core._opcua_start = start
        threads = [threading.Thread(target=core._opcua_sync) for _ in range(3)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        self.assertEqual(len(started), 1)
        core.opcua_process = None

    def test_program_numbers_are_unique(self):
        self.prepare()
        first = self.command("vision.save", {"name": "A", "locator": BLOB, "program_number": 3, "capture": "current"})
        self.assertEqual((first["program_number"], first["capture"]), (3, "current"))
        refused = self.command("vision.save", {"name": "B", "locator": BLOB, "program_number": 3}, 409)
        self.assertEqual(refused["detail"], "VISION_PROGRAM_NUMBER_TAKEN")
        again = self.command("vision.save", {"id": first["id"], "base_revision": 1, "name": "A", "locator": BLOB})
        self.assertEqual((again["program_number"], again["capture"]), (3, "current"))
        self.assertEqual(self.command("vision.save", {"name": "C", "locator": BLOB})["capture"], "inspect_a")
        bad = self.command("vision.save", {"name": "D", "locator": BLOB, "program_number": 100}, 422)
        self.assertEqual(bad["detail"], "VISION_REQUEST_INVALID")

    def checked(self, core, program):
        core.opcua_process = worker = FakeWorker()
        core.opcua_write_lock = threading.Lock()
        core.opcua_runtime = {"status": "running", "checks": 0, "ignored": 0}
        core._opcua_check(7, program)
        return worker.sent()

    def test_a_trigger_runs_the_process_and_answers_the_worker(self):
        core = self.prepare()
        children = [{"type": "barcode_2d", "name": "Code", "found": True, "text": "RP-1", "format": "QRCode"}]
        self.found = [dict(service.PART, children=children)]
        self.command("vision.save", {"name": "Labels", "locator": BLOB, "program_number": 5, "capture": "current",
                                     "child_tools": [{"type": "barcode_2d", "name": "Code",
                                                      "window": {"center_px": [1, 1], "size_px": [50, 50]},
                                                      "parent_ref": {"center_px": [1, 1]},
                                                      "params": {"formats": ["qr"]}}],
                                     "judgment": {"codes": [{"tool": "Code", "mode": "exact", "value": "RP-1"}]}})
        captured = {"asset_id": base.ASSET, "bundle": "x", "capture": {}}
        core._capture_physical = lambda location: captured
        sent = self.checked(core, 5)
        self.assertEqual(sent[0]["cmd"], "result")
        result = sent[0]
        self.assertEqual((result["seq"], result["ok"], result["reason_code"], result["count"]), (7, True, 0, 1))
        self.assertEqual((result["model_id"], result["code_text"], result["inspection_id"]), (2, "RP-1", 1))
        self.assertEqual((result["x_mm"], result["y_mm"]), (0.0, 0.0))
        event = [e for e in core.database.events(0, 100000) if e["type"] == "VisionPlcCheck"][-1]["payload"]
        self.assertEqual((event["program"], event["ok"], event["inspection_id"]), (5, True, 1))
        self.assertEqual(core.opcua_state()["last_result"]["code_text"], "RP-1")
        self.found = [dict(service.PART, children=[dict(children[0], text="RP-2")])]
        sent = self.checked(core, 5)
        self.assertEqual((sent[0]["ok"], sent[0]["reason_code"], sent[0]["inspection_id"]), (False, 8, 2))

    def test_errors_reach_the_plc_as_codes(self):
        core = self.prepare()
        self.assertEqual(self.checked(core, 9), [{"cmd": "error", "seq": 7, "error_code": 1}])
        self.command("vision.save", {"name": "A", "locator": BLOB, "program_number": 9})

        def not_there(p):
            raise base.base.Rejected("INSPECT_A_POSE_REQUIRED") if hasattr(base.base, "Rejected") else ValueError()

        core._ai_at_inspect_a = not_there
        self.assertEqual(self.checked(core, 9)[0]["error_code"], 2)
        core._ai_at_inspect_a = lambda p: base.CELL
        core._capture_physical = mock.Mock(side_effect=RuntimeError("camera"))
        self.assertEqual(self.checked(core, 9)[0]["error_code"], 3)
        core._capture_physical = lambda location: {"asset_id": base.ASSET, "bundle": "x", "capture": {}}
        core._vision_find = mock.Mock(side_effect=RuntimeError("worker"))
        self.assertEqual(self.checked(core, 9)[0]["error_code"], 4)


if __name__ == "__main__":
    unittest.main()
