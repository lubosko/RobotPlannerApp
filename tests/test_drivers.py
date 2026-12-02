"""Host discovery and protocol tests using only local synthetic processes."""

from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import time
import unittest
from unittest.mock import patch
import uuid

from robot_planner.core import Rejected
from robot_planner.drivers import DriverHost


ROOT = Path(__file__).resolve().parent.parent
FAKE = ROOT / "driver_kit" / "tests" / "fake_driver"
DESCRIPTION = {
    "protocol": 1, "driver": {"id": "test-camera", "version": "1.0.0"},
    "capabilities": {"acquisition": "snapshot", "color": True, "depth": True,
                     "ir": False, "confidence": False,
                     "averaging": {"supported": False, "default_frames": 1, "max_frames": 1},
                     "working_range_mm": {"min": 1, "max": 1000},
                     "typical_capture_ms": 1, "open_timeout_ms": 60,
                     "capture_timeout_ms": 10, "idle_close_s": None,
                     "depth_noise_mm_at": None},
    "settings_schema": {},
}


class DriverTests(unittest.TestCase):
    def setUp(self):
        # Inherit the Windows parent ACL instead of tempfile's special 0o700 ACL.
        self.scratch = ROOT / "tmp" / ("driver-host-" + uuid.uuid4().hex)
        self.scratch.mkdir(parents=True, mode=0o777 if os.name == "nt" else 0o700)
        self.addCleanup(self.remove_scratch)
        self.environment = patch.dict(os.environ, {
            "ROBOT_PLANNER_DRIVER_PYTHON": sys.executable,
            "ROBOT_PLANNER_CAMERA_PYTHON": "",
        })
        self.environment.start()
        self.addCleanup(self.environment.stop)
        self.locations = [self.scratch / str(index) for index in range(4)]
        for location in self.locations:
            location.mkdir()
        self.host = self.new_host()

    def remove_scratch(self):
        resolved = self.scratch.resolve()
        if not resolved.is_relative_to((ROOT / "tmp").resolve()):
            raise AssertionError("Scratch cleanup escaped the test workspace")
        shutil.rmtree(resolved)

    def new_host(self, **kwargs):
        options = dict(data_root=self.scratch / "data",
                       env_drivers_dir=self.locations[0],
                       program_data_drivers_dir=self.locations[1],
                       installed_drivers_dir=self.locations[2],
                       source_drivers_dir=self.locations[3],
                       camera_runtime_config=self.scratch / "camera-runtime.json")
        options.update(kwargs)
        host = DriverHost(**options)
        self.addCleanup(host.shutdown)
        return host

    def manifest(self, location=0, folder_name="camera", **changes):
        folder = self.locations[location] / folder_name
        folder.mkdir()
        value = {"manifest": 1, "kind": "camera", "id": "test-camera", "name": "Test camera",
                 "vendor": "Host tests", "version": "1.0.0", "protocol": 1,
                 "licence": "Apache-2.0", "command": ["{python}", "{dir}/driver.py"]}
        value.update(changes)
        self.write_manifest(folder, value)
        return folder

    @staticmethod
    def write_manifest(folder, value):
        (folder / "driver.json").write_text(json.dumps(value), encoding="utf-8")

    def script(self, behavior="", *, description=None, before="", after=""):
        folder = self.locations[0] / "camera"
        if not folder.exists():
            folder = self.manifest()
        description = deepcopy(description or DESCRIPTION)
        source = "\n".join([
            "import json, os, sys, time", "from pathlib import Path",
            "description = " + repr(description), before,
            "for line in sys.stdin:",
            "    request = json.loads(line)",
            "    op, params = request['op'], request['params']",
            "    with (Path(os.environ['ROBOT_PLANNER_DRIVER_DATA']) / 'events.jsonl').open('a') as events:",
            "        events.write(json.dumps({'id': request['id'], 'op': op, 'pid': os.getpid()}) + '\\n')",
            "    result = description if op == 'describe' else {}",
            "    answer = {'id': request['id'], 'ok': True, 'result': result}",
            *["    " + line for line in behavior.splitlines()],
            "    print(json.dumps(answer), flush=True)",
            after,
        ])
        (folder / "driver.py").write_text(source, encoding="utf-8")
        self.host.scan()
        return self.host.session("test-camera")

    def events(self):
        path = self.scratch / "data/driver-data/test-camera/events.jsonl"
        return [json.loads(line) for line in path.read_text().splitlines()]

    def assert_rejected(self, code, callback, status=503):
        with self.assertRaises(Rejected) as caught:
            callback()
        self.assertEqual((caught.exception.code, caught.exception.status), (code, status))
        return caught.exception

    def test_discovery_order_versions_and_equal_version_priority(self):
        self.manifest(0, version="1.9.0")
        winner = self.manifest(1, version="1.10.0")
        self.manifest(2, version="1.10.0")
        self.manifest(3, version="1.0.0")
        records = self.host.scan()
        self.assertEqual([Path(item["path"]).parent.parent for item in records], self.locations)
        self.assertEqual([item["state"] for item in records], ["shadowed", "active", "shadowed", "shadowed"])
        self.assertTrue(all(item["reason"] for item in records if item["state"] == "shadowed"))
        self.assertEqual(self.host.camera_drivers()[0]["path"], str(winner / "driver.json"))
        records[1]["manifest"]["id"] = "mutated"
        self.assertEqual(self.host.camera_drivers()[0]["manifest"]["id"], "test-camera")

    def test_environment_location_and_deduplicated_roots(self):
        self.manifest()
        with patch.dict(os.environ, {"ROBOT_PLANNER_DRIVERS_DIR": str(self.locations[0])}):
            host = self.new_host(env_drivers_dir=None, installed_drivers_dir=self.locations[0])
            self.assertEqual(len(host.scan()), 1)

    def test_missing_driver(self):
        self.assertEqual(self.host.camera_drivers(), [])
        self.assert_rejected("CAMERA_DRIVER_NOT_FOUND", lambda: self.host.session("missing"))

    def test_invalid_manifest_reasons(self):
        cases = [
            ({"manifest": True}, "manifest must be an integer"),
            ({"manifest": 2}, "manifest must equal 1"),
            ({"kind": "plugin"}, "kind must equal camera"),
            ({"id": "Bad"}, "id must contain"),
            ({"name": None}, "name must be"),
            ({"vendor": ""}, "vendor must be"),
            ({"version": "1.0"}, "version must be"),
            ({"licence": 1}, "licence must be"),
            ({"protocol": True}, "protocol must be an integer"),
            ({"protocol": 2}, "protocol must equal 1"),
            ({"command": []}, "command must be"),
            ({"command": [1]}, "command must be"),
            ({"runtime": "../python.exe"}, "runtime must be"),
            ({"models": "camera"}, "models must be"),
            ({"pythonpath": [1]}, "pythonpath must be"),
            ({"pythonpath": ["absent"]}, "pythonpath entry must be"),
            ({"files": []}, "files must be"),
            ({"files": {"../escape": "0" * 64}}, "files path must stay"),
            ({"files": {"driver.py": "bad"}}, "files checksum must be"),
            ({"files": {"absent": "0" * 64}}, "absent"),
        ]
        for index, (changes, reason) in enumerate(cases):
            self.manifest(folder_name=f"invalid-{index}", **changes)
        records = self.host.scan()
        by_folder = {Path(record["path"]).parent.name: record for record in records}
        for index, (changes, reason) in enumerate(cases):
            with self.subTest(changes=changes):
                record = by_folder[f"invalid-{index}"]
                self.assertEqual(record["state"], "invalid")
                self.assertIn(reason, record["reason"])
                expected = "CAMERA_DRIVER_PROTOCOL_UNSUPPORTED" if changes.get("protocol") == 2 else "CAMERA_DRIVER_INVALID"
                self.assertEqual(record["code"], expected)

    def test_missing_required_fields_and_unreadable_json(self):
        folder = self.manifest()
        original = json.loads((folder / "driver.json").read_text())
        for field in original:
            with self.subTest(field=field):
                value = dict(original)
                del value[field]
                self.write_manifest(folder, value)
                self.assertEqual(self.host.scan()[0]["state"], "invalid")
        for text in ("not JSON", "[]", '{"manifest": NaN}'):
            (folder / "driver.json").write_text(text)
            self.assertEqual(self.host.scan()[0]["state"], "invalid")

    def test_checksum_and_recheck_before_launch(self):
        folder = self.manifest(files={"driver.py": hashlib.sha256(b"original").hexdigest()})
        (folder / "driver.py").write_bytes(b"original")
        session = self.host.session("test-camera")
        (folder / "driver.py").write_bytes(b"changed")
        error = self.assert_rejected("CAMERA_DRIVER_INVALID", session.describe)
        self.assertIn("checksum mismatch", error.detail)
        self.assertIsNone(session._process)
        self.assertEqual(self.host.scan()[0]["state"], "invalid")
        self.assert_rejected("CAMERA_DRIVER_INVALID", lambda: self.host.session("test-camera"))

    def test_changed_manifest_requires_rescan(self):
        session = self.script()
        folder = Path(session.record["path"]).parent
        manifest = json.loads((folder / "driver.json").read_text())
        manifest["name"] = "Changed"
        self.write_manifest(folder, manifest)
        self.assert_rejected("CAMERA_DRIVER_INVALID", session.describe)
        self.host.scan()
        self.assertIsNot(self.host.session("test-camera"), session)

    def test_protocol_unsupported_is_preserved_for_invalid_selection(self):
        self.manifest(protocol=2)
        self.assert_rejected("CAMERA_DRIVER_PROTOCOL_UNSUPPORTED", lambda: self.host.session("test-camera"))

    def test_python_resolution_precedence(self):
        folder = self.manifest(runtime="private-python.exe")
        manifest = json.loads((folder / "driver.json").read_text())
        private = folder / "private-python.exe"
        private.write_bytes(b"candidate")
        self.assertEqual(self.host._python(manifest, folder), str(private))
        private.unlink()
        self.assertEqual(self.host._python(manifest, folder), str(Path(sys.executable).resolve()))
        with patch.dict(os.environ, {"ROBOT_PLANNER_DRIVER_PYTHON": "missing", "ROBOT_PLANNER_CAMERA_PYTHON": sys.executable}):
            self.assertEqual(self.host._python(manifest, folder), str(Path(sys.executable).resolve()))
        try:
            relative = os.path.relpath(sys.executable, self.scratch)
        except ValueError:
            # Python and the checkout are on different drives (GitHub runner:
            # C: and D:), so no relative path exists to test.
            return
        self.host.camera_runtime_config.write_text(json.dumps({"python": relative}))
        with patch.dict(os.environ, {"ROBOT_PLANNER_DRIVER_PYTHON": "missing"}):
            self.assertEqual(self.host._python(manifest, folder), str(Path(sys.executable).resolve()))
            self.host.camera_runtime_config.write_text("bad JSON")
            self.assert_rejected("CAMERA_DRIVER_INVALID", lambda: self.host._python(manifest, folder))

    def test_pythonpath_environment_working_directory_and_stderr_append(self):
        session = self.script("if op == 'list_devices':\n    answer['result'] = {'cwd': os.getcwd(), 'python': sys.executable, 'data': os.environ['ROBOT_PLANNER_DRIVER_DATA'], 'licence': os.environ['ROBOT_PLANNER_LICENCE_DIR'], 'marker': __import__('host_marker').VALUE}",
                              before="print('driver diagnostic', file=sys.stderr, flush=True)")
        folder = Path(session.record["path"]).parent
        library = folder / "library"
        library.mkdir()
        (library / "host_marker.py").write_text("VALUE = 'imported through PYTHONPATH'\n")
        manifest = session.record["manifest"]
        manifest["pythonpath"] = ["library"]
        self.write_manifest(folder, manifest)
        self.host.scan()
        session = self.host.session("test-camera")
        result = session.list_devices()
        self.assertEqual(Path(result["cwd"]), folder)
        self.assertEqual(Path(result["python"]), Path(sys.executable))
        self.assertEqual(result["marker"], "imported through PYTHONPATH")
        self.assertEqual(Path(result["data"]), self.scratch / "data/driver-data/test-camera")
        self.assertEqual(Path(result["licence"]), self.scratch / "data/licences")
        session.shutdown()
        session.describe()
        session.shutdown()
        log = Path(result["data"]) / "driver.log"
        self.assertEqual(log.read_text().count("driver diagnostic"), 2)

    def test_fake_driver_full_operations_and_bundle(self):
        folder = self.manifest(id="synthetic-camera", version="0.1.0",
                               pythonpath=[os.path.relpath(ROOT / "driver_kit", self.locations[0] / "camera")])
        for name in ("driver.py", "implementation.py"):
            shutil.copyfile(FAKE / name, folder / name)
        session = self.host.session("synthetic-camera")
        self.assertIs(session, self.host.session("synthetic-camera"))
        self.assertEqual(session.describe()["driver"]["id"], "synthetic-camera")
        self.assertTrue(session.list_devices()["devices"][0]["licensed"])
        self.assertEqual(session.open("FAKE-001")["device"]["serial"], "FAKE-001")
        self.assertEqual(session.set_settings({"color": {"exposure": 31}})["camera_settings"]["applied"]["color"]["exposure"], 31)
        self.assertEqual(session.get_settings()["camera_settings"]["applied"]["color"]["exposure"], 31)
        output = self.scratch / "capture.rgbd"
        result = session.capture(output, {"color": {"exposure": 32}}, 2)
        self.assertEqual(Path(result["report"]), output / "report.json")
        self.assertIsNone(session._idle_timer)
        self.assert_rejected("CAMERA_SETTINGS_INVALID", lambda: session.set_settings({"color": {"exposure": 1000}}), 422)
        self.assertEqual(session.close(), {})
        process = session._process
        self.assertIsNone(process.poll())
        session.shutdown()
        self.assertEqual(process.returncode, 0)
        log = self.scratch / "data/driver-data/synthetic-camera/driver.log"
        self.assertIn("fake SDK native stdout garbage", log.read_text())

    def test_malformed_protocol_kills_driver(self):
        cases = [
            "answer['id'] += 1", "answer['id'] = True", "answer['ok'] = 1",
            "answer['result'] = []", "answer = []",
            "print('garbage', flush=True); time.sleep(30)",
            "sys.stdout.buffer.write(b'\\xff\\n'); sys.stdout.flush(); time.sleep(30)",
            "answer = {'id': request['id'], 'ok': False, 'error': {'code': 'BAD', 'message': 'bad'}}",
        ]
        for behavior in cases:
            with self.subTest(behavior=behavior):
                session = self.script(behavior)
                self.assert_rejected("CAMERA_DRIVER_PROTOCOL_ERROR", session.describe)
                self.assertIsNone(session._process)

    def test_bad_describe_capabilities_and_protocol(self):
        for field, value in (("capture_timeout_ms", 0), ("open_timeout_ms", True), ("idle_close_s", -1)):
            with self.subTest(field=field):
                description = deepcopy(DESCRIPTION)
                description["capabilities"][field] = value
                session = self.script(description=description)
                self.assert_rejected("CAMERA_DRIVER_PROTOCOL_ERROR", session.describe)
        description = deepcopy(DESCRIPTION)
        description["protocol"] = 2
        session = self.script(description=description)
        self.assert_rejected("CAMERA_DRIVER_PROTOCOL_UNSUPPORTED", session.describe)

    def test_hanging_request_timeout_kills_process(self):
        session = self.script("time.sleep(30)")
        with patch.object(session, "SIMPLE_TIMEOUT_S", 0.1):
            self.assert_rejected("CAMERA_TIMEOUT", session.describe, 504)
        self.assertIsNone(session._process)

    def test_open_timeout_and_capture_extra_second(self):
        session = self.script("if op in ('open', 'capture'):\n    time.sleep(30)")
        session.describe()
        process = session._process
        start = time.monotonic()
        self.assert_rejected("CAMERA_TIMEOUT", session.open, 504)
        self.assertLess(time.monotonic() - start, 1)
        self.assertIsNotNone(process.poll())
        session.describe()
        process = session._process
        start = time.monotonic()
        self.assert_rejected("CAMERA_TIMEOUT", lambda: session.capture(self.scratch / "out"), 504)
        elapsed = time.monotonic() - start
        self.assertGreaterEqual(elapsed, 1)
        self.assertLess(elapsed, 3)
        self.assertIsNotNone(process.poll())

    def test_fatal_restarts_only_for_next_request(self):
        session = self.script("if op == 'open':\n    answer = {'id': request['id'], 'ok': False, 'error': {'code': 'DEVICE_LOST', 'message': 'lost', 'fatal': True}}")
        session.describe()
        process = session._process
        self.assert_rejected("CAMERA_DEVICE_LOST", session.open)
        self.assertIsNotNone(process.poll())
        self.assertIsNone(session._process)
        self.assertEqual([event["op"] for event in self.events()], ["describe", "open"])
        session.list_devices()
        self.assertNotEqual(session._process.pid, process.pid)
        self.assertEqual([event["op"] for event in self.events()], ["describe", "open", "describe", "list_devices"])
        ids = [event["id"] for event in self.events()]
        self.assertEqual(ids, sorted(set(ids)))

    def test_driver_error_statuses_and_details(self):
        session = self.script("if op == 'open':\n    answer = {'id': request['id'], 'ok': False, 'error': {'code': params['serial'], 'message': 'test detail', 'fatal': False}}")
        for code, status in (("REQUEST_INVALID", 422), ("SETTINGS_INVALID", 422), ("OUTPUT_INVALID", 422),
                             ("DEVICE_AMBIGUOUS", 409), ("DEVICE_BUSY", 409), ("LICENCE_REQUIRED", 403),
                             ("LICENCE_INVALID", 403), ("CAPTURE_TIMEOUT", 504), ("SDK_MISSING", 503),
                             ("DEVICE_NOT_FOUND", 503), ("INTERNAL", 503), ("VENDOR_ERROR", 503)):
            with self.subTest(code=code):
                error = self.assert_rejected("CAMERA_" + code, lambda: session.open(code), status)
                self.assertEqual(error.detail["message"], "test detail")
                self.assertIsNotNone(session._process)

    def test_exit_and_start_failure(self):
        session = self.script("sys.exit(7)")
        self.assert_rejected("CAMERA_DRIVER_EXITED", session.describe)
        folder = Path(session.record["path"]).parent
        manifest = session.record["manifest"]
        manifest["command"] = [str(folder / "does-not-exist.exe")]
        self.write_manifest(folder, manifest)
        self.host.scan()
        self.assert_rejected("CAMERA_DRIVER_EXITED", self.host.session("test-camera").describe)

    def test_idle_close_keeps_process_and_requests_postpone_it(self):
        description = deepcopy(DESCRIPTION)
        description["capabilities"]["idle_close_s"] = 0.15
        session = self.script(description=description)
        session.open()
        process = session._process
        time.sleep(0.09)
        session.get_settings()
        time.sleep(0.09)
        self.assertNotIn("close", [event["op"] for event in self.events()])
        deadline = time.monotonic() + 2
        while session._opened and time.monotonic() < deadline:
            time.sleep(0.02)
        self.assertFalse(session._opened)
        self.assertIs(session._process, process)
        self.assertIsNone(process.poll())
        self.assertEqual([event["op"] for event in self.events()].count("close"), 1)

    def test_concurrent_requests_are_serialized(self):
        session = self.script("if op == 'list_devices':\n    time.sleep(0.03)")
        with ThreadPoolExecutor(max_workers=4) as executor:
            results = list(executor.map(lambda _: session.list_devices(), range(8)))
        self.assertEqual(results, [{}] * 8)
        self.assertEqual([event["id"] for event in self.events()], list(range(1, 10)))

    def test_invalid_bundle_and_report_path_escape(self):
        session = self.script("if op == 'capture':\n    output = Path(params['output'])\n    output.mkdir()\n    (output / 'report.json').write_text('{}')\n    answer['result'] = {'report': str(output / 'report.json')}")
        error = self.assert_rejected("CAMERA_BUNDLE_INVALID", lambda: session.capture(self.scratch / "invalid"))
        self.assertTrue(any(problem["code"] == "BUNDLE_NOT_PASSED" for problem in error.detail))
        for report in (str(self.scratch / "outside/report.json"), "../report.json", "sub/report.json", None):
            with self.subTest(report=report):
                with patch("robot_planner.drivers.validate_bundle") as validate:
                    error = self.assert_rejected("CAMERA_BUNDLE_INVALID", lambda: session._check_bundle({"report": report}, self.scratch / "requested"))
                    validate.assert_not_called()
                    self.assertIn("report", error.detail[0]["message"])

    def test_shutdown_eof_and_forced_kill(self):
        session = self.script(after="time.sleep(30)")
        session.describe()
        process = session._process
        start = time.monotonic()
        session.shutdown()
        self.assertGreaterEqual(time.monotonic() - start, 2)
        self.assertIsNotNone(process.poll())
        self.assertIsNone(session._process)
        self.assertIsNone(session._idle_timer)


if __name__ == "__main__":
    unittest.main()
