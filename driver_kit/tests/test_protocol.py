# SPDX-License-Identifier: Apache-2.0
import json
import os
from pathlib import Path
import unittest
from unittest.mock import patch

from rp_driver_kit.conformance import _Client, load_manifest, run_conformance
from rp_driver_kit._workspace import TemporaryWorkspace

MANIFEST = Path(__file__).parent / "fake_driver/driver.json"


class ProtocolTests(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryWorkspace(parent=Path(__file__).parent)
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def client(self):
        # unittest discovery adds the kit to sys.path, not subprocess PYTHONPATH.
        kit = str(Path(__file__).resolve().parents[1])
        with patch.dict(os.environ, {"PYTHONPATH": kit}):
            _, command = load_manifest(MANIFEST)
            client = _Client(command, MANIFEST.resolve().parent, self.root, self.root)
        self.addCleanup(client.dispose)
        return client

    def raw(self, client, value):
        client.process.stdin.write(value.encode("utf-8") + b"\n")
        client.process.stdin.flush()
        return json.loads(client.lines.get(timeout=5))

    def test_protocol_error_validation_and_identity(self):
        client = self.client()
        requests = ["{", "null", "[]", '{"id": true, "op": "describe"}',
                    '{"id": 9, "op": []}', '{"id": 10, "op": "capture", "params": {"output": "x", "frames": true}}',
                    '{"id": 11, "op": "open", "params": {"serial": 5}}',
                    '{"id": 12, "op": "set_settings", "params": {"settings": null}}',
                    '{"id": 13, "op": "describe", "params": {"unknown": 1}}',
                    '{"id": 14, "op": "capture", "params": {}}',
                    '{"id": 15, "op": "open", "params": {"settings": []}}']
        for request in requests:
            response = self.raw(client, request)
            self.assertFalse(response["ok"], request)
            self.assertEqual(response["error"]["code"], "REQUEST_INVALID", request)
            self.assertFalse(response["error"]["fatal"])
        response = self.raw(client, '{"id": -123, "op": "describe"}')
        self.assertEqual(response["id"], -123)
        self.assertTrue(response["ok"])
        client.eof()

    def test_native_python_and_child_noise_go_to_stderr(self):
        client = self.client()
        client.request("describe")
        client.eof()
        client.log.seek(0)
        diagnostics = client.log.read().decode("utf-8")
        for kind in ("Python", "native", "child"):
            self.assertIn(f"fake SDK {kind} stdout garbage", diagnostics)

    def test_driver_exceptions_fatal_and_nonfatal(self):
        client = self.client()
        client.request("open", {"serial": "exception"}, error="INTERNAL")
        self.assertEqual(client.request("describe")["protocol"], 1)
        response = self.raw(client, '{"id": 87, "op": "open", "params": {"serial": "fatal"}}')
        self.assertEqual(response["id"], 87)
        self.assertEqual(response["error"], {"code": "DEVICE_LOST", "message": "Synthetic fatal failure", "fatal": True})
        client.eof()

    def test_capture_opens_device_output_guards_and_failure_cleanup(self):
        with patch.dict(os.environ, {"RP_KIT_FAKE_CAPTURE_FAILURE": "1"}):
            client = self.client()
        output = self.root / "capture.rgbd"
        client.request("capture", {"output": str(output)}, error="CAPTURE_FAILED")
        self.assertFalse(output.exists())
        client.request("capture", {"output": str(self.root)}, error="OUTPUT_INVALID")
        self.assertTrue(self.root.exists())
        client.request("capture", {"output": str(self.root / "missing/out")}, error="OUTPUT_INVALID")
        client.eof()
        client = self.client()
        client.request("capture", {"output": str(output)})
        self.assertEqual(client.request("get_settings")["camera_settings"]["applied"]["color"]["exposure"], 20)
        client.request("close")
        client.request("get_settings", error="DEVICE_NOT_FOUND")
        client.eof()

    def test_manual_setting_is_checked_but_not_written_while_automatic(self):
        client = self.client()
        client.request("open")
        result = client.request("set_settings", {"settings": {"color": {"auto_exposure": True, "exposure": 30}}})
        self.assertEqual(result["camera_settings"]["applied"]["color"]["exposure"], 20)
        client.request("set_settings", {"settings": {"color": {"exposure": 1000}}}, error="SETTINGS_INVALID")
        result = client.request("set_settings", {"settings": {"color": {"exposure": 30, "auto_exposure": False}}})
        self.assertEqual(result["camera_settings"]["applied"]["color"]["exposure"], 30)
        response = self.raw(client, json.dumps({"id": 50, "op": "set_settings", "params": {"settings": {"color": {"Žilina": 1}}}}, ensure_ascii=False))
        self.assertEqual(response["error"]["code"], "SETTINGS_INVALID")
        self.assertIn("Žilina", response["error"]["message"])
        client.eof()

    def test_fake_driver_conformance_with_and_without_device(self):
        kit = str(Path(__file__).resolve().parents[1])
        with patch.dict(os.environ, {"PYTHONPATH": kit}):
            for device in (False, True):
                lines = []
                self.assertEqual(run_conformance(MANIFEST, device=device, emit=lines.append), 0, lines)
                self.assertTrue(all(line.startswith("PASS ") for line in lines))
                self.assertIn("PASS protocol-only stdout", lines)
                if device:
                    self.assertIn("PASS capture 3", lines)

    def test_manifest_rejects_bad_fields_and_hashes(self):
        original = json.loads(MANIFEST.read_text())
        path = self.root / "driver.json"
        variations = [{"protocol": 2}, {"id": "Bad"}, {"version": "1.0"}, {"manifest": True},
                      {"command": []}, {"runtime": "missing.exe"}, {"files": {"../outside": "0" * 64}},
                      {"files": {"driver.py": "invalid"}}]
        for variation in variations:
            path.write_text(json.dumps(original | variation))
            with self.subTest(variation=variation), self.assertRaises((ValueError, OSError)):
                load_manifest(path)
        import hashlib
        source = b"# SPDX-License-Identifier: Apache-2.0\n# Checksum fixture.\n"
        (self.root / "driver.py").write_bytes(source)
        path.write_text(json.dumps(original | {"files": {"driver.py": hashlib.sha256(source).hexdigest()}}))
        manifest, command = load_manifest(path)
        self.assertEqual(manifest["id"], "synthetic-camera")
        import sys
        self.assertEqual(command[0], sys.executable)
        (self.root / "driver.py").write_bytes(b"modified")
        with self.assertRaises(ValueError):
            load_manifest(path)

    def test_conformance_rejects_stdout_contamination(self):
        launcher = self.root / "driver.py"
        launcher.write_text("# SPDX-License-Identifier: Apache-2.0\nimport os, runpy, sys\nsys.path.insert(0, " + repr(str(MANIFEST.resolve().parent)) + ")\nos.write(1, b'garbage\\n')\nrunpy.run_path(" + repr(str(MANIFEST.resolve().parent / "driver.py")) + ", run_name='__main__')\n")
        path = self.root / "driver.json"
        path.write_text(MANIFEST.read_text())
        kit = str(Path(__file__).resolve().parents[1])
        lines = []
        with patch.dict(os.environ, {"PYTHONPATH": kit}):
            self.assertEqual(run_conformance(path, emit=lines.append), 1)
        self.assertTrue(lines[-1].startswith("FAIL describe:"), lines)
        self.assertIn("Expecting value", lines[-1])
