# SPDX-License-Identifier: Apache-2.0
import json
import os
from pathlib import Path
import unittest
from unittest.mock import Mock, patch

from rp_driver_kit.conformance import _out_of_range, load_manifest, run_conformance
from rp_driver_kit._workspace import TemporaryWorkspace


class ConformancePythonpathTests(unittest.TestCase):
    def setUp(self):
        self.workspace = TemporaryWorkspace(parent=Path(__file__).parent)
        self.addCleanup(self.workspace.cleanup)
        self.root = Path(self.workspace.name)
        self.folder = self.root / "driver"
        self.folder.mkdir()
        self.path = self.folder / "driver.json"
        fake = Path(__file__).resolve().parent / "fake_driver"
        self.manifest = json.loads((fake / "driver.json").read_text(encoding="utf-8"))

    def test_runner_prepends_manifest_paths_and_preserves_inherited_pythonpath(self):
        first, second, inherited = (self.root / name for name in ("first", "second", "inherited"))
        for folder in (first, second, inherited):
            folder.mkdir()
        (first / "priority.py").write_text('VALUE = "manifest"\n', encoding="utf-8")
        (second / "second_only.py").write_text('VALUE = "second"\n', encoding="utf-8")
        (inherited / "priority.py").write_text('VALUE = "inherited"\n', encoding="utf-8")
        (inherited / "inherited_only.py").write_text('VALUE = "inherited"\n', encoding="utf-8")
        kit = Path(__file__).resolve().parents[1]
        self.manifest["pythonpath"] = ["../first", "../second", os.path.relpath(kit, self.folder)]
        self.manifest["command"] = ["{python}", "{dir}/driver.py"]
        self.path.write_text(json.dumps(self.manifest), encoding="utf-8")
        expected = [str(first), str(second), str(kit), str(inherited)]
        fake = Path(__file__).resolve().parent / "fake_driver"
        (self.folder / "driver.py").write_text(
            "import os, sys\n"
            "from priority import VALUE\n"
            "from second_only import VALUE as SECOND\n"
            "from inherited_only import VALUE as INHERITED\n"
            "assert (VALUE, SECOND, INHERITED) == ('manifest', 'second', 'inherited')\n"
            f"assert os.environ['PYTHONPATH'].split(os.pathsep) == {expected!r}\n"
            f"sys.path.insert(0, {str(fake)!r})\n"
            "from rp_driver_kit import serve\n"
            "def create_driver():\n"
            "    from implementation import FakeDriver\n"
            "    return FakeDriver()\n"
            "serve(create_driver)\n", encoding="utf-8")
        lines = []
        with patch.dict(os.environ, {"PYTHONPATH": os.path.relpath(inherited, Path.cwd())}):
            self.assertEqual(run_conformance(self.path, emit=lines.append), 0, lines)
        self.assertIn("PASS describe", lines)
        self.assertIn("PASS protocol-only stdout", lines)

    def test_manifest_rejects_invalid_pythonpath(self):
        for entries in ("../library", [1], [""], [str(self.root)], ["../missing"]):
            with self.subTest(entries=entries):
                self.path.write_text(json.dumps(self.manifest | {"pythonpath": entries}), encoding="utf-8")
                with self.assertRaisesRegex(ValueError, "pythonpath"):
                    load_manifest(self.path)


class ConformanceSettingsTests(unittest.TestCase):
    def test_no_ranged_numeric_setting_returns_none(self):
        settings = {"ranges": {"vendor": {"sequence": {"min": 0, "max": 1}}}}
        for schema in ({}, {"vendor": {"sequence": {"type": "string", "enum": ["fixed", "round_robin"]}}},
                       {"vendor": {"enabled": {"type": "boolean"}, "value": {"type": "number"}}}):
            with self.subTest(schema=schema):
                self.assertIsNone(_out_of_range(schema, settings))

    def test_numeric_schema_or_device_bound_still_generates_invalid_value(self):
        for kind in ("integer", "number"):
            with self.subTest(kind=kind):
                schema = {"vendor": {"value": {"type": kind, "minimum": 0, "maximum": 10}}}
                self.assertEqual(_out_of_range(schema, {"ranges": {}}), {"vendor": {"value": 11}})
                ranges = {"vendor": {"value": {"min": 1, "max": 20, "step": 2}}}
                self.assertEqual(_out_of_range(schema, {"ranges": ranges}), {"vendor": {"value": 22}})
                schema = {"vendor": {"value": {"type": kind}}}
                self.assertEqual(_out_of_range(schema, {"ranges": ranges}), {"vendor": {"value": 22}})
                self.assertEqual(_out_of_range(schema, {"ranges": {"vendor": {"value": {"min": 0}}}}),
                                 {"vendor": {"value": -1}})

    def test_runner_skips_unbounded_check_and_continues_to_close_and_eof(self):
        client = Mock()
        report = {"requested": {}, "applied": {}, "ranges": {}, "unsupported": []}
        description = {"settings_schema": {"vendor": {"sequence": {"type": "string"}}},
                       "capabilities": {"open_timeout_ms": 5000, "capture_timeout_ms": 5000}}

        def request(op, params=None, **kwargs):
            if op == "describe":
                return description
            if op == "list_devices":
                return {"devices": [{"serial": "REPLAY", "model": "File replay", "firmware": "",
                                     "connection": "file", "address": None, "licensed": True}]}
            if op == "open":
                return {"device": {"serial": "REPLAY"}, "camera_settings": report}
            if op == "get_settings":
                return {"camera_settings": report}
            if op == "capture" and "error" not in kwargs:
                return {"report": str(Path(params["output"]) / "report.json")}
            return {}

        client.request.side_effect = request
        manifest = {"id": "file-replay", "version": "0.1.0"}
        bundle = {"contract": 2, "camera": {"serial": "REPLAY", "driver": "file-replay", "driver_version": "0.1.0"}}
        lines = []
        with patch("rp_driver_kit.conformance.load_manifest", return_value=(manifest, [])), \
             patch("rp_driver_kit.conformance._Client", return_value=client), \
             patch("rp_driver_kit.conformance._describe"), \
             patch("rp_driver_kit.conformance.validate_bundle", return_value=bundle):
            self.assertEqual(run_conformance("driver.json", device=True, emit=lines.append), 0, lines)
        self.assertIn("SKIP out-of-range settings: driver exposes no ranged numeric setting", lines)
        self.assertIn("PASS existing output", lines)
        self.assertIn("PASS close", lines)
        self.assertIn("PASS protocol-only stdout", lines)
        self.assertNotIn("set_settings", [call.args[0] for call in client.request.call_args_list])
        client.eof.assert_called_once()
