# SPDX-License-Identifier: Apache-2.0
from contextlib import redirect_stderr
import hashlib
import importlib.util
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import unittest
from unittest.mock import patch

import numpy as np

DRIVER_FOLDER = Path(__file__).resolve().parents[1]
REPOSITORY = DRIVER_FOLDER.parents[1]
KIT = REPOSITORY / "driver_kit"
sys.path.insert(0, str(KIT))

from rp_driver_kit import DriverError, validate_bundle, write_bundle
from rp_driver_kit._workspace import TemporaryWorkspace
from rp_driver_kit.conformance import _Client, load_manifest
from rp_driver_kit.png import read_png

spec = importlib.util.spec_from_file_location("file_replay_driver", DRIVER_FOLDER / "driver.py")
driver_module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(driver_module)
FileReplayDriver = driver_module.FileReplayDriver

V1_FIXTURE = REPOSITORY / "recordings/preview_debug/ed4807e278c441078bdf05adb9b52273/sample-cc3c22f0874d43cfa1c471944b441701.rgbd"
UNALIGNED_FIXTURE = REPOSITORY / "artifacts/out-evidence-archive/camera-api-validation/e332bea35e2244c7a255a82975b9bc15.rgbd"


class FileReplayTests(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryWorkspace(parent=Path(__file__).parent)
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.source = self.root / "source"
        self.source.mkdir()
        self.environment = patch.dict(os.environ, {"RP_FILE_REPLAY_DIR": str(self.source), "PYTHONPATH": str(KIT)})
        self.environment.start()
        self.addCleanup(self.environment.stop)

    def recording(self, name, *, floating=False):
        folder = self.source / name
        color = np.full((6, 8, 3), [50, 100, 150], np.uint8)
        depth = np.full((6, 8), 450, np.float32 if floating else np.uint16)
        depth[0, 0] = np.nan if floating else 0
        write_bundle(folder, color, depth,
            projection_intrinsic={"width": 8, "height": 6, "fx": 10., "fy": 11., "cx": 3.5, "cy": 2.5},
            rgb_distortion={"model": "NONE"},
            camera={"vendor": "Fixture vendor", "model": "Fixture model", "serial": "FIXTURE-001",
                    "driver": "fixture", "driver_version": "1.0.0"},
            camera_settings={"requested": {}, "applied": {}, "ranges": {}, "unsupported": []})
        return folder

    def capture(self, driver, name, **kwargs):
        folder = self.root / (name + ".rgbd")
        result = driver.capture(str(folder), **kwargs)
        self.assertEqual(result["report"], str(folder / "report.json"))
        return validate_bundle(folder)

    def assert_error(self, code, operation, *args, **kwargs):
        with self.assertRaises(DriverError) as raised:
            operation(*args, **kwargs)
        self.assertEqual(raised.exception.code, code)
        self.assertFalse(raised.exception.fatal)

    def test_real_v1_replays_as_v2_with_identical_pixels_and_depth(self):
        source = Path(shutil.copytree(V1_FIXTURE, self.source / V1_FIXTURE.name))
        original_report = (source / "report.json").read_bytes()
        original = validate_bundle(source)
        driver = FileReplayDriver()
        report = self.capture(driver, "replay")
        self.assertEqual(report["contract"], 2)
        self.assertTrue(np.array_equal(read_png(source / "color.png"), read_png(self.root / "replay.rgbd/color.png")))
        self.assertTrue(np.array_equal(np.load(source / "depth_raw.npy", allow_pickle=False),
                                       np.load(self.root / "replay.rgbd/depth_raw.npy", allow_pickle=False)))
        for key in ("projection_intrinsic", "rgb_distortion", "timestamp"):
            self.assertEqual(report[key], original[key])
        self.assertEqual(report["depth"]["scale_mm"], original["depth"]["scale_mm"])
        self.assertEqual(report["depth"]["averaged_frames"], 10)
        self.assertEqual(report["depth"]["averaging_min_samples"], 5)
        self.assertEqual(report["replayed_from"], {"recording": source.name, "model": "Orbbec Gemini 335", "serial": None})
        self.assertEqual(report["camera"]["serial"], driver.device["serial"])
        self.assertEqual(report["camera"]["driver"], "file-replay")
        self.assertEqual(report["camera_settings"], driver.get_settings()["camera_settings"])
        self.assertEqual((source / "report.json").read_bytes(), original_report)

    def test_round_robin_wraps_and_fixed_uses_exact_child_name(self):
        self.recording("z-last.rgbd")
        self.recording("a-first.rgbd")
        driver = FileReplayDriver()
        for index, expected in enumerate(("a-first.rgbd", "z-last.rgbd", "a-first.rgbd")):
            self.assertEqual(self.capture(driver, f"round-{index}")["replayed_from"]["recording"], expected)
        driver.set_settings({"vendor": {"sequence": "fixed", "recording": "a-first.rgbd"}})
        for index in range(2):
            self.assertEqual(self.capture(driver, f"fixed-{index}")["replayed_from"]["recording"], "a-first.rgbd")
        driver.close()
        driver.open()
        report = self.capture(driver, "resumed", settings={"vendor": {"sequence": "round_robin"}})
        self.assertEqual(report["replayed_from"]["recording"], "z-last.rgbd")
        self.assertEqual(report["camera_settings"]["applied"]["vendor"]["recording"], "a-first.rgbd")

    def test_v2_float_depth_nan_and_original_serial_are_preserved(self):
        source = self.recording("float.rgbd", floating=True)
        original = json.loads((source / "report.json").read_text(encoding="utf-8"))
        report = self.capture(FileReplayDriver(), "float-replay")
        depth = np.load(self.root / "float-replay.rgbd/depth_raw.npy", allow_pickle=False)
        self.assertEqual(depth.dtype, np.float32)
        self.assertTrue(np.array_equal(depth, np.load(source / "depth_raw.npy", allow_pickle=False), equal_nan=True))
        self.assertEqual(report["replayed_from"]["serial"], "FIXTURE-001")
        self.assertEqual(report["timestamp"], original["timestamp"])

    def test_unaligned_real_fixture_is_skipped_and_never_served(self):
        shutil.copytree(UNALIGNED_FIXTURE, self.source / "a-unaligned.rgbd")
        driver = FileReplayDriver()
        diagnostics = io.StringIO()
        with redirect_stderr(diagnostics):
            self.assertEqual(driver.list_devices(), {"devices": []})
            self.assert_error("DEVICE_NOT_FOUND", driver.open)
            self.recording("z-aligned.rgbd")
            report = self.capture(driver, "aligned-only")
        self.assertEqual(report["replayed_from"]["recording"], "z-aligned.rgbd")
        self.assertIn("Skipping replay recording a-unaligned.rgbd", diagnostics.getvalue())

    def test_unaligned_flag_is_rejected_even_when_dimensions_match(self):
        folder = self.recording("same-size.rgbd")
        report = json.loads((folder / "report.json").read_text())
        report.pop("contract")
        report["device"] = "Legacy fixture"
        report["aligned"] = False
        (folder / "report.json").write_text(json.dumps(report), encoding="utf-8")
        with redirect_stderr(io.StringIO()):
            self.assertEqual(FileReplayDriver().list_devices(), {"devices": []})

    def test_empty_missing_and_incomplete_sources_have_no_device(self):
        driver = FileReplayDriver()
        self.assertEqual(driver.list_devices(), {"devices": []})
        self.assert_error("DEVICE_NOT_FOUND", driver.open)
        self.assert_error("DEVICE_NOT_FOUND", driver.capture, self.root / "no-capture.rgbd")
        self.assertFalse((self.root / "no-capture.rgbd").exists())
        (self.source / "incomplete.rgbd").mkdir()
        (self.source / "incomplete.rgbd/report.json").write_text("{}")
        self.assertEqual(driver.list_devices(), {"devices": []})
        with patch.dict(os.environ, {"RP_FILE_REPLAY_DIR": str(self.root / "missing")}):
            self.assertEqual(FileReplayDriver().list_devices(), {"devices": []})

    def test_settings_schema_validation_reports_and_atomic_updates(self):
        self.recording("valid.rgbd")
        driver = FileReplayDriver()
        self.assert_error("DEVICE_NOT_FOUND", driver.get_settings)
        self.assert_error("DEVICE_NOT_FOUND", driver.set_settings, {})
        self.assert_error("DEVICE_NOT_FOUND", driver.open, "wrong-serial")
        driver.open(settings={"vendor": {"recording": "valid.rgbd"}})
        initial = driver.get_settings()
        self.assertEqual(initial["camera_settings"]["requested"], {"vendor": {"recording": "valid.rgbd"}})
        self.assertEqual(initial["camera_settings"]["applied"]["vendor"]["sequence"], "round_robin")
        for invalid in ({"vendor": {"sequence": "other"}}, {"vendor": {"recording": 5}},
                        {"vendor": {"unknown": "x"}}, {"color": {"exposure": 2}},
                        {"vendor": {"sequence": "fixed", "recording": None}}):
            with self.subTest(invalid=invalid):
                self.assert_error("SETTINGS_INVALID", driver.set_settings, invalid)
                self.assertEqual(driver.get_settings(), initial)
        initial["camera_settings"]["applied"]["vendor"]["sequence"] = "mutated"
        self.assertEqual(driver.get_settings()["camera_settings"]["applied"]["vendor"]["sequence"], "round_robin")
        for index, name in enumerate(("missing", "../valid.rgbd", "")):
            self.assert_error("SETTINGS_INVALID", driver.capture, self.root / f"bad-fixed-{index}.rgbd",
                              settings={"vendor": {"sequence": "fixed", "recording": name}})
            self.assertFalse((self.root / f"bad-fixed-{index}.rgbd").exists())

    def test_source_fallback_identity_description_and_removal(self):
        self.recording("valid.rgbd")
        driver = FileReplayDriver()
        expected = "replay-" + hashlib.sha256(str(self.source.resolve()).encode("utf-8")).hexdigest()[:12]
        listed = driver.list_devices()["devices"][0]
        self.assertEqual(listed["serial"], expected)
        self.assertEqual(listed["vendor"], "Robot Planner")
        self.assertEqual(listed["connection"], "file")
        self.assertTrue(listed["licensed"])
        self.assertEqual(FileReplayDriver().device["serial"], expected)
        description = driver.describe()
        self.assertEqual(description["capabilities"]["acquisition"], "snapshot")
        self.assertIsNone(description["capabilities"]["idle_close_s"])
        self.assertEqual(set(description["settings_schema"]["vendor"]), {"sequence", "recording"})
        driver.open()
        (self.source / "valid.rgbd/report.json").unlink()
        self.assert_error("DEVICE_NOT_FOUND", driver.capture, self.root / "removed.rgbd")
        with patch.dict(os.environ, {"ROBOT_PLANNER_DRIVER_DATA": str(self.root)}):
            os.environ.pop("RP_FILE_REPLAY_DIR")
            fallback = FileReplayDriver()
        self.assertEqual(fallback.source, self.root / "replay")
        self.assertNotEqual(fallback.device["serial"], expected)

    def test_protocol_empty_device_and_existing_output_guards(self):
        _, command = load_manifest(DRIVER_FOLDER / "driver.json")
        client = _Client(command, DRIVER_FOLDER, self.root, self.root)
        self.addCleanup(client.dispose)
        self.assertEqual(client.request("list_devices"), {"devices": []})
        client.request("open", error="DEVICE_NOT_FOUND")
        client.request("capture", {"output": str(self.root / "empty.rgbd")}, error="DEVICE_NOT_FOUND")
        self.recording("valid.rgbd")
        client.request("capture", {"output": str(self.root)}, error="OUTPUT_INVALID")
        self.assertTrue(self.root.is_dir())
        client.request("capture", {"output": str(self.root / "missing/out.rgbd")}, error="OUTPUT_INVALID")
        client.request("capture", {"output": str(self.root / "frames.rgbd"), "frames": 2}, error="REQUEST_INVALID")
        client.request("open")
        client.request("set_settings", {"settings": {"vendor": {"sequence": "invalid"}}}, error="SETTINGS_INVALID")
        client.request("capture", {"output": str(self.root / "success.rgbd")})
        client.request("close")
        client.request("get_settings", error="DEVICE_NOT_FOUND")
        client.eof()

    def test_conformance_cli_with_device_and_real_v1_recording(self):
        shutil.copytree(V1_FIXTURE, self.source / V1_FIXTURE.name)
        command = [sys.executable, "-m", "rp_driver_kit.conformance", str(DRIVER_FOLDER / "driver.json"), "--device"]
        result = subprocess.run(command, cwd=REPOSITORY, env=os.environ.copy(),
                                capture_output=True, text=True, encoding="utf-8", timeout=60)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("SKIP out-of-range settings: driver exposes no ranged numeric setting", result.stdout)
        for check in ("capture 1", "capture 2", "capture 3", "close", "EOF exit", "protocol-only stdout"):
            self.assertIn("PASS " + check, result.stdout)
        self.assertNotIn("FAIL", result.stdout)


if __name__ == "__main__":
    unittest.main()
