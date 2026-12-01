"""Camera captures through the driver host, exercised with local fake drivers.

No test here touches a real camera: every driver is a small script written into
the test scratch folder, or the public file replay driver reading a recording
the test writes itself.
"""

import json
import os
from pathlib import Path
import shutil
import sys
import time
import unittest
from unittest import mock
from uuid import uuid4

from robot_planner.camera import Camera
from robot_planner.core import Rejected
from robot_planner.drivers import DriverHost


ROOT = Path(__file__).resolve().parent.parent
DRIVER_KIT = ROOT / "driver_kit"
FILE_REPLAY = ROOT / "drivers" / "file-replay"

# The public kit is a separate package; the tests need it to write recordings.
if str(DRIVER_KIT) not in sys.path:
    sys.path.insert(0, str(DRIVER_KIT))

import numpy as np  # noqa: E402
from rp_driver_kit import write_bundle  # noqa: E402


INTRINSIC = {"width": 8, "height": 6, "fx": 8.0, "fy": 8.0, "cx": 3.5, "cy": 2.5}

FAKE_DRIVER = r'''
import json
import os
from pathlib import Path
import sys
import time

import numpy as np

from rp_driver_kit import Driver, DriverError, serve, write_bundle

IDENTITY = Path(__file__).resolve().parent.name
DEVICE = {"serial": "FAKE-001", "model": IDENTITY, "vendor": "Tests",
          "firmware": "1.0", "connection": "test"}
INTRINSIC = {"width": 8, "height": 6, "fx": 8.0, "fy": 8.0, "cx": 3.5, "cy": 2.5}
CAPTURE_TIMEOUT_MS = int(os.environ.get("FAKE_CAPTURE_TIMEOUT_MS", "2000"))


def event(op, **fields):
    data = Path(os.environ["ROBOT_PLANNER_DRIVER_DATA"])
    with (data / "events.jsonl").open("a", encoding="utf-8") as stream:
        stream.write(json.dumps({"op": op, "pid": os.getpid(), **fields}) + "\n")


def first_attempt(marker_name):
    """True once per driver-data folder, so the second process behaves."""

    marker = Path(os.environ["ROBOT_PLANNER_DRIVER_DATA"]) / marker_name
    if marker.exists():
        return False
    marker.write_text("1")
    return True


class FakeDriver(Driver):
    def __init__(self):
        self.opened = False
        self.settings = {"requested": {}, "applied": {}, "ranges": {}, "unsupported": []}

    def describe(self):
        event("describe")
        return {
            "protocol": 1,
            "driver": {"id": IDENTITY, "version": "1.0.0"},
            "capabilities": {
                "acquisition": "snapshot", "color": True, "depth": True,
                "ir": False, "confidence": False,
                "averaging": {"supported": True, "default_frames": 1, "max_frames": 4},
                "working_range_mm": {"min": 10, "max": 3000},
                "typical_capture_ms": 1, "open_timeout_ms": 2000,
                "capture_timeout_ms": CAPTURE_TIMEOUT_MS,
                "idle_close_s": None, "depth_noise_mm_at": None,
            },
            "settings_schema": {},
        }

    def list_devices(self):
        event("list_devices")
        return {"devices": [{**DEVICE, "address": None, "licensed": True}]}

    def open(self, serial=None, settings=None):
        event("open", serial=serial)
        if os.environ.get("FAKE_CAMERA_BEHAVIOR") == "licence":
            raise DriverError("LICENCE_REQUIRED", "No licence for this camera")
        self.opened = True
        if settings is not None:
            self.settings["requested"] = settings
        return {"device": DEVICE, "camera_settings": self.settings}

    def capture(self, output, settings=None, frames=None):
        behavior = os.environ.get("FAKE_CAMERA_BEHAVIOR", "ok")
        event("capture", settings=settings, frames=frames)
        output = Path(output)
        if behavior == "crash":
            sys.exit(3)
        if behavior == "crash_once" and first_attempt("crashed"):
            sys.exit(3)
        if behavior == "partial_once" and first_attempt("partial"):
            output.mkdir()
            (output / "junk.txt").write_text("partial", encoding="utf-8")
            sys.exit(4)
        if behavior == "timeout":
            time.sleep(60)
        if behavior == "timeout_once" and first_attempt("timed-out"):
            time.sleep(60)
        if behavior == "licence":
            raise DriverError("LICENCE_REQUIRED", "No licence for this camera")
        if behavior == "settings":
            raise DriverError("SETTINGS_INVALID", "exposure is out of range")
        if not self.opened:
            self.open(settings=settings)
        elif settings is not None:
            self.settings["requested"] = settings
        depth = np.full((6, 8), 500, np.uint16)
        color = np.zeros((6, 8, 3), np.uint8)
        report = write_bundle(
            output,
            color,
            depth,
            projection_intrinsic=INTRINSIC,
            rgb_distortion={"model": "NONE"},
            camera={**DEVICE, "driver": IDENTITY, "driver_version": "1.0.0"},
            camera_settings=self.settings,
            averaged_frames=1,
            averaging_min_samples=1,
        )
        return {"report": report}

    def get_settings(self):
        event("get_settings")
        return {"camera_settings": self.settings}

    def set_settings(self, settings):
        event("set_settings", settings=settings)
        self.settings["requested"] = settings
        return {"camera_settings": self.settings}

    def close(self):
        event("close")
        self.opened = False
        return {}


if __name__ == "__main__":
    serve(FakeDriver)
'''


class ScratchTest(unittest.TestCase):
    def setUp(self):
        # Match the other driver tests: mkdir inherits usable sandbox ACLs.
        self.root = ROOT / "tmp" / ("camera-driver-" + uuid4().hex)
        self.root.mkdir(parents=True)
        self.addCleanup(self.remove_scratch)
        self.drivers_dir = self.root / "drivers"
        self.drivers_dir.mkdir()
        self.assets = self.root / "assets"
        self.data = self.root / "data"
        self.replay = self.root / "replay"
        self.replay.mkdir()
        environment = mock.patch.dict(os.environ, {
            "ROBOT_PLANNER_DRIVER_PYTHON": sys.executable,
            "ROBOT_PLANNER_CAMERA_PYTHON": "",
            "ROBOT_PLANNER_CAMERA_DRIVER": "",
            "FAKE_CAMERA_BEHAVIOR": "ok",
            "RP_FILE_REPLAY_DIR": str(self.replay),
        })
        environment.start()
        self.addCleanup(environment.stop)

        def make_capture_directory(prefix, dir):
            # tempfile.mkdtemp gives the folder a special ACL that the sandbox
            # denies; mkdir inherits the usable one.
            directory = Path(dir) / (prefix + uuid4().hex)
            directory.mkdir()
            return str(directory)

        temporary = mock.patch(
            "robot_planner.camera.tempfile.mkdtemp", side_effect=make_capture_directory
        )
        temporary.start()
        self.addCleanup(temporary.stop)

    def remove_scratch(self):
        resolved = self.root.resolve()
        if not resolved.is_relative_to((ROOT / "tmp").resolve()):
            raise AssertionError("Scratch cleanup escaped the test workspace")
        shutil.rmtree(resolved)

    def new_camera(self):
        host = DriverHost(
            data_root=self.data,
            env_drivers_dir=self.drivers_dir,
            program_data_drivers_dir=self.root / "programdata-drivers",
            installed_drivers_dir=self.root / "installed-drivers",
            source_drivers_dir=self.root / "source-drivers",
            camera_runtime_config=self.root / "camera-runtime.json",
        )
        camera = Camera(host=host)
        self.addCleanup(camera.close)
        return camera

    def add_fake_driver(self, driver_id="fake-camera", *, version="1.0.0"):
        folder = self.drivers_dir / driver_id
        folder.mkdir()
        (folder / "driver.py").write_text(FAKE_DRIVER, encoding="utf-8")
        manifest = {
            "manifest": 1, "kind": "camera", "id": driver_id,
            "name": driver_id + " camera", "vendor": "Host tests",
            "version": version, "protocol": 1, "licence": "Apache-2.0",
            "command": ["{python}", "{dir}/driver.py"],
            "pythonpath": [os.path.relpath(DRIVER_KIT, folder)],
        }
        (folder / "driver.json").write_text(json.dumps(manifest), encoding="utf-8")
        return folder

    def add_file_replay_driver(self):
        folder = self.drivers_dir / "file-replay"
        folder.mkdir()
        shutil.copyfile(FILE_REPLAY / "driver.py", folder / "driver.py")
        manifest = json.loads((FILE_REPLAY / "driver.json").read_text(encoding="utf-8"))
        manifest["pythonpath"] = [os.path.relpath(DRIVER_KIT, folder)]
        (folder / "driver.json").write_text(json.dumps(manifest), encoding="utf-8")
        return folder

    def add_replay_recording(self, name="sample"):
        folder = self.replay / name
        write_bundle(
            folder,
            np.zeros((6, 8, 3), np.uint8),
            np.full((6, 8), 500, np.uint16),
            projection_intrinsic=INTRINSIC,
            rgb_distortion={"model": "NONE"},
            camera={"vendor": "Robot Planner", "model": "File replay",
                    "serial": "replay-test", "driver": "file-replay",
                    "driver_version": "0.1.0"},
            camera_settings={"requested": {}, "applied": {}, "ranges": {},
                             "unsupported": []},
            averaged_frames=1,
            averaging_min_samples=1,
        )
        return folder

    def events(self, driver_id="fake-camera"):
        path = self.data / "driver-data" / driver_id / "events.jsonl"
        return [json.loads(line) for line in path.read_text().splitlines()]

    def assert_captures(self, count, driver_id="fake-camera"):
        captures = [event for event in self.events(driver_id) if event["op"] == "capture"]
        self.assertEqual(len(captures), count)
        return captures

    def assert_rejected(self, code, callback, status=503):
        with self.assertRaises(Rejected) as caught:
            callback()
        self.assertEqual((caught.exception.code, caught.exception.status), (code, status))
        return caught.exception

    def assert_no_temporary_folder(self):
        self.assertFalse(list(self.assets.glob("capture-*")))


class CameraCaptureTests(ScratchTest):
    def test_two_captures_commit_bundles_and_reuse_one_process(self):
        camera = self.new_camera()
        self.add_fake_driver()
        settings = {"color": {"auto_exposure": False, "exposure": 120}}
        first = camera.capture(self.assets, "first", settings)
        second = camera.capture(self.assets, "second", None)
        self.assertEqual(len({event["pid"] for event in self.events()}), 1)
        self.assertEqual(first["camera"]["driver"], "fake-camera")
        self.assertTrue(second["passed"])
        for asset, report in (("first", first), ("second", second)):
            self.assertTrue((self.assets / (asset + ".png")).is_file())
            bundle = self.assets / (asset + ".rgbd")
            self.assertEqual(
                {path.name for path in bundle.iterdir()},
                {"color.png", "depth_raw.npy", "depth_preview.png", "report.json"},
            )
            self.assertEqual(json.loads((bundle / "report.json").read_text()), report)
        self.assert_no_temporary_folder()

    def test_settings_reach_the_driver_and_null_leaves_the_device_alone(self):
        camera = self.new_camera()
        self.add_fake_driver()
        settings = {"color": {"auto_exposure": False, "exposure": 120}}
        camera.capture(self.assets, "first", settings)
        camera.capture(self.assets, "second", None)
        captures = self.assert_captures(2)
        self.assertEqual([event["settings"] for event in captures], [settings, None])
        report = json.loads(
            (self.assets / "first.rgbd" / "report.json").read_text(encoding="utf-8")
        )
        self.assertEqual(report["camera_settings"]["requested"], settings)

    def test_busy_capture_does_not_start_a_driver(self):
        camera = self.new_camera()
        self.add_fake_driver()
        with camera.lock:
            self.assert_rejected(
                "CAMERA_BUSY", lambda: camera.capture(self.assets, "busy"), 409
            )
        self.assertFalse((self.data / "driver-data").exists())

    def test_a_crashed_driver_is_retried_once_with_a_fresh_process(self):
        camera = self.new_camera()
        self.add_fake_driver()
        with mock.patch.dict(os.environ, {"FAKE_CAMERA_BEHAVIOR": "crash_once"}):
            report = camera.capture(self.assets, "crashed", None)
        self.assertTrue(report["passed"])
        captures = self.assert_captures(2)
        self.assertNotEqual(captures[0]["pid"], captures[1]["pid"])
        self.assert_no_temporary_folder()

    def test_a_timeout_is_retried_once_with_a_fresh_process(self):
        camera = self.new_camera()
        self.add_fake_driver()
        with mock.patch.dict(
            os.environ,
            {"FAKE_CAMERA_BEHAVIOR": "timeout_once", "FAKE_CAPTURE_TIMEOUT_MS": "100"},
        ):
            started = time.monotonic()
            report = camera.capture(self.assets, "timeout", None)
            elapsed = time.monotonic() - started
        self.assertTrue(report["passed"])
        self.assertLess(elapsed, 10)
        captures = self.assert_captures(2)
        self.assertNotEqual(captures[0]["pid"], captures[1]["pid"])
        self.assert_no_temporary_folder()

    def test_partial_output_of_a_killed_driver_is_cleared_before_the_retry(self):
        camera = self.new_camera()
        self.add_fake_driver()
        with mock.patch.dict(os.environ, {"FAKE_CAMERA_BEHAVIOR": "partial_once"}):
            report = camera.capture(self.assets, "partial", None)
        self.assertTrue(report["passed"])
        self.assert_captures(2)
        self.assert_no_temporary_folder()

    def test_a_repeated_crash_stops_after_two_attempts_and_cleans_up(self):
        camera = self.new_camera()
        self.add_fake_driver()
        with mock.patch.dict(os.environ, {"FAKE_CAMERA_BEHAVIOR": "crash"}):
            self.assert_rejected(
                "CAMERA_DRIVER_EXITED", lambda: camera.capture(self.assets, "failed")
            )
        self.assert_captures(2)
        self.assert_no_temporary_folder()
        self.assertEqual(list(self.assets.glob("*.rgbd")), [])

    def test_licence_error_is_not_retried(self):
        camera = self.new_camera()
        self.add_fake_driver()
        with mock.patch.dict(os.environ, {"FAKE_CAMERA_BEHAVIOR": "licence"}):
            self.assert_rejected(
                "CAMERA_LICENCE_REQUIRED",
                lambda: camera.capture(self.assets, "licence"),
                403,
            )
        self.assert_captures(1)
        self.assert_no_temporary_folder()

    def test_settings_error_is_not_retried(self):
        camera = self.new_camera()
        self.add_fake_driver()
        with mock.patch.dict(os.environ, {"FAKE_CAMERA_BEHAVIOR": "settings"}):
            self.assert_rejected(
                "CAMERA_SETTINGS_INVALID",
                lambda: camera.capture(self.assets, "settings", {"color": {"exposure": 1}}),
                422,
            )
        self.assert_captures(1)
        self.assert_no_temporary_folder()


class DriverChoiceTests(ScratchTest):
    def test_missing_driver_is_reported_without_a_process(self):
        camera = self.new_camera()
        self.assert_rejected(
            "CAMERA_DRIVER_NOT_FOUND", lambda: camera.capture(self.assets, "none")
        )
        status = camera.status()
        self.assertEqual(status["drivers"], [])
        self.assertIsNone(status["driver"])
        self.assertEqual(status["error"], "CAMERA_DRIVER_NOT_FOUND")
        self.assertIsNone(status["describe"])
        self.assertIsNone(status["devices"])

    def test_several_real_drivers_are_ambiguous(self):
        camera = self.new_camera()
        self.add_fake_driver("camera-a")
        self.add_fake_driver("camera-b")
        self.assert_rejected(
            "CAMERA_DRIVER_AMBIGUOUS", lambda: camera.capture(self.assets, "ambiguous")
        )
        status = camera.status()
        self.assertEqual(status["error"], "CAMERA_DRIVER_AMBIGUOUS")
        self.assertEqual(
            sorted(record["id"] for record in status["drivers"]),
            ["camera-a", "camera-b"],
        )

    def test_configured_driver_that_is_missing_is_not_found(self):
        camera = self.new_camera()
        with mock.patch.dict(
            os.environ, {"ROBOT_PLANNER_CAMERA_DRIVER": "not-installed"}
        ):
            self.assert_rejected(
                "CAMERA_DRIVER_NOT_FOUND", lambda: camera.capture(self.assets, "missing")
            )
            status = camera.status()
        self.assertIsNone(status["driver"])
        self.assertEqual(status["error"], "CAMERA_DRIVER_NOT_FOUND")

    def test_configured_driver_wins_between_two_real_drivers(self):
        camera = self.new_camera()
        self.add_fake_driver("camera-a")
        self.add_fake_driver("camera-b")
        with mock.patch.dict(os.environ, {"ROBOT_PLANNER_CAMERA_DRIVER": "camera-b"}):
            report = camera.capture(self.assets, "chosen", None)
            status = camera.status()
        self.assertEqual(report["camera"]["driver"], "camera-b")
        self.assertEqual(status["driver"], "camera-b")
        self.assertIsNone(status["error"])
        self.assertFalse((self.data / "driver-data" / "camera-a").exists())

    def test_one_real_driver_wins_over_the_replay_driver(self):
        camera = self.new_camera()
        self.add_fake_driver()
        self.add_file_replay_driver()
        self.add_replay_recording()
        report = camera.capture(self.assets, "real", None)
        self.assertEqual(report["camera"]["driver"], "fake-camera")
        self.assertEqual(camera.status()["driver"], "fake-camera")

    def test_file_replay_is_used_when_it_is_the_only_driver(self):
        camera = self.new_camera()
        self.add_file_replay_driver()
        self.add_replay_recording()
        report = camera.capture(self.assets, "replay", None)
        self.assertEqual(report["camera"]["driver"], "file-replay")
        self.assertEqual(report["replayed_from"]["recording"], "sample")
        self.assertTrue((self.assets / "replay.png").is_file())
        self.assertTrue((self.assets / "replay.rgbd" / "report.json").is_file())
        status = camera.status()
        self.assertEqual(status["driver"], "file-replay")
        self.assertEqual(status["devices"][0]["serial"], report["camera"]["serial"])
        self.assertTrue(status["devices"][0]["licensed"])
        self.assert_no_temporary_folder()

    def test_driver_choice_is_repeated_after_close(self):
        camera = self.new_camera()
        self.add_fake_driver("camera-a")
        camera.capture(self.assets, "first", None)
        self.add_fake_driver("camera-b")
        camera.close()
        self.assert_rejected(
            "CAMERA_DRIVER_AMBIGUOUS", lambda: camera.capture(self.assets, "second")
        )


class CameraStatusTests(ScratchTest):
    def test_status_lists_driver_and_devices_without_opening(self):
        camera = self.new_camera()
        self.add_fake_driver()
        status = camera.status()
        self.assertIsNone(status["error"])
        self.assertEqual(status["driver"], "fake-camera")
        self.assertEqual(
            [record["id"] for record in status["drivers"]], ["fake-camera"]
        )
        record = status["drivers"][0]
        self.assertEqual(record["name"], "fake-camera camera")
        self.assertEqual(record["vendor"], "Host tests")
        self.assertEqual(record["version"], "1.0.0")
        self.assertEqual(record["licence"], "Apache-2.0")
        self.assertEqual(record["state"], "active")
        self.assertIsNone(record["reason"])
        self.assertEqual(status["describe"]["driver"]["id"], "fake-camera")
        self.assertTrue(status["describe"]["capabilities"]["color"])
        self.assertEqual(status["devices"][0]["serial"], "FAKE-001")
        self.assertTrue(status["devices"][0]["licensed"])
        self.assertIsNone(status["describe_error"])
        self.assertIsNone(status["devices_error"])
        operations = [event["op"] for event in self.events()]
        self.assertNotIn("open", operations)
        self.assertNotIn("capture", operations)

    def test_status_reuses_the_cached_describe_of_a_started_session(self):
        camera = self.new_camera()
        self.add_fake_driver()
        camera.capture(self.assets, "first", None)
        before = [event for event in self.events() if event["op"] == "describe"]
        status = camera.status()
        after = [event for event in self.events() if event["op"] == "describe"]
        self.assertEqual(status["describe"]["driver"]["id"], "fake-camera")
        self.assertEqual(len(after), len(before))

    def test_status_reports_a_broken_describe_as_a_field(self):
        camera = self.new_camera()
        self.add_fake_driver()
        folder = self.drivers_dir / "fake-camera"
        (folder / "driver.py").write_text("import sys\nsys.exit(7)\n", encoding="utf-8")
        status = camera.status()
        self.assertEqual(status["driver"], "fake-camera")
        self.assertEqual(status["describe_error"], "CAMERA_DRIVER_EXITED")
        self.assertIsNone(status["describe"])
        self.assertIsNone(status["devices"])

    def test_camera_builds_a_host_from_its_data_root(self):
        camera = Camera(data_root=self.data)
        self.addCleanup(camera.close)
        self.assertEqual(camera.host.data_root, self.data.resolve())


if __name__ == "__main__":
    unittest.main()
