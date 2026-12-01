# SPDX-License-Identifier: Apache-2.0
"""Deliberately noisy SDK simulation, with one physical-free device."""

from copy import deepcopy
import os
import subprocess
import sys

import numpy as np

from rp_driver_kit import Driver, DriverError, validate_settings, write_bundle

# Import-time diagnostics exercise Python, native fd 1, and inherited stdout.
print("fake SDK Python stdout garbage", flush=True)
os.write(1, b"fake SDK native stdout garbage\n")
subprocess.run([sys.executable, "-c", "import os; os.write(1, b'fake SDK child stdout garbage\\n')"], check=True)

DEVICE = {"serial": "FAKE-001", "model": "Synthetic plane and box", "firmware": "0.1", "connection": "synthetic"}
SCHEMA = {"color": {"auto_exposure": {"type": "boolean"},
                    "exposure": {"type": "integer", "minimum": 1, "maximum": 100, "auto_key": "auto_exposure"}}}
INTRINSIC = {"width": 32, "height": 24, "fx": 40.0, "fy": 40.0, "cx": 15.5, "cy": 11.5}


class FakeDriver(Driver):
    def __init__(self):
        self.opened = False
        self.settings = {"requested": {}, "applied": {"color": {"auto_exposure": False, "exposure": 20}},
                         "ranges": {"color": {"exposure": {"min": 1, "max": 100, "step": 1, "default": 20}}},
                         "unsupported": []}

    def describe(self):
        return {"protocol": 1, "driver": {"id": "synthetic-camera", "version": "0.1.0"},
                "capabilities": {"acquisition": "snapshot", "color": True, "depth": True,
                    "ir": False, "confidence": False, "averaging": {"supported": True, "default_frames": 1, "max_frames": 4},
                    "working_range_mm": {"min": 100, "max": 3000}, "typical_capture_ms": 20,
                    "open_timeout_ms": 2000, "capture_timeout_ms": 2000, "idle_close_s": None,
                    "depth_noise_mm_at": None}, "settings_schema": deepcopy(SCHEMA)}

    def list_devices(self):
        return {"devices": [{**DEVICE, "address": None, "licensed": True}]}

    def open(self, serial=None, settings=None):
        if serial == "fatal":
            raise DriverError("DEVICE_LOST", "Synthetic fatal failure", fatal=True)
        if serial == "exception":
            raise RuntimeError("Synthetic unhandled exception")
        if serial not in (None, DEVICE["serial"]):
            raise DriverError("DEVICE_NOT_FOUND", "Unknown fake serial")
        if settings is not None:
            self.set_settings(settings, opening=True)
        self.opened = True
        return {"device": deepcopy(DEVICE), "camera_settings": deepcopy(self.settings)}

    def capture(self, output, settings=None, frames=None):
        if frames is not None and frames > 4:
            raise DriverError("REQUEST_INVALID", "frames exceeds max_frames")
        if not self.opened:
            self.open()
        if settings is not None:
            self.set_settings(settings)
        if os.environ.get("RP_KIT_FAKE_CAPTURE_FAILURE"):
            from pathlib import Path
            Path(output).mkdir()
            (Path(output) / "partial").write_bytes(b"partial")
            raise DriverError("CAPTURE_FAILED", "Synthetic write failure")
        depth = np.full((24, 32), 1000, np.uint16)
        depth[8:16, 12:20] = 500
        depth[0, 0] = 0
        color = np.full((24, 32, 3), [20, 100, 200], np.uint8)
        report = write_bundle(output, color, depth, projection_intrinsic=INTRINSIC,
                              rgb_distortion={"model": "NONE"}, camera={**DEVICE, "vendor": "Driver kit tests",
                              "driver": "synthetic-camera", "driver_version": "0.1.0"},
                              camera_settings=self.settings, averaged_frames=frames or 1,
                              averaging_min_samples=1)
        return {"report": report}

    def get_settings(self):
        if not self.opened:
            raise DriverError("DEVICE_NOT_FOUND", "Open the fake device first")
        return {"camera_settings": deepcopy(self.settings)}

    def set_settings(self, settings, *, opening=False):
        if not self.opened and not opening:
            raise DriverError("DEVICE_NOT_FOUND", "Open the fake device first")
        validate_settings(settings, SCHEMA, self.settings["ranges"])
        applied = self.settings["applied"]["color"]
        requested = settings.get("color", {})
        automatic = requested.get("auto_exposure", applied["auto_exposure"])
        if "auto_exposure" in requested:
            applied["auto_exposure"] = automatic
        if "exposure" in requested and not automatic:
            applied["exposure"] = requested["exposure"]
        self.settings["requested"] = deepcopy(settings)
        return {"camera_settings": deepcopy(self.settings)}

    def close(self):
        self.opened = False
        return {}
