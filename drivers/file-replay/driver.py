# SPDX-License-Identifier: Apache-2.0
"""Public, hardware-free camera serving aligned recorded RGB-D bundles."""

from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys

import numpy as np

from rp_driver_kit import Driver, DriverError, serve, validate_bundle, validate_settings, write_bundle
from rp_driver_kit.png import read_png

VERSION = "0.1.0"
SCHEMA = {"vendor": {
    "sequence": {"type": "string", "enum": ["round_robin", "fixed"], "default": "round_robin"},
    "recording": {"type": "string", "default": ""},
}}
REQUIRED_FILES = ("report.json", "color.png", "depth_raw.npy")


class FileReplayDriver(Driver):
    def __init__(self):
        data = Path(os.environ.get("ROBOT_PLANNER_DRIVER_DATA", "."))
        self.source = Path(os.environ.get("RP_FILE_REPLAY_DIR", str(data / "replay"))).resolve()
        digest = hashlib.sha256(str(self.source).encode("utf-8")).hexdigest()[:12]
        self.device = {"serial": "replay-" + digest, "model": "File replay", "vendor": "Robot Planner",
                       "firmware": "", "connection": "file"}
        self.opened = False
        self.next_index = 0
        self.settings = {"requested": {}, "applied": {"vendor": {"sequence": "round_robin", "recording": ""}},
                         "ranges": {}, "unsupported": []}

    def describe(self):
        return {"protocol": 1, "driver": {"id": "file-replay", "version": VERSION},
                "capabilities": {"acquisition": "snapshot", "color": True, "depth": True,
                    "ir": False, "confidence": False,
                    "averaging": {"supported": False, "default_frames": 1, "max_frames": 1},
                    "working_range_mm": {"min": 0, "max": 3000}, "typical_capture_ms": 500,
                    "open_timeout_ms": 5000, "capture_timeout_ms": 5000, "idle_close_s": None,
                    "depth_noise_mm_at": None}, "settings_schema": deepcopy(SCHEMA)}

    def _recordings(self):
        if not self.source.is_dir():
            return []
        try:
            folders = sorted(self.source.iterdir(), key=lambda folder: folder.name)
        except OSError as error:
            print(f"Cannot read replay source {self.source}: {error}", file=sys.stderr)
            return []
        recordings = []
        for folder in folders:
            if not folder.is_dir() or not all((folder / name).is_file() for name in REQUIRED_FILES):
                continue
            try:
                report = validate_bundle(folder)
                # v1 validation alone does not require an explicit alignment flag.
                if report.get("aligned") is not True:
                    raise ValueError("Recording is not aligned to colour")
            except ValueError as error:
                print(f"Skipping replay recording {folder.name}: {error}", file=sys.stderr)
                continue
            recordings.append((folder, report))
        return recordings

    def list_devices(self):
        return {"devices": [{**self.device, "address": None, "licensed": True}] if self._recordings() else []}

    def open(self, serial=None, settings=None):
        if serial not in (None, self.device["serial"]) or not self._recordings():
            raise DriverError("DEVICE_NOT_FOUND", "No usable recordings for this replay device")
        if settings is not None:
            self._apply_settings(settings)
        self.opened = True
        return {"device": deepcopy(self.device), "camera_settings": deepcopy(self.settings)}

    def _require_open(self):
        if not self.opened:
            raise DriverError("DEVICE_NOT_FOUND", "Open the replay device first")

    def _apply_settings(self, settings):
        validate_settings(settings, SCHEMA)
        self.settings["applied"]["vendor"].update(settings.get("vendor", {}))
        self.settings["requested"] = deepcopy(settings)

    def get_settings(self):
        self._require_open()
        return {"camera_settings": deepcopy(self.settings)}

    def set_settings(self, settings):
        self._require_open()
        self._apply_settings(settings)
        return {"camera_settings": deepcopy(self.settings)}

    def capture(self, output, settings=None, frames=None):
        output = Path(output)
        if output.exists() or output.is_symlink() or not output.parent.is_dir():
            raise DriverError("OUTPUT_INVALID", "output must not exist and its parent must exist")
        if frames is not None and (type(frames) is not int or frames != 1):
            raise DriverError("REQUEST_INVALID", "File replay supports one recorded capture, frames must be 1 or null")
        if not self.opened:
            self.open(settings=settings)
        elif settings is not None:
            self.set_settings(settings)
        recordings = self._recordings()
        if not recordings:
            raise DriverError("DEVICE_NOT_FOUND", "No usable recordings remain in the replay source")
        vendor = self.settings["applied"]["vendor"]
        if vendor["sequence"] == "fixed":
            selected = next((item for item in recordings if item[0].name == vendor["recording"]), None)
            if selected is None:
                raise DriverError("SETTINGS_INVALID", "vendor.recording must name a usable recording in the replay source")
        else:
            selected = recordings[self.next_index % len(recordings)]
        folder, recorded = selected
        try:
            color = read_png(folder / "color.png")
            depth = np.load(folder / "depth_raw.npy", allow_pickle=False)
        except (OSError, ValueError) as error:
            raise DriverError("CAPTURE_FAILED", f"Cannot read replay recording {folder.name}: {error}") from error
        report_path = write_bundle(output, color, depth,
            projection_intrinsic=recorded["projection_intrinsic"], rgb_distortion=recorded["rgb_distortion"],
            camera={**self.device, "driver": "file-replay", "driver_version": VERSION},
            camera_settings=self.settings, scale_mm=recorded["depth"]["scale_mm"], timestamp=recorded["timestamp"],
            averaged_frames=recorded["depth"].get("averaged_frames"),
            averaging_min_samples=recorded["depth"].get("averaging_min_samples"))
        try:
            report = json.loads(Path(report_path).read_text(encoding="utf-8"))
            original = recorded.get("camera", {})
            report["replayed_from"] = {"recording": folder.name,
                                       "model": original.get("model"), "serial": original.get("serial")}
            # The kit has no report-extension argument; atomically commit provenance
            # before returning the completed capture to the host.
            temporary = output / ".report.json.tmp"
            temporary.write_text(json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2) + "\n", encoding="utf-8")
            temporary.replace(report_path)
        except Exception:
            shutil.rmtree(output)
            raise
        if vendor["sequence"] == "round_robin":
            self.next_index = (self.next_index + 1) % len(recordings)
        return {"report": report_path}

    def close(self):
        self.opened = False
        return {}


if __name__ == "__main__":
    serve(FileReplayDriver)
