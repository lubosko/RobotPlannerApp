# SPDX-License-Identifier: Apache-2.0
"""Run the contract's standalone conformance checks against a driver manifest."""

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import queue
import re
import subprocess
import sys
import tempfile
import threading

from .bundle import validate_bundle
from .errors import ERROR_CODES
from ._workspace import TemporaryWorkspace


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _relative(folder, name):
    _require(isinstance(name, str) and bool(name), "Expected a relative file path")
    target = (folder / name).resolve()
    _require(not Path(name).is_absolute() and target.is_relative_to(folder), "File path escapes the driver folder")
    return target


def load_manifest(path):
    """Validate the manifest/checksums; return (manifest, resolved command)."""
    path = Path(path).resolve()
    manifest = json.loads(path.read_text(encoding="utf-8"))
    _require(isinstance(manifest, dict), "Manifest must be an object")
    _require(type(manifest.get("manifest")) is int and manifest["manifest"] == 1, "Expected manifest 1")
    _require(manifest.get("kind") == "camera", "Expected camera kind")
    _require(type(manifest.get("protocol")) is int and manifest["protocol"] == 1, "Unsupported protocol")
    for key in ("name", "vendor", "licence", "id", "version"):
        _require(isinstance(manifest.get(key), str) and manifest[key], f"Missing {key}")
    _require(re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9.+-]*", manifest["licence"]), "Expected a licence identifier")
    _require(re.fullmatch(r"[a-z0-9-]{3,40}", manifest["id"]), "Invalid driver id")
    _require(re.fullmatch(r"(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)", manifest["version"]), "Invalid version")
    command = manifest.get("command")
    _require(isinstance(command, list) and command and all(isinstance(v, str) and v for v in command), "Invalid command")
    folder = path.parent
    python = sys.executable
    if "runtime" in manifest:
        python = str(_relative(folder, manifest["runtime"]))
        _require(Path(python).is_file(), "Manifest runtime does not exist")
    if "models" in manifest:
        _require(isinstance(manifest["models"], list) and all(isinstance(v, str) for v in manifest["models"]), "Invalid models")
    if "pythonpath" in manifest:
        entries = manifest["pythonpath"]
        _require(isinstance(entries, list) and all(isinstance(v, str) and v for v in entries), "Invalid pythonpath")
        for entry in entries:
            _require(not Path(entry).is_absolute() and (folder / entry).is_dir(),
                     f"pythonpath entry must be an existing relative folder: {entry}")
    if "files" in manifest:
        _require(isinstance(manifest["files"], dict), "files must be an object")
        for name, checksum in manifest["files"].items():
            _require(isinstance(checksum, str) and re.fullmatch(r"[0-9a-fA-F]{64}", checksum), "Invalid SHA-256")
            _require(hashlib.sha256(_relative(folder, name).read_bytes()).hexdigest() == checksum.lower(), f"Checksum mismatch: {name}")
    command = [v.replace("{dir}", str(folder)).replace("{python}", python) for v in command]
    return manifest, command


def _settings_report(report):
    _require(isinstance(report, dict), "Missing settings report")
    for key in ("requested", "applied", "ranges"):
        _require(isinstance(report.get(key), dict), f"Invalid settings {key}")
    _require(isinstance(report.get("unsupported"), list) and all(isinstance(v, str) for v in report["unsupported"]), "Invalid unsupported settings")


def _describe(result, manifest):
    _require(result.get("protocol") == 1 and type(result["protocol"]) is int, "describe protocol mismatch")
    _require(result.get("driver") == {"id": manifest["id"], "version": manifest["version"]}, "describe identity mismatch")
    caps = result["capabilities"]
    _require(caps["acquisition"] in ("streaming", "snapshot"), "Invalid acquisition")
    for key in ("color", "depth", "ir", "confidence"):
        _require(type(caps[key]) is bool, f"Invalid capability {key}")
    _require(caps["color"] and caps["depth"], "RGB-D is required")
    average = caps["averaging"]
    _require(type(average["supported"]) is bool, "Invalid averaging flag")
    _require(type(average["default_frames"]) is int and type(average["max_frames"]) is int and 1 <= average["default_frames"] <= average["max_frames"], "Invalid averaging limits")
    for key in ("typical_capture_ms", "open_timeout_ms", "capture_timeout_ms"):
        _require(type(caps[key]) in (int, float) and math.isfinite(caps[key]) and caps[key] > 0, f"Invalid {key}")
    idle = caps["idle_close_s"]
    _require(idle is None or type(idle) in (int, float) and math.isfinite(idle) and idle >= 0, "Invalid idle close")
    working = caps["working_range_mm"]
    _require(all(type(working[k]) in (int, float) and math.isfinite(working[k]) for k in ("min", "max")) and 0 <= working["min"] < working["max"], "Invalid working range")
    _require(caps["depth_noise_mm_at"] is None or isinstance(caps["depth_noise_mm_at"], dict), "Invalid depth noise")
    schema = result["settings_schema"]
    _require(isinstance(schema, dict), "Invalid settings schema")
    for channel, group in schema.items():
        _require(channel in {"color", "depth", "vendor"} and isinstance(group, dict), "Invalid schema channel")
        for rule in group.values():
            _require(isinstance(rule, dict) and rule.get("type") in {"boolean", "integer", "number", "string"}, "Invalid setting schema")


class _Client:
    def __init__(self, command, folder, data, licences, pythonpath=()):
        self.log = tempfile.TemporaryFile()
        env = os.environ.copy()
        # Resolve relative entries before changing the subprocess working dir.
        entries = [str((folder / entry).resolve()) for entry in pythonpath]
        entries.extend(str(Path(v).resolve()) for v in env.get("PYTHONPATH", "").split(os.pathsep) if v)
        env["PYTHONPATH"] = os.pathsep.join(entries)
        env["ROBOT_PLANNER_DRIVER_DATA"] = str(data)
        env["ROBOT_PLANNER_LICENCE_DIR"] = env.get("ROBOT_PLANNER_LICENCE_DIR", str(licences))
        try:
            self.process = subprocess.Popen(command, cwd=folder, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                            stderr=self.log, env=env)
        except BaseException:
            self.log.close()
            raise
        self.lines = queue.Queue()
        self.sequence = 0
        self.reader = threading.Thread(target=self._read, daemon=True)
        self.reader.start()

    def _read(self):
        try:
            for line in self.process.stdout:
                self.lines.put(line)
        finally:
            self.lines.put(None)

    def request(self, op, params=None, *, error=None, timeout=5):
        self.sequence += 1
        request = {"id": self.sequence, "op": op, "params": params or {}}
        self.process.stdin.write((json.dumps(request) + "\n").encode("utf-8"))
        self.process.stdin.flush()
        try:
            line = self.lines.get(timeout=timeout)
        except queue.Empty as exc:
            raise ValueError(f"Timeout in {op}") from exc
        _require(line is not None, f"Driver exited in {op}")
        _require(line.endswith(b"\n"), "Protocol line lacks newline")
        response = json.loads(line.decode("utf-8"), parse_constant=lambda v: (_ for _ in ()).throw(ValueError(v)))
        _require(isinstance(response, dict) and type(response.get("id")) is int and response["id"] == self.sequence, "Invalid response id")
        _require(type(response.get("ok")) is bool, "Missing boolean ok")
        if error is None:
            _require(response["ok"] and isinstance(response.get("result"), dict), f"{op} failed: {response}")
            return response["result"]
        _require(not response["ok"], f"{op} unexpectedly succeeded")
        failure = response["error"]
        _require(failure["code"] in ERROR_CODES and failure["code"] == error and isinstance(failure["message"], str) and type(failure["fatal"]) is bool and not failure["fatal"], f"Unexpected error: {failure}")
        return failure

    def eof(self):
        self.process.stdin.close()
        self.process.wait(timeout=2)
        self.reader.join(timeout=1)
        _require(self.process.returncode == 0, f"Driver exit code {self.process.returncode}")
        _require(not self.reader.is_alive(), "stdout was not closed on EOF")
        _require(self.lines.get_nowait() is None and self.lines.empty(), "Extra output on stdout")

    def dispose(self):
        if self.process.poll() is None:
            self.process.kill()
        self.process.wait(timeout=2)
        self.process.stdin.close()
        self.process.stdout.close()
        self.reader.join(timeout=1)
        self.log.close()


def _out_of_range(schema, settings):
    for channel, group in schema.items():
        for key, rule in group.items():
            if rule["type"] not in {"integer", "number"}:
                continue
            limits = settings["ranges"].get(channel, {}).get(key, {})
            low = limits.get("min", rule.get("minimum"))
            high = limits.get("max", rule.get("maximum"))
            if high is not None or low is not None:
                delta = max(1, abs(limits.get("step", rule.get("step", 1))))
                value = high + delta if high is not None else low - delta
                if rule["type"] == "integer":
                    value = math.ceil(value) if high is not None else math.floor(value)
                return {channel: {key: value}}
    return None


def run_conformance(manifest_path, *, device=False, emit=print):
    """Print PASS/FAIL checks or SKIP for an inapplicable check; return status."""
    client = None
    check = "manifest"
    try:
        manifest, command = load_manifest(manifest_path)
        emit("PASS manifest")
        with TemporaryWorkspace(prefix="rp-driver-conformance-") as temporary:
            root = Path(temporary)
            (root / "data").mkdir()
            (root / "licences").mkdir()
            client = _Client(command, Path(manifest_path).resolve().parent, root / "data", root / "licences",
                             pythonpath=manifest.get("pythonpath", []))
            check = "describe"
            description = client.request("describe")
            _describe(description, manifest)
            emit("PASS describe")
            check = "unknown operation"
            client.request("__unknown__", error="REQUEST_INVALID")
            emit("PASS unknown operation")
            if device:
                check = "list_devices"
                devices = client.request("list_devices")["devices"]
                _require(isinstance(devices, list) and devices, "No connected device")
                for item in devices:
                    _require(all(isinstance(item[k], str) for k in ("serial", "model", "firmware", "connection")), "Invalid device identity")
                    _require(item["address"] is None or isinstance(item["address"], str), "Invalid address")
                    _require(item["licensed"] is None or type(item["licensed"]) is bool, "Invalid licence status")
                emit("PASS list_devices")
                check = "open"
                opened = client.request("open", {"serial": devices[0]["serial"], "settings": None}, timeout=description["capabilities"]["open_timeout_ms"] / 1000)
                _require(opened["device"]["serial"] == devices[0]["serial"], "Opened a different device")
                _settings_report(opened["camera_settings"])
                emit("PASS open")
                for i in range(3):
                    check = f"capture {i + 1}"
                    output = root / f"capture-{i}.rgbd"
                    result = client.request("capture", {"output": str(output), "settings": None, "frames": None}, timeout=description["capabilities"]["capture_timeout_ms"] / 1000 + 1)
                    _require(Path(result["report"]).resolve() == output / "report.json", "Unexpected report path")
                    report = validate_bundle(output)
                    _require(report["contract"] == 2, "Drivers must produce v2 bundles")
                    _require(report["camera"]["serial"] == opened["device"]["serial"] and report["camera"]["driver"] == manifest["id"] and report["camera"]["driver_version"] == manifest["version"], "Bundle identity mismatch")
                    emit(f"PASS {check}")
                check = "get_settings"
                settings = client.request("get_settings")["camera_settings"]
                _settings_report(settings)
                emit("PASS get_settings")
                check = "out-of-range settings"
                invalid = _out_of_range(description["settings_schema"], settings)
                if invalid is None:
                    emit("SKIP out-of-range settings: driver exposes no ranged numeric setting")
                else:
                    client.request("set_settings", {"settings": invalid}, error="SETTINGS_INVALID")
                    emit("PASS out-of-range settings")
                check = "existing output"
                client.request("capture", {"output": str(root)}, error="OUTPUT_INVALID")
                _require(root.is_dir(), "Driver removed an existing output")
                emit("PASS existing output")
                check = "close"
                _require(client.request("close") == {}, "close must return an empty object")
                emit("PASS close")
            check = "EOF exit and protocol-only stdout"
            client.eof()
            emit("PASS EOF exit")
            emit("PASS protocol-only stdout")
            client.dispose()
            client = None
        return 0
    except Exception as error:
        emit(f"FAIL {check}: {error}")
        return 1
    finally:
        if client is not None:
            client.dispose()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--device", action="store_true")
    args = parser.parse_args()
    return run_conformance(args.manifest, device=args.device)


if __name__ == "__main__":
    sys.exit(main())
