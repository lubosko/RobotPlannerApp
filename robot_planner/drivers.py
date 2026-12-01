"""Process-isolated camera driver discovery and protocol-v1 host.

This module deliberately does not import the separately licensed driver kit.
Drivers are started lazily; discovering a manifest never executes its command.
"""

from __future__ import annotations

from copy import deepcopy
import hashlib
import json
import math
import os
from pathlib import Path
import queue
import re
import subprocess
import sys
import threading

from .bundle import validate_bundle
from .core import Rejected


_ROOT = Path(__file__).resolve().parent.parent
_ID = re.compile(r"[a-z0-9-]{3,40}\Z")
_VERSION = re.compile(r"(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)\Z")
_STATUS = {
    "REQUEST_INVALID": 422, "SETTINGS_INVALID": 422, "OUTPUT_INVALID": 422,
    "DEVICE_AMBIGUOUS": 409, "DEVICE_BUSY": 409,
    "LICENCE_REQUIRED": 403, "LICENCE_INVALID": 403, "CAPTURE_TIMEOUT": 504,
}


def _reject(code, detail=None, status=None):
    error = Rejected(code, status or (504 if code == "CAMERA_TIMEOUT" else 503))
    error.detail = detail
    return error


def _json(text):
    def invalid_constant(value):
        raise ValueError(f"Non-JSON constant: {value}")
    return json.loads(text, parse_constant=invalid_constant)


def _inside(path, root):
    return path.resolve().is_relative_to(root.resolve())


def _load_manifest(path):
    """Return a manifest or a host rejection with a diagnostic detail."""
    try:
        manifest = _json(path.read_text(encoding="utf-8"))
        if not isinstance(manifest, dict):
            raise ValueError("Manifest must be an object")
        for field in ("manifest", "protocol"):
            if type(manifest.get(field)) is not int:
                raise ValueError(f"{field} must be an integer")
        if manifest["manifest"] != 1:
            raise ValueError("manifest must equal 1")
        for field in ("kind", "id", "name", "vendor", "version", "licence"):
            if not isinstance(manifest.get(field), str) or not manifest[field].strip():
                raise ValueError(f"{field} must be a nonempty string")
        if manifest["kind"] != "camera":
            raise ValueError("kind must equal camera")
        if not _ID.fullmatch(manifest["id"]):
            raise ValueError("id must contain 3-40 lower-case letters, digits or hyphens")
        if not _VERSION.fullmatch(manifest["version"]):
            raise ValueError("version must be MAJOR.MINOR.PATCH")
        if manifest["protocol"] != 1:
            raise _reject("CAMERA_DRIVER_PROTOCOL_UNSUPPORTED", "protocol must equal 1")
        command = manifest.get("command")
        if not isinstance(command, list) or not command or any(
            not isinstance(part, str) or not part.strip() for part in command
        ):
            raise ValueError("command must be a nonempty list of nonempty strings")
        folder = path.parent
        if "runtime" in manifest:
            runtime = manifest["runtime"]
            if (not isinstance(runtime, str) or not runtime or Path(runtime).is_absolute()
                    or not _inside(folder / runtime, folder)):
                raise ValueError("runtime must be a relative path inside the driver folder")
        for field in ("models", "pythonpath"):
            if field in manifest and (not isinstance(manifest[field], list) or any(
                not isinstance(item, str) or not item for item in manifest[field]
            )):
                raise ValueError(f"{field} must be a list of nonempty strings")
        for entry in manifest.get("pythonpath", []):
            if Path(entry).is_absolute() or not (folder / entry).is_dir():
                raise ValueError(f"pythonpath entry must be an existing relative folder: {entry}")
        files = manifest.get("files", {})
        if not isinstance(files, dict):
            raise ValueError("files must be an object")
        for name, expected in files.items():
            if (not name or Path(name).is_absolute() or not _inside(folder / name, folder)):
                raise ValueError(f"files path must stay inside the driver folder: {name}")
            if not isinstance(expected, str) or not re.fullmatch(r"[a-fA-F0-9]{64}", expected):
                raise ValueError(f"files checksum must be SHA-256 hex: {name}")
            with (folder / name).open("rb") as stream:
                actual = hashlib.file_digest(stream, "sha256").hexdigest()
            if actual != expected.lower():
                raise ValueError(f"files checksum mismatch: {name}")
        return manifest
    except (OSError, ValueError, TypeError) as error:
        raise _reject("CAMERA_DRIVER_INVALID", str(error)) from error


class DriverHost:
    """Find drivers and share one lazy session per selected camera driver.

    Each of the four search locations can be replaced independently. Missing
    directories are ignored. ``scan`` returns JSON-friendly diagnostic records
    with ``path``, ``manifest``, ``state``, ``reason`` and ``code``.
    """

    def __init__(self, data_root=None, *, env_drivers_dir=None,
                 program_data_drivers_dir=None, installed_drivers_dir=None,
                 source_drivers_dir=None, camera_runtime_config=None):
        self.data_root = Path(data_root or Path(os.environ.get("ProgramData", "C:/ProgramData")) / "RobotPlanner").resolve()
        application = Path(sys.executable).parent if getattr(sys, "frozen", False) else _ROOT
        self.search_paths = [
            env_drivers_dir if env_drivers_dir is not None else os.environ.get("ROBOT_PLANNER_DRIVERS_DIR"),
            program_data_drivers_dir if program_data_drivers_dir is not None else self.data_root / "drivers",
            installed_drivers_dir if installed_drivers_dir is not None else application / "drivers",
            source_drivers_dir if source_drivers_dir is not None else _ROOT / "drivers",
        ]
        self.camera_runtime_config = Path(camera_runtime_config) if camera_runtime_config else _ROOT / "camera-runtime.json"
        self._records = None
        self._sessions = {}
        self._lock = threading.RLock()

    def scan(self):
        with self._lock:
            records, seen = [], set()
            for location in self.search_paths:
                if location is None:
                    continue
                root = Path(location).resolve()
                if root in seen:
                    continue
                seen.add(root)
                for path in sorted(root.glob("*/driver.json")):
                    record = {"path": str(path), "manifest": None, "state": "active", "reason": None, "code": None}
                    try:
                        record["manifest"] = _load_manifest(path)
                    except Rejected as error:
                        record.update(state="invalid", reason=error.detail, code=error.code)
                        # Retain a readable invalid manifest for the discovery UI.
                        try:
                            value = _json(path.read_text(encoding="utf-8"))
                            if isinstance(value, dict):
                                record["manifest"] = value
                        except (OSError, ValueError):
                            pass
                    records.append(record)
            winners = {}
            for record in records:
                if record["state"] == "invalid":
                    continue
                manifest = record["manifest"]
                identifier = manifest["id"]
                previous = winners.get(identifier)
                version = tuple(map(int, manifest["version"].split(".")))
                if previous is None or version > tuple(map(int, previous["manifest"]["version"].split("."))):
                    winners[identifier] = record
            for record in records:
                if record["state"] == "active" and winners[record["manifest"]["id"]] is not record:
                    winner = winners[record["manifest"]["id"]]
                    record.update(state="shadowed", reason=f"Selected {winner['path']} version {winner['manifest']['version']}")
            self._records = records
            return deepcopy(records)

    def camera_drivers(self):
        """Return the active camera records; scan lazily on the first call."""
        with self._lock:
            if self._records is None:
                self.scan()
            return deepcopy([record for record in self._records if record["state"] == "active"])

    def session(self, driver_id):
        with self._lock:
            active = next((record for record in self.camera_drivers() if record["manifest"]["id"] == driver_id), None)
            if active is None:
                invalid = next((record for record in self._records if record["manifest"]
                                and record["manifest"].get("id") == driver_id and record["state"] == "invalid"), None)
                if invalid:
                    raise _reject(invalid["code"], invalid["reason"])
                raise _reject("CAMERA_DRIVER_NOT_FOUND", driver_id)
            session = self._sessions.get(driver_id)
            if session is None or session.record != active:
                if session is not None:
                    session.shutdown()
                session = DriverSession(self, active)
                self._sessions[driver_id] = session
            return session

    def shutdown(self):
        with self._lock:
            for session in self._sessions.values():
                session.shutdown()

    def _python(self, manifest, folder):
        candidates = []
        if manifest.get("runtime"):
            candidates.append(folder / manifest["runtime"])
        candidates.append(os.environ.get("ROBOT_PLANNER_DRIVER_PYTHON"))
        camera_python = os.environ.get("ROBOT_PLANNER_CAMERA_PYTHON")
        if not camera_python:
            try:
                config = _json(self.camera_runtime_config.read_text(encoding="utf-8"))
                camera_python = config.get("python") if isinstance(config, dict) else None
            except (OSError, ValueError):
                pass
        if isinstance(camera_python, str) and camera_python:
            camera_path = Path(camera_python)
            candidates.append(camera_path if camera_path.is_absolute() else self.camera_runtime_config.parent / camera_path)
        for candidate in candidates:
            if candidate and Path(candidate).is_file():
                return str(Path(candidate).resolve())
        raise _reject("CAMERA_DRIVER_INVALID", "No configured driver Python exists")


class DriverSession:
    """One serialized protocol connection; failed requests are never replayed."""

    SIMPLE_TIMEOUT_S = 5.0
    EOF_TIMEOUT_S = 2.0
    MAX_RESPONSE_BYTES = 1024 * 1024

    def __init__(self, host, record):
        self.host, self.record = host, record
        self._lock = threading.Lock()
        self._process = None
        self._idle_timer = None
        self._description = None
        self._opened = False
        self._next_id = 1

    def _start(self):
        if self._process is not None:
            if self._process.poll() is not None:
                self._stop(kill=True)
                raise _reject("CAMERA_DRIVER_EXITED", "Driver exited between requests")
            return
        path = Path(self.record["path"])
        manifest = _load_manifest(path)
        if manifest != self.record["manifest"]:
            raise _reject("CAMERA_DRIVER_INVALID", "Manifest changed; scan again before starting")
        folder = path.parent
        command = list(manifest["command"])
        python = self.host._python(manifest, folder) if any("{python}" in part for part in command) else ""
        command = [part.replace("{python}", python).replace("{dir}", str(folder)) for part in command]
        data = self.host.data_root / "driver-data" / manifest["id"]
        licences = self.host.data_root / "licences"
        env = os.environ.copy()
        entries = [str((folder / entry).resolve()) for entry in manifest.get("pythonpath", [])]
        if entries:
            env["PYTHONPATH"] = os.pathsep.join(entries + ([env["PYTHONPATH"]] if env.get("PYTHONPATH") else []))
        env.update(ROBOT_PLANNER_DRIVER_DATA=str(data), ROBOT_PLANNER_LICENCE_DIR=str(licences))
        try:
            data.mkdir(parents=True, exist_ok=True)
            licences.mkdir(parents=True, exist_ok=True)
            with (data / "driver.log").open("ab") as log:
                self._process = subprocess.Popen(
                    command, cwd=folder, env=env, stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE, stderr=log,
                    creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
                )
        except OSError as error:
            raise _reject("CAMERA_DRIVER_EXITED", str(error)) from error

    def _cancel_idle(self):
        if self._idle_timer is not None:
            self._idle_timer.cancel()
            self._idle_timer = None

    def _stop(self, *, kill):
        self._cancel_idle()
        process, self._process = self._process, None
        self._description, self._opened = None, False
        if process is None:
            return
        if kill and process.poll() is None:
            process.kill()
        # Kill first on failure, so even a thread blocked in write can unwind.
        if process.stdin is not None:
            try:
                process.stdin.close()
            except OSError:
                pass
        try:
            process.wait(timeout=self.EOF_TIMEOUT_S)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()
        if process.stdout is not None:
            process.stdout.close()

    def _exchange(self, op, params, timeout):
        process = self._process
        identifier = self._next_id
        self._next_id += 1
        payload = (json.dumps({"id": identifier, "op": op, "params": params}, allow_nan=False) + "\n").encode("utf-8")
        answers = queue.Queue(maxsize=1)

        def exchange():
            try:
                process.stdin.write(payload)
                process.stdin.flush()
                answers.put(process.stdout.readline(self.MAX_RESPONSE_BYTES + 1))
            except (OSError, ValueError) as error:
                answers.put(error)

        threading.Thread(target=exchange, daemon=True).start()
        try:
            line = answers.get(timeout=timeout)
        except queue.Empty as error:
            self._stop(kill=True)
            raise _reject("CAMERA_TIMEOUT", f"{op} exceeded {timeout:g} seconds") from error
        if isinstance(line, Exception) or not line:
            self._stop(kill=True)
            raise _reject("CAMERA_DRIVER_EXITED", str(line))
        try:
            if len(line) > self.MAX_RESPONSE_BYTES or not line.endswith(b"\n"):
                raise ValueError("Response is oversized or has no newline")
            answer = _json(line.decode("utf-8"))
            if (not isinstance(answer, dict) or type(answer.get("id")) is not int
                    or answer["id"] != identifier or type(answer.get("ok")) is not bool):
                raise ValueError("Response must echo the integer id and contain boolean ok")
            if answer["ok"]:
                if not isinstance(answer.get("result"), dict):
                    raise ValueError("Successful response must contain an object result")
            else:
                error = answer.get("error")
                if (not isinstance(error, dict) or not isinstance(error.get("code"), str)
                        or not re.fullmatch(r"[A-Z][A-Z0-9_]*", error["code"])
                        or not isinstance(error.get("message"), str)
                        or type(error.get("fatal")) is not bool):
                    raise ValueError("Error response must contain code, message and boolean fatal")
        except (ValueError, UnicodeError) as error:
            self._stop(kill=True)
            raise _reject("CAMERA_DRIVER_PROTOCOL_ERROR", str(error)) from error
        if not answer["ok"]:
            error = answer["error"]
            if error["fatal"]:
                self._stop(kill=True)
            raise _reject("CAMERA_" + error["code"], error, _STATUS.get(error["code"], 503))
        return answer["result"]

    def _describe(self):
        result = self._exchange("describe", {}, self.SIMPLE_TIMEOUT_S)
        try:
            if type(result.get("protocol")) is not int or result["protocol"] != 1:
                raise _reject("CAMERA_DRIVER_PROTOCOL_UNSUPPORTED", "describe protocol must equal 1")
            identity = result.get("driver")
            expected = self.record["manifest"]
            if not isinstance(identity, dict) or any(identity.get(key) != expected[key] for key in ("id", "version")):
                raise ValueError("describe driver identity differs from the manifest")
            capabilities = result.get("capabilities")
            if not isinstance(capabilities, dict) or not isinstance(result.get("settings_schema"), dict):
                raise ValueError("describe requires capabilities and settings_schema objects")
            if capabilities.get("acquisition") not in ("streaming", "snapshot"):
                raise ValueError("Invalid acquisition capability")
            for key in ("color", "depth", "ir", "confidence"):
                if type(capabilities.get(key)) is not bool:
                    raise ValueError(f"{key} capability must be boolean")
            for key in ("open_timeout_ms", "capture_timeout_ms"):
                value = capabilities.get(key)
                if type(value) not in (float, int) or not math.isfinite(value) or value <= 0:
                    raise ValueError(f"{key} must be a positive finite number")
            idle = capabilities["idle_close_s"]
            if idle is not None and (type(idle) not in (int, float) or not math.isfinite(idle) or idle < 0):
                raise ValueError("idle_close_s must be null or a nonnegative finite number")
        except (ValueError, KeyError, Rejected) as error:
            self._stop(kill=True)
            if isinstance(error, Rejected):
                raise
            raise _reject("CAMERA_DRIVER_PROTOCOL_ERROR", str(error)) from error
        self._description = result
        return deepcopy(result)

    def _schedule_idle(self):
        if not self._opened or self._process is None or self._description is None:
            return
        delay = self._description["capabilities"]["idle_close_s"]
        if delay is None:
            return
        timer = threading.Timer(delay, self._close_idle)
        timer.daemon = True
        self._idle_timer = timer
        timer.start()

    def _close_idle(self):
        with self._lock:
            # A cancelled timer can already be waiting for this lock.
            if self._idle_timer is not threading.current_thread():
                return
            self._idle_timer = None
            try:
                self._exchange("close", {}, self.SIMPLE_TIMEOUT_S)
                self._opened = False
            except Rejected:
                self._stop(kill=True)

    def _request(self, op, params):
        with self._lock:
            self._cancel_idle()
            try:
                self._start()
                if op == "describe":
                    return self._describe()
                if self._description is None:
                    self._describe()
                capabilities = self._description["capabilities"]
                timeout = self.SIMPLE_TIMEOUT_S
                if op == "open":
                    timeout = capabilities["open_timeout_ms"] / 1000
                elif op == "capture":
                    timeout = capabilities["capture_timeout_ms"] / 1000 + 1
                # A failed capture/open may still have started a stream.
                if op in ("open", "capture"):
                    self._opened = True
                result = self._exchange(op, params, timeout)
                if op == "close":
                    self._opened = False
                if op == "capture":
                    self._check_bundle(result, Path(params["output"]))
                return result
            finally:
                self._schedule_idle()

    @staticmethod
    def _check_bundle(result, output):
        try:
            report = result.get("report")
            if not isinstance(report, str) or not report:
                raise ValueError("capture result must name report.json")
            path = Path(report)
            if not path.is_absolute():
                path = output / path
            if not _inside(path, output) or path.resolve() != (output / "report.json").resolve():
                raise ValueError("Returned report must be output/report.json inside the requested output")
            problems = validate_bundle(output)
        except (OSError, ValueError, TypeError) as error:
            problems = [{"code": "BUNDLE_REPORT_INVALID", "message": str(error)}]
        if problems:
            raise _reject("CAMERA_BUNDLE_INVALID", problems)

    def describe(self):
        return self._request("describe", {})

    def list_devices(self):
        return self._request("list_devices", {})

    def open(self, serial=None, settings=None):
        return self._request("open", {"serial": serial, "settings": settings})

    def capture(self, output, settings=None, frames=None):
        return self._request("capture", {"output": str(Path(output).resolve()), "settings": settings, "frames": frames})

    def get_settings(self):
        return self._request("get_settings", {})

    def set_settings(self, settings):
        return self._request("set_settings", {"settings": settings})

    def close(self):
        return self._request("close", {})

    @property
    def description(self):
        """A copy of the cached describe result, or None before the first request."""
        return deepcopy(self._description)

    def shutdown(self):
        """Send EOF after the active request, then kill after two seconds."""
        with self._lock:
            self._stop(kill=False)
