"""Vision stage 4 B: the OPC UA server for a PLC.

Specification: ``docs/VISION_TOOLS.md``, section "Stage 4" (user decisions of
2026-11-24: the OPC UA server runs inside Robot Planner and is free; the
licence gate of stage 4 A was removed the same day).
The OPC UA protocol itself lives in ``opcua_worker.py``, which runs in the
camera runtime (it has asyncua); this mixin of ``core.Planner`` starts and
stops it, answers its triggers with a capture and a vision process, and keeps
the status for the interface.
"""

from __future__ import annotations

import ipaddress
import json
import os
import subprocess
import threading
import time
from pathlib import Path

from .rgbd import RgbdError, point_from_pixel

DEFAULT_SETTINGS = {"enabled": False, "host": "0.0.0.0", "port": 4840, "username": None, "password": None}
NAMESPACE = "urn:robot-planner:vision"
REASON_CODES = {
    "NO_PART": 1, "COUNT_LOW": 2, "COUNT_HIGH": 3, "SIZE_OUT_OF_TOLERANCE": 4, "WRONG_COLOR": 5,
    "MEASUREMENT_NOT_FOUND": 6, "CODE_NOT_READ": 7, "CODE_MISMATCH": 8,
}
ERROR_PROGRAM_UNKNOWN = 1
ERROR_NOT_AT_INSPECT_A = 2
ERROR_CAPTURE_FAILED = 3
ERROR_VISION_FAILED = 4
ERROR_BUSY = 5
ERROR_OTHER = 9


def _rejected(code, status=409):
    from .core import Rejected

    return Rejected(code, status)


def validate_opcua_settings(raw, previous):
    """The OPC UA settings a technician may save (docs/VISION_TOOLS.md, stage 4B)."""
    invalid = _rejected("OPCUA_SETTINGS_INVALID", 422)
    if not isinstance(raw, dict):
        raise invalid
    enabled = raw.get("enabled", previous["enabled"])
    host = raw.get("host", previous["host"])
    port = raw.get("port", previous["port"])
    if type(enabled) is not bool or not isinstance(host, str) or isinstance(port, bool) or not isinstance(port, int):
        raise invalid
    try:
        if ipaddress.ip_address(host).version != 4:
            raise invalid
    except ValueError as error:
        raise invalid from error
    if not 1024 <= port <= 65535:
        raise invalid
    username = raw.get("username", previous["username"])
    if username is not None and (not isinstance(username, str) or not 1 <= len(username.strip()) <= 40):
        raise invalid
    username = username.strip() if username else None
    if "password" in raw:
        password = raw["password"]
    else:
        password = previous["password"] if username else None
    if username is None:
        password = None
    elif not isinstance(password, str) or not 8 <= len(password) <= 80:
        raise invalid
    return {"enabled": enabled, "host": host, "port": port, "username": username, "password": password}


def reason_code(judgment):
    """The OPC UA ReasonCode: 0 for OK, else the first applicable reason."""
    if judgment.get("ok"):
        return 0
    reasons = list(judgment.get("reasons") or [])
    for part in judgment.get("part_reasons") or []:
        reasons.extend(part)
    for name, code in sorted(REASON_CODES.items(), key=lambda item: item[1]):
        if name in reasons:
            return code
    return 9


def robot_angle_deg(angle_image_rad, camera_to_base):
    """A part angle from the image (clockwise from +u) as a turn about the
    controller's world Z, in degrees within (-180, 180].

    The image direction is carried into the base frame with the camera
    rotation; the controller world is the model base turned by -90 degrees
    about Z (controller X, Y = model y, -x).
    """
    import math

    rotation = [row[:3] for row in camera_to_base[:3]]
    direction = (math.cos(angle_image_rad), math.sin(angle_image_rad), 0.0)
    base = [sum(rotation[i][j] * direction[j] for j in range(3)) for i in range(3)]
    angle = math.degrees(math.atan2(base[1], base[0])) - 90.0
    while angle <= -180.0:
        angle += 360.0
    while angle > 180.0:
        angle -= 360.0
    return angle


class OpcuaCommandsMixin:
    opcua_process = None
    opcua_runtime = None
    opcua_sync_lock = threading.Lock()

    # Settings and status ---------------------------------------------------

    def _opcua_settings(self):
        return {**DEFAULT_SETTINGS, **(self.database.setting("opcua", {}) or {})}

    def opcua_settings_public(self):
        settings = self._opcua_settings()
        return {
            "enabled": settings["enabled"], "host": settings["host"], "port": settings["port"],
            "username": settings["username"], "password_set": bool(settings["password"]),
        }

    def opcua_state(self):
        runtime = dict(self.opcua_runtime or {})
        if runtime.get("status") in (None, "off"):
            # No worker: the status follows the current settings.
            runtime["status"] = "starting" if self._opcua_settings()["enabled"] else "off"
        runtime.pop("settings", None)  # holds the password; never sent to a client
        runtime.setdefault("checks", 0)
        runtime.setdefault("ignored", 0)
        return runtime

    def _opcua_save(self, p, actor):
        settings = validate_opcua_settings(p, self._opcua_settings())
        self.database.set_setting("opcua", settings)
        self.database.event(
            "OpcuaSettingsSaved",
            {key: settings[key] for key in ("enabled", "host", "port")} | {"login": bool(settings["username"])},
            actor,
        )
        self._opcua_sync_later()
        return self.opcua_settings_public()

    # Worker lifecycle --------------------------------------------------------

    def _opcua_sync_later(self):
        """Start or stop the worker after the command's transaction is committed."""
        threading.Thread(target=self._opcua_sync, daemon=True).start()

    def _opcua_sync(self):
        # One start or stop at a time: the start-up thread and a settings save
        # started two workers, the second failed on the bound port and the
        # server then talked to the dead one (end-to-end check, 2026-11-24).
        with self.opcua_sync_lock:
            self._opcua_sync_locked()

    def _opcua_sync_locked(self):
        with self.lock:
            settings = self._opcua_settings()
        wanted = settings["enabled"]
        running = self.opcua_process is not None and self.opcua_process.poll() is None
        if running and (not wanted or self.opcua_runtime.get("settings") != settings):
            self._opcua_stop()
            running = False
        if not wanted:
            self.opcua_runtime = {"status": "off",
                                  "checks": (self.opcua_runtime or {}).get("checks", 0),
                                  "ignored": (self.opcua_runtime or {}).get("ignored", 0)}
            return
        if not running:
            self._opcua_start(settings)

    def _opcua_start(self, settings):
        self.opcua_runtime = {"status": "starting", "settings": settings, "endpoint": None, "error": None,
                              "clients": None, "last_trigger_ns": None, "last_result": None,
                              "checks": (self.opcua_runtime or {}).get("checks", 0),
                              "ignored": (self.opcua_runtime or {}).get("ignored", 0)}
        try:
            python = self._vision_python()
        except Exception:
            self.opcua_runtime.update(status="failed", error="CAMERA_RUNTIME_NOT_CONFIGURED")
            return
        log = open(self.data / "opcua_worker.log", "ab")
        try:
            process = subprocess.Popen(
                [python, str(Path(__file__).with_name("opcua_worker.py"))],
                stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log,
                text=True, encoding="utf-8", bufsize=1,
                creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
            )
        except OSError as error:
            log.close()
            self.opcua_runtime.update(status="failed", error=str(error))
            return
        self.opcua_process = process
        self.opcua_write_lock = threading.Lock()
        self._opcua_send({"cmd": "config", "host": settings["host"], "port": settings["port"],
                          "username": settings["username"], "password": settings["password"],
                          "namespace": NAMESPACE})
        threading.Thread(target=self._opcua_read, args=(process, log), daemon=True).start()

    def _opcua_stop(self):
        process = self.opcua_process
        self.opcua_process = None
        if process is None:
            return
        try:
            process.stdin.write(json.dumps({"cmd": "stop"}) + "\n")
            process.stdin.flush()
            process.stdin.close()
        except (OSError, ValueError):
            pass
        try:
            process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            process.kill()

    def _opcua_send(self, message):
        process = self.opcua_process
        if process is None:
            return
        try:
            with self.opcua_write_lock:
                process.stdin.write(json.dumps(message) + "\n")
                process.stdin.flush()
        except (OSError, ValueError):
            pass

    def _opcua_ready(self):
        with self.lock:
            processes = self.database.profiles("vision_processes")
        return any(process.get("program_number") for process in processes)

    def _opcua_ready_update(self):
        if self.opcua_process is not None:
            self._opcua_send({"cmd": "ready", "ready": self._opcua_ready()})

    def _opcua_read(self, process, log):
        try:
            for line in process.stdout:
                try:
                    message = json.loads(line)
                except ValueError:
                    continue
                event = message.get("event")
                if event == "started":
                    self.opcua_runtime.update(status="running", endpoint=message.get("endpoint"), error=None)
                    self._opcua_send({"cmd": "ready", "ready": self._opcua_ready()})
                elif event == "trigger":
                    self.opcua_runtime["last_trigger_ns"] = time.time_ns()
                    threading.Thread(
                        target=self._opcua_check, args=(message.get("seq"), message.get("program")), daemon=True
                    ).start()
                elif event == "ignored_trigger":
                    self.opcua_runtime["ignored"] = self.opcua_runtime.get("ignored", 0) + 1
                elif event == "clients":
                    self.opcua_runtime["clients"] = message.get("count")
                elif event == "failed":
                    self.opcua_runtime.update(status="failed", error=message.get("error"))
        finally:
            log.close()
            if self.opcua_process is process:
                # The worker ended without being asked to.
                self.opcua_process = None
                if self.opcua_runtime.get("status") != "failed":
                    self.opcua_runtime.update(status="failed", error=self.opcua_runtime.get("error") or "WORKER_EXITED")

    # One PLC check ---------------------------------------------------------

    def _opcua_check(self, seq, program):
        started = time.time_ns()
        try:
            values = self._opcua_run_check(program)
        except _CheckError as error:
            values = {"error_code": error.code, "detail": error.detail}
        except Exception as error:  # the PLC gets an error code, never a hang
            values = {"error_code": ERROR_OTHER, "detail": type(error).__name__}
        with self.lock, self.db:
            inspection_id = int(self.database.setting("opcua_inspection_id", 0) or 0) + 1
            self.database.set_setting("opcua_inspection_id", inspection_id)
            self.database.event("VisionPlcCheck", {
                "inspection_id": inspection_id, "program": program, "seq": seq,
                "duration_ms": round((time.time_ns() - started) / 1e6, 1),
                **{key: value for key, value in values.items() if key != "result"},
            })
        self.opcua_runtime["checks"] = self.opcua_runtime.get("checks", 0) + 1
        if "error_code" in values:
            self.opcua_runtime["last_result"] = {"error_code": values["error_code"], "detail": values.get("detail"),
                                                 "inspection_id": inspection_id}
            self._opcua_send({"cmd": "error", "seq": seq, "error_code": values["error_code"]})
            return
        message = {key: values[key] for key in (
            "ok", "reason_code", "count", "model_id", "color_id", "code_text", "length_mm", "x_mm", "y_mm",
            "angle_deg")}
        # Vision 4 C: the same result into RPP_VIS_* on the controller.
        self._vision_robot_output(program, values["ok"], values["reason_code"], values["count"], values.get("robot"))
        self.opcua_runtime["last_result"] = {**message, "inspection_id": inspection_id,
                                             "process_id": values.get("process_id")}
        self._opcua_send({"cmd": "result", "seq": seq, "inspection_id": inspection_id, **message})

    def _vision_robot_output_save(self, p, actor):
        enabled = p.get("enabled")
        if type(enabled) is not bool:
            raise _rejected("INVALID_REQUEST", 422)
        self.database.set_setting("vision_robot_output", enabled)
        self.database.event("VisionRobotOutputChanged", {"enabled": enabled}, actor)
        return {"enabled": enabled}

    def _vision_robot_output(self, program, ok, reason, count, robot):
        """Send one vision result to the controller program (rev20 vision_result).

        Only when the setting ``vision_robot_output`` is on, the program offers
        ``vision_vars_v1`` and no physical run is active; otherwise the reason is
        recorded (``VisionRobotOutputSkipped``).  Never raises: the vision check
        itself has already succeeded.
        """
        with self.lock:
            enabled = bool(self.database.setting("vision_robot_output", False))
            if not enabled:
                return None
            reason_skip = None
            if "vision_vars_v1" not in self._link_features():
                reason_skip = "PROGRAM_WITHOUT_VISION_VARS"
            elif self.active or getattr(self, "physical_runner", None) is not None:
                reason_skip = "RUN_ACTIVE"
            if reason_skip:
                self.database.event("VisionRobotOutputSkipped", {"program": program, "reason": reason_skip})
                return None
            sequence = int(self.database.setting("vision_robot_seq", 0) or 0) % 2_147_483_647 + 1
            self.database.set_setting("vision_robot_seq", sequence)
        params = {
            "sequence": sequence, "program": int(program), "ok": 1 if ok else 0,
            "reason": int(reason), "count": min(int(count), 999),
            "x_mm": (robot or {}).get("x_mm", 0.0), "y_mm": (robot or {}).get("y_mm", 0.0),
            "angle_deg": (robot or {}).get("angle_deg", 0.0),
        }
        try:
            self.robot_link.dispatch("vision_result", params, timeout=5)
        except Exception as error:
            with self.lock, self.db:
                self.database.event("VisionRobotOutputSkipped", {
                    "program": program, "reason": getattr(error, "code", type(error).__name__)})
            return None
        with self.lock, self.db:
            self.database.event("VisionRobotOutputSent", params)
        return params

    def _opcua_run_check(self, program):
        with self.lock:
            processes = [p for p in self.database.profiles("vision_processes") if p.get("program_number") == program]
            if not processes:
                raise _CheckError(ERROR_PROGRAM_UNKNOWN, "PROGRAM_UNKNOWN")
            process = processes[0]
            if self.busy():
                raise _CheckError(ERROR_BUSY, "WORKSTATION_BUSY")
            cell = None
            if process.get("capture", "inspect_a") == "inspect_a":
                try:
                    cell = self._ai_at_inspect_a({"cell_profile_id": self.workstation().get("cell_profile_id")})
                except Exception as error:
                    raise _CheckError(ERROR_NOT_AT_INSPECT_A, getattr(error, "code", "INSPECT_A_REQUIRED")) from error
        try:
            asset = self._capture_physical("vision_plc")
        except Exception as error:
            raise _CheckError(ERROR_CAPTURE_FAILED, getattr(error, "code", "CAPTURE_FAILED")) from error
        plate_fit = None
        if cell is not None:
            try:
                with self.lock:
                    corrected = self._apply_plate_correction(
                        asset, cell["inspect_a"], {"candidates": []}, keep_fit=True
                    )
                plate_fit = corrected.get("plate_fit")
            except Exception:
                plate_fit = None
        image = self.asset_path(asset["asset_id"])
        try:
            result = self._vision_find(process, image)
        except Exception as error:
            raise _CheckError(ERROR_VISION_FAILED, getattr(error, "code", "VISION_FAILED")) from error
        parts = [part for part in result.get("parts") or [] if not part.get("invalidated")]
        first = parts[0] if parts else {}
        x_mm = y_mm = 0.0
        if cell is not None and first:
            bundle = image.with_suffix(".rgbd")
            try:
                point = point_from_pixel(bundle, {"camera_to_base": cell["inspect_a"]["camera_to_base"]},
                                         first["center_px"])
                position = list(point["position_base_m"])
                if plate_fit:
                    from .fiducials import apply_plate_correction

                    position = apply_plate_correction(position, plate_fit)
                x_mm, y_mm = float(position[0]) * 1000, float(position[1]) * 1000
            except (RgbdError, KeyError, TypeError, ValueError):
                pass
        judgment = dict(result.get("judgment") or {})
        judgment["part_reasons"] = [(part.get("judgment") or {}).get("reasons") or [] for part in parts]
        codes = [code.get("text") for code in (first.get("codes") or {}).values() if code.get("text")]
        lengths = [m.get("length_mm") for m in (first.get("measurements") or {}).values()
                   if m.get("length_mm") is not None]
        colors = [child.get("color_id") for child in first.get("children") or []
                  if child.get("type") == "color_sort" and child.get("color_id") is not None]
        angle = first.get("angle_rad") or 0.0
        robot = None
        if cell is not None and first and (x_mm or y_mm):
            robot = {"x_mm": round(y_mm, 2), "y_mm": round(-x_mm, 2),
                     "angle_deg": round(robot_angle_deg(float(angle), cell["inspect_a"]["camera_to_base"]), 2)}
        return {
            "robot": robot,
            "process_id": process["id"], "process_revision": process["revision"], "asset_id": asset["asset_id"],
            "ok": bool(judgment.get("ok")), "reason_code": reason_code(judgment),
            "reasons": judgment.get("reasons") or [],
            "count": int(judgment.get("count") or 0),
            "model_id": int(first.get("model_id") or 0),
            "color_id": int(colors[0]) if colors else 0,
            "code_text": codes[0] if codes else "",
            "length_mm": round(float(lengths[0]), 3) if lengths else 0.0,
            "x_mm": round(x_mm, 2), "y_mm": round(y_mm, 2),
            "angle_deg": round(float(angle) * 180.0 / 3.141592653589793, 2),
        }


class _CheckError(Exception):
    def __init__(self, code, detail):
        super().__init__(detail)
        self.code, self.detail = code, detail
