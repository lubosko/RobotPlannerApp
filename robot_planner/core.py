"""Single-owner application service, durable commands, and simulation supervisor."""

from dataclasses import asdict
import hashlib
import json
import math
import re
import os
from pathlib import Path
import secrets
import shutil
import subprocess
import threading
import time
from uuid import uuid4

from estun_platform.moveall import MoveAll, MoveAllStore
from estun_platform.simulation import SimulatedCell
from estun_platform.task_models import MoveAllRequest, PalletGrid, Part
from .storage import Database, password_hash
from .robot_models import RobotModelCatalog, RobotModelError
from .telemetry import TelemetrySupervisor
from .controller import ControllerMonitor
from .vision import compare, descriptor
from .robot_link import RobotLinkError, SKILLS, get_robot_link_registry, lower_pick_point, validate_skill_parameters
from .safety_area import (
    DEFAULT_SAFETY_AREA,
    SafetyAreaError,
    active_safety_area,
    area_to_dict,
    set_active_safety_area,
    validate_safety_area,
)
from .physical import PRODUCTION_POLL_LIMITS_S, PRODUCTION_POLL_S, PhysicalMoveAll, PhysicalRunError
from .part_limits import limit_measures, suggest_limits
from .rgbd import RgbdError, detect_parts, point_from_pixel, propose_obb_labels
from . import bin_picking
from .bin_picking import BinPickingError
from .touch_calibration import TouchCalibrationError, prepare as prepare_touches, solve as solve_touches
from .ai_vision import AiVisionError, DatasetStore, match_detections, read_progress, sha256_file
from . import lighting
from . import __version__
from .calibration import camera_to_base, solve_eye_in_hand, transform_from_pose
from .planner_assistant import PlannerAssistantMixin
from .path_service import PathCommandsMixin
from .vision_service import VisionCommandsMixin
from .laser_service import LaserCommandsMixin, validate_run_options
from .opcua_service import OpcuaCommandsMixin
from .commissioning import (
    CommissioningError,
    pose_observation,
    validate_estun_binding,
)


class Rejected(Exception):
    def __init__(self, code, status=409):
        super().__init__(code)
        self.code, self.status = code, status


def source_commit():
    """Short commit of the source tree the server runs from; None when installed."""
    try:
        git = Path(__file__).resolve().parent.parent / ".git"
        head = (git / "HEAD").read_text(encoding="utf-8").strip()
        if head.startswith("ref: "):
            head = (git / head[5:]).read_text(encoding="utf-8").strip()
        return head[:7] if len(head) >= 7 else None
    except OSError:
        return None


SOURCE_COMMIT = source_commit()


CAMERA_SETTING_KEYS = {
    "color": {"auto_exposure": bool, "exposure": int, "gain": int,
              "auto_white_balance": bool, "white_balance": int},
    "depth": {"auto_exposure": bool, "exposure": int, "gain": int, "laser": bool},
}


VENDOR_SETTING_KEY = re.compile(r"^[a-z][a-z0-9_]{0,39}$")


def camera_settings(value):
    """Validate the shape of camera settings; ranges are the device's to check.

    The common channels have fixed keys and types. The ``vendor`` channel
    (docs/CAMERA_CONTRACT.md, section 5.1) holds a driver's own settings: the
    server checks only that keys are plain names and values are scalars, and
    the driver refuses what its schema does not allow (SETTINGS_INVALID).
    """
    if value is None:
        return {}
    if not isinstance(value, dict) or any(
        key not in CAMERA_SETTING_KEYS and key != "vendor" for key in value
    ):
        raise Rejected("CAMERA_SETTINGS_INVALID", 422)
    result = {}
    for channel, entries in value.items():
        if not isinstance(entries, dict):
            raise Rejected("CAMERA_SETTINGS_INVALID", 422)
        if channel == "vendor":
            for key, entry in entries.items():
                if (
                    not isinstance(key, str) or not VENDOR_SETTING_KEY.match(key)
                    or type(entry) not in (bool, int, float, str)
                    or (type(entry) is float and not math.isfinite(entry))
                    or (type(entry) is str and len(entry) > 200)
                ):
                    raise Rejected("CAMERA_SETTINGS_INVALID", 422)
                result.setdefault("vendor", {})[key] = entry
            continue
        for key, entry in entries.items():
            kind = CAMERA_SETTING_KEYS[channel].get(key)
            if kind is None or type(entry) is not kind:
                raise Rejected("CAMERA_SETTINGS_INVALID", 422)
            result.setdefault(channel, {})[key] = entry
    return result


def number(value, low, high):
    if (
        type(value) not in (int, float)
        or not math.isfinite(value)
        or not low <= value <= high
    ):
        raise Rejected("INVALID_NUMBER", 422)
    return float(value)


def vector(value, length, low=-10.0, high=10.0):
    if not isinstance(value, list) or len(value) != length:
        raise Rejected("INVALID_VECTOR", 422)
    return [number(v, low, high) for v in value]


class Planner(PlannerAssistantMixin, PathCommandsMixin, VisionCommandsMixin, LaserCommandsMixin, OpcuaCommandsMixin):
    LEASE_SECONDS = 10.0
    JOG_SECONDS = 0.65

    def __init__(self, data: Path, interval=0.35, dora=False, telemetry=False):
        # Import lazily because camera errors use the public Rejected exception.
        from .camera import Camera

        self.data = data
        self.database = Database(data)
        self.camera = Camera(data)
        # AI vision (2026-10-15): datasets and models live in the data folder;
        # one training process at a time.
        self.ai_store = DatasetStore(data / "ai_vision")
        self.ai_training = None
        self.db = self.database.db
        self.robot_models = RobotModelCatalog(self.database, data)
        self._install_builtin_models()
        self.lock = self.database.lock
        self.interval = interval
        self.dora = dora
        self.lease = None
        self.jog = None
        self.joints = [0.0] * 6
        self.joint_sequence = 0
        self.joint_received_time_ns = time.time_ns()
        self.controller_joint_state = None
        self.simulation_playback = None
        self.tcp = [0.3, 0.0, 0.2]
        self.active = None
        self.review_worlds = {}
        self.closing = threading.Event()
        self.job_thread = None
        self.revision = self.database.setting("revision", 0)
        # Proposals of the MCP assistant live in memory only (2026-10-30).
        self._init_assistant()
        with self.db:
            if not self.database.profiles("workstations"):
                self.database.save_profile(
                    "workstations",
                    dict(
                        id="simulation",
                        revision=1,
                        name="Simulation cell",
                        adapter="simulation",
                        model="Robot Planner Synthetic six-axis arm",
                        robot_model_id="robot-planner.synthetic-arm",
                        robot_model_version="1.0.0",
                        controller_binding="simulation",
                        calibration="synthetic-calibration-v1",
                        tool="synthetic-gripper",
                        status="draft",
                        physical_verified=False,
                    ),
                )
                self.database.set_setting("active_workstation", "simulation")
                self.database.set_setting("pallet", asdict(PalletGrid()))
            else:
                try:
                    simulation_station = self.database.profile("workstations", "simulation")
                except ValueError:
                    simulation_station = None
                if simulation_station and not simulation_station.get("robot_model_id"):
                    upgraded_station = dict(
                        simulation_station,
                        revision=simulation_station["revision"] + 1,
                        status="draft",
                        physical_verified=False,
                        model="Robot Planner Synthetic six-axis arm",
                        robot_model_id="robot-planner.synthetic-arm",
                        robot_model_version="1.0.0",
                        controller_binding="simulation",
                    )
                    self.database.save_profile("workstations", upgraded_station)
                    self.database.event(
                        "WorkstationRobotModelUpgraded",
                        {
                            "workstation_id": "simulation",
                            "robot_model_id": "robot-planner.synthetic-arm",
                            "robot_model_version": "1.0.0",
                        },
                    )
            self.database.event(
                "ServiceStarted",
                {"physical_motion_enabled": False, "simulation_available": True},
            )
            self._ensure_tool_two_profile()
        self._synchronize_joint_vector()
        # Foxglove is an optional diagnostic (decided by the user on
        # 2026-10-28): the service can run it, but the Dora graph starts only
        # after a technician switches it on, and the choice is remembered.
        self.telemetry_available = bool(telemetry)
        self.telemetry = None
        if self.telemetry_available and self.database.setting("foxglove_enabled", False):
            self._start_telemetry()
        self.controller = ControllerMonitor(self.workstation())

        def load_link_sequence():
            with self.database.lock:
                return self.database.setting("estun_link_v2_sequence", 0)

        def save_link_sequence(value):
            with self.database.lock, self.db:
                self.database.set_setting("estun_link_v2_sequence", value)

        self.robot_link = get_robot_link_registry()["estun_socket"](
            self._controller_telemetry,
            self._controller_event,
            motion_authorizer=self._motion_authorized,
            commissioning_authorizer=self._commissioning_skill_authorized,
            sequence_store=(load_link_sequence, save_link_sequence),
        )
        try:
            self._configure_estun()
        except RobotLinkError:
            pass
        self.physical_runner = None
        # The safety area (controller World mm) every limit check reads; the
        # box last confirmed by the controller, forgotten on every reconnect.
        self.safety_area_sent = None
        self._load_safety_area()
        # The taught pose the robot arrived at last, until another motion starts.
        self.last_taught_pose = None
        self.watchdog = threading.Thread(target=self._watchdog, daemon=True)
        self.watchdog.start()
        # Vision stage 4B: the OPC UA server runs when enabled.
        self._opcua_sync_later()

    def _install_builtin_models(self):
        directory = Path(__file__).resolve().parent / "builtin_models"
        for package in sorted(directory.glob("*.rpprobot")):
            from .robot_models import inspect_package

            inspection = inspect_package(package)
            try:
                self.robot_models.get(
                    inspection.manifest["model_id"], inspection.manifest["version"]
                )
            except RobotModelError as error:
                if error.code != "ROBOT_MODEL_NOT_FOUND":
                    raise
                self.robot_models.import_package(package)

    def close(self):
        self.closing.set()
        self._opcua_stop()
        with self.lock:
            self.jog = None
            if self.active:
                self.active["shutdown"] = True
            if self.physical_runner:
                self.physical_runner.stop()
        if self.job_thread:
            self.job_thread.join(timeout=15)
            if self.job_thread.is_alive():
                raise RuntimeError("EXECUTOR_DID_NOT_STOP")
        self.watchdog.join(timeout=2)
        if self.telemetry:
            self.telemetry.close()
        self.robot_link.close()
        self.controller.close()
        for world in self.review_worlds.values():
            if hasattr(world, "close"):
                world.close()
        self.database.close()

    def workstation(self):
        return self.database.profile(
            "workstations", self.database.setting("active_workstation")
        )

    def _ensure_tool_two_profile(self):
        try:
            self.database.profile("tools", "estun-tool-2")
        except ValueError:
            self.database.save_profile(
                "tools",
                {
                    "id": "estun-tool-2",
                    "name": "ESTUN Tool 2",
                    "revision": 1,
                    "status": "draft",
                    "physical_verified": False,
                    "controller_tool_id": 2,
                    "tcp_frame": "flange",
                    "tcp_mm_deg": [
                        5.924235,
                        -45.478601,
                        162.041318,
                        0.0,
                        0.0,
                        0.0,
                    ],
                    "open_output": None,
                    "close_output": None,
                    "gripper_control_mode": "single_output",
                    "vacuum_cup_diameter_mm": 30.0,
                    "control_output": 10,
                    "open_level": 0,
                    "closed_level": 1,
                    "open_input": None,
                    "closed_input": None,
                    "settle_s": 0.3,
                    "timeout_s": 3.0,
                    "controller_readback": None,
                },
            )

    def _active_tool_profile(self, station=None, verified=False):
        station = station or self.workstation()
        try:
            return self._profile_reference(
                "tools",
                "tool_profile_id",
                "tool_profile_revision",
                station,
                verified=verified,
            )
        except (Rejected, ValueError):
            return None

    def _configure_estun(self):
        station = self.workstation()
        configured = dict(station)
        controller = dict(station.get("controller") or {})
        default_enabled = bool(controller.get("listen_enabled", False))
        controller["listen_enabled"] = bool(
            self.database.setting("controller_communication_enabled", default_enabled)
        )
        configured["controller"] = controller
        configured["joint_binding"] = None
        configured["pick_model_frame"] = {
            "model_id": station.get("robot_model_id"),
            "version": station.get("robot_model_version"),
        }
        if station.get("robot_model_id") and station.get("robot_model_version"):
            binding_path = (
                self.robot_models.root / station["robot_model_id"]
                / station["robot_model_version"] / "bindings"
                / f"{station.get('controller_binding') or station.get('adapter')}.json"
            )
            try:
                configured["joint_binding"] = json.loads(binding_path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                pass
        self.robot_link.configure(configured)

    def _synchronize_joint_vector(self, station=None):
        station = station or self.workstation()
        joint_count = 6
        model_id = station.get("robot_model_id")
        model_version = station.get("robot_model_version")
        if model_id and model_version:
            try:
                joint_count = len(
                    self.robot_models.get(model_id, model_version)["manifest"]["joints"]
                )
            except RobotModelError:
                pass
        if len(self.joints) != joint_count:
            self.joints = [0.0] * joint_count

    def busy(self):
        return (
            self.active is not None
            or self.db.execute("SELECT 1 FROM jobs WHERE state='review'").fetchone()
            is not None
        )

    def _bump(self, kind, payload, actor="system"):
        self.revision += 1
        self.database.set_setting("revision", self.revision)
        self.database.event(kind, payload, actor)

    def _watchdog(self):
        previous = time.monotonic()
        while not self.closing.wait(0.05):
            now = time.monotonic()
            with self.lock, self.db:
                if self.lease and self.lease["expires"] < now:
                    # How long the client had been silent tells a browser that
                    # stopped sending (background tab) from a busy server.
                    last = self.lease.get("heartbeat_at")
                    detail = {
                        "username": self.lease.get("username"),
                        "seconds_since_heartbeat": round(now - last, 1) if last else None,
                        "heartbeats": self.lease.get("heartbeats", 0),
                    }
                    self.lease = None
                    self.jog = None
                    self._bump("ControlExpired", detail)
                self._assistant_expire()
                if self.jog:
                    if self.jog["expires"] < now or not self.lease:
                        self.jog = None
                        self.database.event("JogStopped", {"reason": "WATCHDOG"})
                    else:
                        self._jog_delta(
                            self.jog["axis"],
                            self.jog["direction"]
                            * self.jog["speed"]
                            * min(now - previous, 0.1),
                        )
                if self.simulation_playback:
                    playback = self.simulation_playback
                    if now >= playback["next_frame"]:
                        frames = playback["trajectory"]["frames"]
                        index = playback["frame_index"]
                        self.joints = list(frames[index])
                        playback["frame_index"] += 1
                        playback["next_frame"] = now + 0.08
                        if playback["frame_index"] >= len(frames):
                            playback["state"] = "completed"
                            playback["completed_ns"] = time.time_ns()
                            self.database.event(
                                "SimulationPlaybackCompleted",
                                {"simulation_id": playback["simulation_id"]},
                            )
                            self.simulation_playback = None
                # The in-process simulator is an active source even while its pose is stationary.
                self.joint_sequence += 1
                self.joint_received_time_ns = time.time_ns()
                if self.telemetry:
                    self.telemetry.publish(self._published_joint_state())
                previous = now

    def _controller_event(self, kind, payload):
        with self.lock, self.db:
            if self.active and self.active.get("mode") == "physical":
                payload = dict(payload, run_id=self.active["id"])
            self.database.event(kind, payload)
            if kind in ("EstunSocketConnected", "EstunSocketDisconnected"):
                # A restarted program keeps the values it saved, but only a
                # completed set_limits on this connection says which they are.
                self.safety_area_sent = None
        if kind == "EstunSocketConnected" and "safety_area_v1" in (payload.get("features") or []):
            threading.Thread(target=self._send_limits_after_connect, daemon=True).start()
        if kind == "EstunSocketConnected" and "tool_select_v1" in (payload.get("features") or []):
            # The program starts with no tool after every RPP_MAIN start and
            # STATUS then reports 0; select the tool right away instead of only
            # before the next motion (2026-10-27).
            threading.Thread(target=self._select_tool_after_connect, daemon=True).start()

    def _select_tool_after_connect(self):
        time.sleep(0.5)
        try:
            with self.lock:
                if self.active:
                    return
                number = self._tool_number()
            if number is None:
                return
            self.robot_link.dispatch("set_tool", {"number": number}, timeout=10)
            outcome = {"tool_number": number, "selected": True}
        except (Rejected, RobotLinkError) as error:
            outcome = {"selected": False, "code": getattr(error, "code", type(error).__name__)}
        with self.lock, self.db:
            self.database.event("ControllerToolSelectedOnConnect", outcome)

    def _send_limits_after_connect(self):
        time.sleep(0.5)
        try:
            with self.lock:
                if self.active:
                    return
            sent = self._send_limits()
            outcome = {"sent": sent is not None, "safety_area": sent}
        except (Rejected, RobotLinkError) as error:
            outcome = {"sent": False, "code": getattr(error, "code", type(error).__name__)}
        with self.lock, self.db:
            self.database.event("ControllerSafetyAreaSentOnConnect", outcome)

    def _controller_telemetry(self, value):
        with self.lock, self.db:
            station = self.workstation()
            names = self._joint_state_value()["names"]
            if value.get("names") != names or len(value.get("positions", [])) != len(names):
                self.database.event(
                    "ControllerTelemetryRejected",
                    {"code": "JOINT_STATE_MODEL_MISMATCH"},
                )
                return
            positions = value["positions"]
            if any(type(item) not in (int, float) or not math.isfinite(item) for item in positions):
                self.database.event(
                    "ControllerTelemetryRejected",
                    {"code": "JOINT_STATE_VALUE_INVALID"},
                )
                return
            model_id = station.get("robot_model_id")
            model_version = station.get("robot_model_version")
            if model_id and model_version:
                try:
                    joints = self.robot_models.get(model_id, model_version)["manifest"]["joints"]
                    outside = [
                        joints[index]["name"]
                        for index, position in enumerate(positions)
                        if position < float(joints[index]["lower"])
                        or position > float(joints[index]["upper"])
                    ]
                except (RobotModelError, KeyError, TypeError, ValueError, IndexError):
                    outside = ["model"]
                if outside:
                    self.database.event(
                        "ControllerTelemetryRejected",
                        {"code": "JOINT_LIMIT_EXCEEDED", "joints": outside},
                    )
                    return
            tcp = value.get("tcp")
            raw_pose = value.get("controller_pose_raw")
            if not tcp and isinstance(raw_pose, dict):
                xyz = raw_pose.get("xyz_mm")
                abc = raw_pose.get("abc_deg")
                if (
                    isinstance(xyz, list)
                    and len(xyz) == 3
                    and isinstance(abc, list)
                    and len(abc) == 3
                    and all(type(item) in (int, float) and math.isfinite(item) for item in [*xyz, *abc])
                ):
                    a, b, c = (math.radians(float(item)) for item in abc)
                    cy, sy = math.cos(a / 2), math.sin(a / 2)
                    cp, sp = math.cos(b / 2), math.sin(b / 2)
                    cr, sr = math.cos(c / 2), math.sin(c / 2)
                    tcp = {
                        "position_m": [float(item) / 1000.0 for item in xyz],
                        "orientation_xyzw": [
                            cy * cp * sr - sy * sp * cr,
                            cy * sp * cr + sy * cp * sr,
                            sy * cp * cr - cy * sp * sr,
                            cy * cp * cr + sy * sp * sr,
                        ],
                        "controller_pose_raw": raw_pose,
                    }
            self.controller_joint_state = {
                "schema": "JointState.v1",
                "schema_version": 1,
                "model_id": station.get("robot_model_id"),
                "model_version": station.get("robot_model_version"),
                "source": "controller",
                "sequence": int(value.get("sequence", 0)),
                "source_time_ns": value.get("source_time_ns"),
                "received_time_ns": time.time_ns(),
                "stale": False,
                "names": names,
                "positions": [float(item) for item in positions],
                "velocities": value.get("velocities"),
                "tcp": tcp,
                "mode": value.get("mode"),
                "program": value.get("program"),
                "controller_state": value.get("controller_state"),
                "alarms": value.get("alarms", []),
                "io": value.get("io", {}),
                "controller_positions_deg": value.get("controller_positions_deg"),
                "controller_pose_raw": raw_pose,
                "active_tool_id": value.get("active_tool_id"),
                "controller_tool_tcp_mm_deg": value.get(
                    "controller_tool_tcp_mm_deg"
                ),
            }
            if self.active and self.active.get("mode") == "physical":
                self.database.event(
                    "PhysicalJointState",
                    {"run_id": self.active["id"], "joint_state": self.controller_joint_state},
                )

    def _published_joint_state(self):
        if self.simulation_playback:
            return self._joint_state_value()
        if self.controller_joint_state:
            value = dict(self.controller_joint_state)
            value["stale"] = time.time_ns() - value["received_time_ns"] > 3_000_000_000
            return value
        return self._joint_state_value()

    def _controller_status(self):
        inbound = self.robot_link.status()
        telemetry = self.controller_joint_state
        fresh = bool(
            telemetry
            and time.time_ns() - telemetry["received_time_ns"] <= 3_000_000_000
        )
        configured = inbound["enabled"]
        if not configured:
            error_code = "CONTROLLER_CONFIGURATION_REQUIRED"
        elif inbound["error_code"]:
            error_code = inbound["error_code"]
        elif not inbound["ready"] or not fresh:
            error_code = "CONTROLLER_WAITING_FOR_INBOUND_CONNECTION"
        else:
            error_code = None
        return {
            "configured": configured,
            "connected": inbound["ready"],
            "telemetry_available": fresh,
            "host": (self.workstation().get("controller") or {}).get("host"),
            "socket_peer_ip": inbound.get("expected_robot_ip"),
            "command_port": inbound["command_port"],
            "telemetry_port": inbound["telemetry_port"],
            "protocol": inbound["protocol"],
            "last_probe_ns": time.time_ns(),
            "latency_ms": None,
            "error_code": error_code,
            "channels": inbound["channels"],
            "listener_state": "running" if inbound["enabled"] else "stopped",
            "last_sequence": telemetry.get("sequence") if telemetry else None,
            "telemetry_age_ms": (
                round((time.time_ns() - telemetry["received_time_ns"]) / 1_000_000, 1)
                if telemetry
                else None
            ),
            "controller_mode": telemetry.get("mode") if telemetry else None,
            "controller_state": telemetry.get("controller_state") if telemetry else None,
            "capabilities": {
                "joint_state": fresh,
                "tcp": fresh and bool((telemetry or {}).get("tcp")),
                "alarms": fresh,
                "io_readback": fresh,
                "hold": inbound["channels"]["command"]["connected"],
                "stop": inbound["channels"]["command"]["connected"],
                "reset": False,
                "program_select": False,
                "program_stop": inbound["channels"]["command"]["connected"],
                "physical_motion": self._commissioning() is not None,
            },
        }

    def _commissioning(self):
        station = self.workstation()
        records = self.database.profiles("commissionings")
        matches = [
            value
            for value in records
            if value.get("status") == "verified"
            and value.get("workstation_id") == station["id"]
            and value.get("workstation_revision") == station["revision"]
        ]
        return matches[-1] if matches else None

    def physical_ready(self):
        status = self.robot_link.status()
        telemetry = self.controller_joint_state
        return bool(
            self._commissioning()
            and status["ready"]
            and telemetry
            and time.time_ns() - telemetry["received_time_ns"] <= 3_000_000_000
            and not telemetry.get("alarms")
            and telemetry.get("controller_state") == "ready"
            and telemetry.get("mode") == "automatic"
            and self._tool_matches_controller()
        )

    def _start_telemetry(self):
        self.telemetry = TelemetrySupervisor(
            self.data,
            self.robot_models.root,
            self.workstation(),
            self._active_tool_profile(),
        )

    def _tool_matches_controller(self, tool=None, telemetry=None):
        tool = tool or self._active_tool_profile(verified=True)
        telemetry = telemetry or self.controller_joint_state or {}
        if not tool or telemetry.get("active_tool_id") != tool.get("controller_tool_id"):
            return False
        readback = telemetry.get("controller_tool_tcp_mm_deg")
        expected = tool.get("tcp_mm_deg")
        return bool(
            isinstance(readback, list)
            and isinstance(expected, list)
            and len(readback) == len(expected) == 6
            and all(abs(float(actual) - float(target)) <= 0.01 for actual, target in zip(readback, expected))
        )

    def _commissioning_prerequisite_blockers(self):
        station = self.workstation()
        status = self._controller_status()
        telemetry = self.controller_joint_state or {}
        blockers = []
        try:
            model = self.robot_models.get(
                station.get("robot_model_id"), station.get("robot_model_version")
            )
            if model.get("status") != "validated":
                blockers.append("ROBOT_MODEL_NOT_VALIDATED")
        except (RobotModelError, TypeError):
            blockers.append("ROBOT_MODEL_NOT_VALIDATED")
        binding = self.database.setting("commissioning_binding_validation") or {}
        if (
            binding.get("status") != "validated"
            or binding.get("model_id") != station.get("robot_model_id")
            or binding.get("model_version") != station.get("robot_model_version")
        ):
            blockers.append("ESTUN_BINDING_VALIDATION_REQUIRED")
        if not status.get("channels", {}).get("command", {}).get("connected"):
            blockers.append("ESTUN_COMMAND_CHANNEL_UNAVAILABLE")
        if not status.get("telemetry_available"):
            blockers.append("CONTROLLER_TELEMETRY_REQUIRED")
        if telemetry.get("controller_state") != "ready":
            blockers.append("CONTROLLER_NOT_READY")
        if telemetry.get("mode") != "automatic":
            blockers.append("CONTROLLER_AUTOMATIC_MODE_REQUIRED")
        if telemetry.get("alarms"):
            blockers.append("CONTROLLER_ALARM_ACTIVE")
        if station.get("adapter") == "estun_socket" and not self._tool_matches_controller():
            blockers.append("CONTROLLER_TOOL_MISMATCH")
        for kind, id_key, revision_key in (
            ("tools", "tool_profile_id", "tool_profile_revision"),
            ("calibrations", "calibration_profile_id", "calibration_profile_revision"),
            ("cells", "cell_profile_id", "cell_profile_revision"),
        ):
            try:
                self._profile_reference(kind, id_key, revision_key, station)
            except (Rejected, ValueError):
                blockers.append("COMMISSIONING_PROFILE_REQUIRED")
                break
        simulation = self.database.setting("last_simulation") or {}
        simulation_station = simulation.get("workstation") or {}
        if (
            not simulation.get("passed")
            or (simulation_station.get("id"), simulation_station.get("revision"))
            != (station.get("id"), station.get("revision"))
        ):
            blockers.append("SIMULATION_VALIDATION_REQUIRED")
        return list(dict.fromkeys(blockers))

    def _commissioning_skill_authorized(self, skill, params):
        if skill not in SKILLS or skill in ("hold", "stop"):
            return False
        taught = {"safe_home", "inspect_a", "inspect_b", "move_above_b"}
        picking = {"approach_pick", "pick", "retreat", "drop"}
        if skill == "jog_step":
            # One bounded step confirmed by the operator for this request, like
            # a single taught pose: a fresh channel whose program offers it.
            channel = self.robot_link.status().get("channels", {}).get("command", {})
            return bool(
                self.workstation().get("adapter") == "estun_socket"
                and channel.get("connected")
                and "jog_step_v1" in channel.get("features", [])
                and channel.get("age_ms") is not None
                and channel["age_ms"] <= 3000
                and not self.database.setting("maintenance", False)
            )
        if skill in taught | picking:
            status = self.robot_link.status()
            channel = status.get("channels", {}).get("command", {})
            return bool(
                self.workstation().get("adapter") == "estun_socket"
                and channel.get("connected")
                and ("taught_poses_v1" if skill in taught else "inband_params_v1")
                in channel.get("features", [])
                and channel.get("age_ms") is not None
                and channel["age_ms"] <= 3000
                and (
                    skill == "approach_pick"
                    or not params
                    or (skill == "drop" and "drop_point_v1" in channel.get("features", []))
                )
                and not self.database.setting("maintenance", False)
            )
        return not self._commissioning_prerequisite_blockers()

    # AI vision -------------------------------------------------------------

    AI_MODELS = ("yolo26n-obb", "yolo26s-obb")

    def _camera_mount(self):
        return self.workstation().get("camera_mount") or "eye_in_hand"

    def _active_ai_model(self, object_id):
        """The model chosen for this part, or None for the classic method."""
        chosen = (self.database.setting("ai_part_models", {}) or {}).get(object_id)
        if not chosen:
            return None
        try:
            return self.database.profile("ai_models", chosen)
        except ValueError:
            return None

    RECOGNITION_METHODS = ("part", "classic", "ai_vision", "vision_process", "bin_picking")

    def _recognition_method(self, p, obj):
        """The method a run or preview uses: the part's own, or the operator's choice.

        ``part`` (the default) is the part's setting: AI vision when a model is
        active for it, the classic method otherwise (app_improvement_v0.1,
        point 4).  ``ai_vision`` needs an active model.
        """

        method = p.get("method") or "part"
        if method not in self.RECOGNITION_METHODS:
            raise Rejected("RECOGNITION_METHOD_INVALID", 422)
        if method == "ai_vision" and self._active_ai_model(obj["id"]) is None:
            raise Rejected("AI_MODEL_REQUIRED", 409)
        if method == "vision_process":
            # Vision tools (docs/VISION_TOOLS.md): the process must exist and be trained.
            self._vision_choice(p)
        return method

    def part_methods(self):
        """For each part: the method it uses by default and its active model."""

        chosen = self.database.setting("ai_part_models", {}) or {}
        methods = {}
        for obj in self.database.profiles("objects"):
            model = self._active_ai_model(obj["id"]) if chosen.get(obj["id"]) else None
            methods[obj["id"]] = {
                "method": "ai_vision" if model else "classic",
                "model_id": model["id"] if model else None,
                "model_name": model.get("name") if model else None,
                "model_revision": model.get("revision") if model else None,
            }
        return methods

    def _classify_for_part(self, cell, method="part", vision=None):
        """The classification the run asks for, with the classic one's arguments."""

        if method == "bin_picking":
            return self._classify_bin
        if method == "vision_process":
            def classify_vision(source_asset, candidates, object_profile):
                if not vision:
                    raise PhysicalRunError("VISION_PROCESS_REQUIRED")
                return self._classify_vision(source_asset, candidates, object_profile, vision, cell)

            return classify_vision

        def classify(source_asset, candidates, object_profile):
            model = None
            if method != "classic":
                with self.lock:
                    model = self._active_ai_model(object_profile["id"])
            if model is None:
                if method == "ai_vision":
                    raise PhysicalRunError("AI_MODEL_REQUIRED")
                return PhysicalMoveAll._classify_candidates(source_asset, candidates, object_profile)
            return self._classify_ai(source_asset, candidates, object_profile, model, cell)

        return classify

    # Bin picking (T-112/T-114, 2026-12-01): parts in a pile in a box. The
    # method has its own detector (bin_picking.py) and its own classification;
    # the four methods above go through exactly the code they used before.

    # The user's bellows cup on the cell is 30 mm wide and 25 mm high and has
    # picked these parts (2026-12-01).  The tool profile keeps 0: a cup diameter
    # there would switch on the footprint check of the other methods, which
    # refuses a 29.5 mm button under a 30 mm cup.
    BIN_DEFAULT_CUP_MM = 30.0

    def _bin_choice(self, p, tool):
        """The cup-model parameters and cup of a bin-picking run, checked up front."""

        try:
            params = bin_picking.validate_params(p.get("bin_params"))
        except BinPickingError as error:
            raise Rejected(error.code, 422) from error
        from_tool = float((tool or {}).get("vacuum_cup_diameter_mm") or 0)
        return {
            "params": params,
            "cup_diameter_mm": from_tool if from_tool > 0 else self.BIN_DEFAULT_CUP_MM,
            "cup_source": "tool_profile" if from_tool > 0 else "bin_default",
        }

    def _detect_bin(self, asset, inspect, choice):
        """Grip spots of one capture, corrected with the plate markers like any candidate."""

        try:
            result = bin_picking.detect_bin_parts(
                Path(asset["bundle"]),
                {"camera_to_base": inspect["camera_to_base"]},
                inspect.get("detection_region"),
                choice["cup_diameter_mm"],
                choice["params"],
            )
        except (BinPickingError, RgbdError) as error:
            raise Rejected(error.code, 409) from error
        # Why spots were refused, for every capture of a preview or a run.
        self._physical_event("BinPickingDetected", {
            "asset_id": asset.get("asset_id"),
            "candidate_count": len(result["candidates"]),
            "empty_confirmed": result["empty_confirmed"],
            "rejected": result.get("rejected"),
            "parameters": result.get("parameters"),
            "cup_source": choice.get("cup_source"),
            "timing_ms": result.get("timing_ms"),
        })
        return self._apply_plate_correction(asset, inspect, result)

    def _detector_for(self, method, choice=None):
        """The scene detection of a method: the bin detector or the classic one."""

        if method == "bin_picking":
            return lambda asset, inspect: self._detect_bin(asset, inspect, choice)
        return self._detect_physical

    @staticmethod
    def _classify_bin(source_asset, candidates, object_profile):
        """Every grip spot the cup model accepted is a match, best first.

        Passing the cup model is the acceptance; the detector's confidence (lip
        RMS and tilt) only ranks the spots, so it goes to ``seal_confidence``
        and ``match_score``.  ``confidence`` is 1.0, because the part profile's
        ``confidence_min`` belongs to the classic comparison (BinBox1 has 0.85,
        real spots score 0.44-0.63 and would all be refused).
        """

        matches, records = [], []
        for candidate in candidates:
            seal = float(candidate.get("confidence") or 0.0)
            matches.append({**candidate, "seal_confidence": seal, "match_score": seal, "confidence": 1.0})
            records.append({
                "candidate_id": candidate.get("candidate_id"),
                "position_base_m": candidate.get("position_base_m"),
                "verdict": "match",
                "seal_confidence": seal,
                **{key: candidate.get(key) for key in (
                    "tilt_deg", "lip_rms_mm", "lip_coverage", "inner_rise_mm", "outer_rise_mm"
                )},
            })
        return {
            "matches": matches,
            "uncertain_count": 0,
            "unmatched_count": 0,
            "clipped_count": 0,
            "method": "bin_picking",
            "candidates": records,
        }

    def _classify_ai(self, source_asset, candidates, object_profile, model, cell):
        inspect = cell["inspect_a"]
        region = inspect.get("detection_region") or [0.05, 0.05, 0.9, 0.9]
        bundle = Path(source_asset["bundle"])
        result = self.camera.run_ai_model(
            self.data / "ai_vision" / "models" / f"{model['id']}.onnx",
            bundle / "color.png",
            region,
            model["image_size"],
            len(model["classes"]),
            model.get("score_min", 0.5),
            model.get("crop_margin_mm", 0.0),
        )
        try:
            classification = match_detections(
                bundle,
                region,
                result.get("detections") or [],
                [c if isinstance(c, dict) else c.value() for c in candidates],
                inspect["camera_to_base"],
                float(object_profile["dimensions_mm"][2]) / 1000.0,
                model.get("score_min", 0.5),
            )
        except AiVisionError as error:
            raise Rejected(error.code, 409) from error
        classification["model_id"] = model["id"]
        classification["model_revision"] = model["revision"]
        classification["inference_ms"] = result.get("inference_ms")
        return classification

    def _ai_part(self, p):
        try:
            obj = self.database.profile("objects", p.get("object_id"))
        except ValueError as error:
            raise Rejected("PROFILE_NOT_FOUND", 404) from error
        if obj.get("status") != "verified":
            raise Rejected("PROFILE_NOT_VERIFIED", 409)
        return obj

    def _ai_command(self, action, p, actor):
        try:
            if action == "ai.dataset.capture":
                return self._ai_capture(p, actor)
            if action == "ai.dataset.confirm":
                obj = self._ai_part(p)
                item = self.ai_store.confirm(
                    obj["id"], obj["name"], self._camera_mount(), p.get("item_id"), p.get("boxes")
                )
                self.database.event(
                    "AiDatasetItemConfirmed",
                    {"object_id": obj["id"], "item_id": item["id"], "boxes": len(item["boxes"])},
                    actor,
                )
                return item
            if action == "ai.dataset.remove":
                obj = self._ai_part(p)
                self.ai_store.remove(obj["id"], obj["name"], self._camera_mount(), p.get("item_id"))
                return {}
            if action == "ai.train.start":
                return self._ai_train_start(p, actor)
            if action == "ai.train.cancel":
                return self._ai_train_cancel(actor)
            if action == "ai.model.activate":
                return self._ai_activate(p, actor)
            if action == "ai.test":
                return self._ai_test(p)
        except AiVisionError as error:
            raise Rejected(error.code, 422) from error
        raise Rejected("UNKNOWN_ACTION", 422)

    def _ai_at_inspect_a(self, p):
        """The robot stands at inspect_a of the chosen cell with fresh axes."""
        telemetry = self.controller_joint_state or {}
        received_ns = telemetry.get("received_time_ns")
        if type(received_ns) is not int or time.time_ns() - received_ns > 3_000_000_000:
            raise Rejected("CONTROLLER_TELEMETRY_REQUIRED", 409)
        try:
            cell = self.database.profile("cells", p.get("cell_profile_id"))
        except ValueError as error:
            raise Rejected("PROFILE_NOT_FOUND", 404) from error
        if cell.get("status") != "verified":
            raise Rejected("PROFILE_NOT_VERIFIED", 409)
        actual = telemetry.get("positions") or []
        target = cell["inspect_a"]["joint_positions"]
        if len(actual) != len(target) or any(
            abs(a - b) > math.radians(1) for a, b in zip(actual, target)
        ):
            raise Rejected("INSPECT_A_POSE_REQUIRED", 409)
        return cell

    def _ai_capture(self, p, actor):
        self._idle()
        obj = self._ai_part(p)
        cell = self._ai_at_inspect_a(p)
        region = cell["inspect_a"].get("detection_region") or [0.05, 0.05, 0.9, 0.9]
        asset = self._capture_physical("ai_dataset")
        note = None
        try:
            proposals = propose_obb_labels(asset["bundle"], region)
        except RgbdError as error:
            proposals, note = [], error.code
        item = self.ai_store.add_capture(
            obj["id"],
            obj["name"],
            self._camera_mount(),
            asset["bundle"] / "color.png",
            region,
            proposals,
            {
                "asset_id": asset["asset_id"],
                "cell_profile_id": cell["id"],
                "cell_profile_revision": cell["revision"],
            },
        )
        self.database.event(
            "AiDatasetCaptured",
            {"object_id": obj["id"], "item_id": item["id"], "proposals": len(proposals), "note": note},
            actor,
        )
        return {**item, "proposal_note": note}

    def _ai_training_python(self):
        configured = os.environ.get("ROBOT_PLANNER_AI_PYTHON")
        root = Path(__file__).resolve().parent.parent
        python = Path(configured) if configured else root / ".venv-yolo" / "Scripts" / "python.exe"
        script = root / "vision_lab" / "train_obb.py"
        if not python.is_file() or not script.is_file():
            raise Rejected("AI_TRAINING_RUNTIME_MISSING", 503)
        return python, script

    def _ai_train_start(self, p, actor):
        self._idle()
        if self.ai_training and self.ai_training["process"].poll() is None:
            raise Rejected("AI_TRAINING_RUNNING", 409)
        obj = self._ai_part(p)
        model = p.get("model", "yolo26n-obb")
        epochs = p.get("epochs", 100)
        if model not in self.AI_MODELS or type(epochs) is not int or not 5 <= epochs <= 300:
            raise Rejected("INVALID_REQUEST", 422)
        python, script = self._ai_training_python()
        run_id = uuid4().hex
        folder = self.data / "ai_vision" / "runs" / run_id
        count = self.ai_store.export(obj["id"], obj["name"], self._camera_mount(), folder / "dataset")
        log = open(folder / "training.log", "w", encoding="utf-8")
        environment = dict(os.environ)
        environment["YOLO_CONFIG_DIR"] = str(script.parent / "runs" / "config")
        process = subprocess.Popen(
            [
                str(python), str(script),
                "--dataset", str(folder / "dataset"),
                "--output", str(folder / "output"),
                "--model", model,
                "--epochs", str(epochs),
                "--imgsz", "640",
                "--workers", "0",
            ],
            stdout=log,
            stderr=subprocess.STDOUT,
            env=environment,
            # Ultralytics downloads the pretrained weights into its working
            # folder; keep them beside the other local training files.
            cwd=str(script.parent / "runs"),
            creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
        )
        self.ai_training = {
            "process": process,
            "log": log,
            "run_id": run_id,
            "folder": folder,
            "object_id": obj["id"],
            "object_name": obj["name"],
            "model": model,
            "epochs": epochs,
            "images": count,
            "mount": self._camera_mount(),
            "started_ns": time.time_ns(),
            "registered": None,
        }
        self.database.event(
            "AiTrainingStarted",
            {"run_id": run_id, "object_id": obj["id"], "model": model, "epochs": epochs, "images": count},
            actor,
        )
        return self.ai_training_status()

    def _ai_train_cancel(self, actor):
        training = self.ai_training
        if not training or training["process"].poll() is not None:
            raise Rejected("AI_TRAINING_NOT_RUNNING", 409)
        training["process"].terminate()
        self.database.event("AiTrainingCancelled", {"run_id": training["run_id"]}, actor)
        return {}

    def ai_training_status(self):
        """State of the last training; registers its model once it is done."""
        training = self.ai_training
        if not training:
            return {"state": "none"}
        exit_code = training["process"].poll()
        progress = read_progress(training["folder"] / "output")
        if exit_code is not None and not training["log"].closed:
            training["log"].close()
        if exit_code is not None and progress.get("state") not in ("done", "failed"):
            progress = {
                **progress,
                "state": "failed",
                "error": progress.get("error") or f"exit code {exit_code}",
            }
        if progress.get("state") == "done" and training["registered"] is None:
            training["registered"] = self._ai_register(training)
        return {
            "run_id": training["run_id"],
            "object_id": training["object_id"],
            "object_name": training["object_name"],
            "model": training["model"],
            "epochs_requested": training["epochs"],
            "images": training["images"],
            "started_ns": training["started_ns"],
            "registered_model_id": training["registered"],
            **progress,
        }

    def _ai_register(self, training):
        output = training["folder"] / "output"
        try:
            result = json.loads((output / "result.json").read_text(encoding="utf-8"))
            source = output / "model.onnx"
            digest = sha256_file(source)
        except (OSError, ValueError):
            return False
        if digest != result.get("sha256"):
            return False
        model_id = str(uuid4())
        target = self.data / "ai_vision" / "models" / f"{model_id}.onnx"
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
        profile = {
            "id": model_id,
            "revision": 1,
            "status": "verified",
            "name": f"{training['object_name']} {training['model']} {time.strftime('%Y-%m-%d %H:%M')}",
            "object_id": training["object_id"],
            "classes": result["classes"],
            "image_size": result["image_size"],
            "mount": training["mount"],
            "metrics": result.get("metrics"),
            "sha256": digest,
            "run_id": training["run_id"],
            "model": training["model"],
            "epochs": training["epochs"],
            "images": training["images"],
            "training_seconds": result.get("training_seconds"),
            "ultralytics_version": result.get("ultralytics_version"),
            "score_min": 0.5,
            "created_ns": time.time_ns(),
        }
        with self.db:
            self.database.save_profile("ai_models", profile)
            self.database.event(
                "AiModelRegistered",
                {key: profile[key] for key in ("id", "object_id", "metrics", "sha256", "images")},
            )
        return model_id

    def _ai_activate(self, p, actor):
        self._idle()
        obj = self._ai_part(p)
        chosen = dict(self.database.setting("ai_part_models", {}) or {})
        model_id = p.get("model_id")
        if model_id is None:
            chosen.pop(obj["id"], None)
        else:
            try:
                model = self.database.profile("ai_models", model_id)
            except ValueError as error:
                raise Rejected("PROFILE_NOT_FOUND", 404) from error
            if model.get("object_id") != obj["id"]:
                raise Rejected("AI_MODEL_FOR_OTHER_PART", 422)
            if model.get("mount") != self._camera_mount():
                raise Rejected("AI_MODEL_FOR_OTHER_MOUNT", 422)
            chosen[obj["id"]] = model_id
        self.database.set_setting("ai_part_models", chosen)
        self.database.event("AiModelActivated", {"object_id": obj["id"], "model_id": model_id}, actor)
        return {"object_id": obj["id"], "model_id": model_id}

    def _ai_test(self, p):
        """Capture and show what the model and the depth see, without picking."""
        self._idle()
        obj = self._ai_part(p)
        model_id = p.get("model_id") or (self.database.setting("ai_part_models", {}) or {}).get(obj["id"])
        if not model_id:
            raise Rejected("AI_MODEL_REQUIRED", 409)
        try:
            model = self.database.profile("ai_models", model_id)
        except ValueError as error:
            raise Rejected("PROFILE_NOT_FOUND", 404) from error
        cell = self._ai_at_inspect_a(p)
        asset = self._capture_physical("ai_test")
        detection = self._detect_physical(asset, cell["inspect_a"])
        classification = self._classify_ai(asset, detection["candidates"], obj, model, cell)
        result = json.loads(json.dumps({
            "asset_id": asset["asset_id"],
            "model_id": model["id"],
            "detections": classification["detections"],
            "matches": classification["matches"],
            "candidates": classification["candidates"],
            "inference_ms": classification.get("inference_ms"),
            "region": cell["inspect_a"].get("detection_region"),
        }, default=str))
        self.database.event("AiVisionTested", result)
        return result

    def _physical_jog_step(self, p, actor):
        """One bounded step of the real robot, executed by the controller program.

        The program keeps running and reporting the axes, so the pose stays
        known between steps; jogging from the pendant stops it. The operator
        confirms every session of stepping in the interface and stands at the
        cell: the application checks limits, not the path.
        """
        self._idle()
        if p.get("confirmed") is not True:
            raise Rejected("OPERATOR_CONFIRMATION_REQUIRED", 422)
        if self.workstation().get("adapter") != "estun_socket" or self.database.setting("maintenance", False):
            raise Rejected("ESTUN_JOG_STEP_UNAVAILABLE", 409)
        channel = self.robot_link.status().get("channels", {}).get("command", {})
        if (
            not channel.get("connected")
            or channel.get("age_ms") is None
            or channel["age_ms"] > 3000
            or "jog_step_v1" not in channel.get("features", [])
        ):
            raise Rejected("ESTUN_JOG_STEP_UNAVAILABLE", 409)
        mode, axis, step = p.get("mode"), p.get("axis"), p.get("step")
        parameters = {"mode": mode, "axis": axis, "step": step}
        try:
            validate_skill_parameters("jog_step", parameters)
        except RobotLinkError as error:
            raise Rejected(error.code, 422) from error
        telemetry = self.controller_joint_state or {}
        if time.time_ns() - telemetry.get("received_time_ns", 0) > 3_000_000_000:
            raise Rejected("CONTROLLER_TELEMETRY_REQUIRED", 409)
        if mode == "joint":
            # The controller guards its own soft limits; this is the model's
            # limit for the same axis, checked before anything is sent.
            station = self.workstation()
            try:
                binding = self.joint_binding()["joints"]
                index, joint = next(
                    (position, item) for position, item in enumerate(binding) if item["index"] == axis - 1
                )
                limits = self.robot_models.get(
                    station["robot_model_id"], station["robot_model_version"]
                )["manifest"]["joints"][index]
                target = telemetry["positions"][index] + joint["sign"] * math.radians(float(step))
                inside = float(limits["lower"]) <= target <= float(limits["upper"])
            except (Rejected, RobotModelError, StopIteration, KeyError, TypeError, ValueError, IndexError) as error:
                raise Rejected("ESTUN_JOG_LIMIT_UNKNOWN", 409) from error
            if not inside:
                raise Rejected("JOINT_LIMIT_EXCEEDED", 422)
        command_id = str(uuid4())
        try:
            self._send_speeds()
            self._send_tool()
            self._send_limits()
            result = self.robot_link.dispatch(
                "jog_step", parameters, timeout=60, command_id=command_id, commissioning=True
            )
        except RobotLinkError as error:
            # Keep what was asked and where the controller said the tool was,
            # so a bounds refusal (detail 4) can be explained afterwards.
            self.database.event("PhysicalJogRefused", {
                "command_id": command_id, "mode": mode, "axis": axis, "step": step,
                "code": error.code, "tcp": telemetry.get("tcp"), "positions": telemetry.get("positions"),
            }, actor)
            raise Rejected(error.code, 409) from error
        self._note_skill_completed("jog_step")
        record = {
            "command_id": command_id,
            "mode": mode,
            "axis": axis,
            "step": step,
            "state": result.get("state"),
        }
        self.database.event("PhysicalJogStep", record, actor)
        return record

    def joint_binding(self):
        """The controller-to-model axis binding of the active workstation."""
        station = self.workstation()
        if not station.get("robot_model_id") or not station.get("robot_model_version"):
            raise Rejected("ROBOT_MODEL_REVISION_REQUIRED", 422)
        path = (
            self.robot_models.root / station["robot_model_id"]
            / station["robot_model_version"] / "bindings"
            / f"{station.get('controller_binding') or station.get('adapter')}.json"
        )
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as error:
            raise Rejected("CONTROLLER_BINDING_REQUIRED", 422) from error

    def _link_ready_for_operator_run(self):
        """A fresh Link v2 command channel that advertises taught poses and pick parameters."""
        if self.workstation().get("adapter") != "estun_socket":
            return False
        if self.database.setting("maintenance", False):
            return False
        channel = self.robot_link.status().get("channels", {}).get("command", {})
        features = channel.get("features", [])
        return bool(
            channel.get("connected")
            and "taught_poses_v1" in features
            and "inband_params_v1" in features
            and channel.get("age_ms") is not None
            and channel["age_ms"] <= 3000
        )

    def _motion_authorized(self):
        """Motion of a running job: the full gate, or a run the operator authorized.

        The controller program sends no state, mode, alarm or tool yet. A run
        started with the explicit confirmation of those by the operator is
        allowed while the link is fresh; it is recorded as such and never
        reported as a controller readback.
        """
        # Called from the job thread while the telemetry thread writes to the
        # same database connection; both read profiles and settings, so the
        # check runs under the planner lock like every other database access.
        with self.lock:
            if self.physical_ready():
                return True
            active = self.active or {}
            return bool(
                active.get("authorization") == "operator_confirmed"
                and self._link_ready_for_operator_run()
            )

    def _physical_blockers(self):
        station = self.workstation()
        status = self._controller_status()
        telemetry = self.controller_joint_state or {}
        blockers = []
        if not self._commissioning():
            blockers.append("COMMISSIONING_REQUIRED")
        if not status.get("channels", {}).get("command", {}).get("connected"):
            blockers.append("ESTUN_COMMAND_CHANNEL_UNAVAILABLE")
        if not status.get("telemetry_available"):
            blockers.append("CONTROLLER_TELEMETRY_REQUIRED")
        if telemetry.get("controller_state") != "ready":
            blockers.append("CONTROLLER_NOT_READY")
        if telemetry.get("mode") in (None, "unknown"):
            blockers.append("CONTROLLER_MODE_UNKNOWN")
        elif telemetry.get("mode") != "automatic":
            blockers.append("CONTROLLER_AUTOMATIC_MODE_REQUIRED")
        if telemetry.get("alarms"):
            blockers.append("CONTROLLER_ALARM_ACTIVE")
        if station.get("adapter") == "estun_socket" and not self._tool_matches_controller():
            blockers.append("CONTROLLER_TOOL_MISMATCH")
        return blockers

    def owns(self, user, client):
        if user.get("via_assistant"):
            # A token acts only while the person holding control has bound it.
            return self._assistant_owns(user)
        return bool(
            self.lease
            and self.lease["expires"] > time.monotonic()
            and self.lease["session"] == user["session"]
            and self.lease["client"] == client
        )

    def heartbeat(self, user, client, jog_id=None):
        with self.lock:
            if not self.owns(user, client):
                raise Rejected("CONTROL_REQUIRED", 403)
            self.lease["expires"] = time.monotonic() + self.LEASE_SECONDS
            self.lease["heartbeat_at"] = time.monotonic()
            self.lease["heartbeats"] = self.lease.get("heartbeats", 0) + 1
            if jog_id and self.jog and self.jog["id"] == jog_id:
                self.jog["expires"] = time.monotonic() + self.JOG_SECONDS

    def disconnect(self, user, client):
        with self.lock, self.db:
            if self.owns(user, client) and self.jog:
                self.jog = None
                self.database.event(
                    "JogStopped", {"reason": "CLIENT_DISCONNECTED"}, user["username"]
                )

    def state(self, user=None, client=None):
        with self.lock:
            camera_configured = bool(
                os.environ.get("ROBOT_PLANNER_CAMERA_PYTHON")
                or (Path(__file__).parent.parent / "camera-runtime.json").is_file()
            )
            latest = self.db.execute(
                "SELECT * FROM jobs ORDER BY created DESC LIMIT 1"
            ).fetchone()
            job = dict(latest) if latest else None
            if job:
                job["snapshot"] = json.loads(job["snapshot"])
                if job["snapshot"].get("mode") == "physical":
                    result = self.database.setting("last_physical_result") or {}
                    if result.get("job_id") == job["id"]:
                        job["physical_result"] = result
            active = None
            if self.active:
                active = {
                    k: self.active[k]
                    for k in ("id", "phase", "pause", "stop", "verified", "scene", "mode", "method", "production", "path")
                    if k in self.active
                }
            sequence = self.db.execute(
                "SELECT COALESCE(MAX(sequence),0) FROM events"
            ).fetchone()[0]
            lease = None
            if self.lease and self.lease["expires"] > time.monotonic():
                lease = {
                    "username": self.lease["username"],
                    "client": self.lease["client"],
                    "owned": bool(user and self.owns(user, client)),
                    "remaining": max(0, self.lease["expires"] - time.monotonic()),
                }
            station = self.workstation()
            active_tool = self._active_tool_profile(station)
            model_id = station.get("robot_model_id")
            model_version = station.get("robot_model_version")
            robot_model = None
            joint_names = [f"joint_{index}" for index in range(1, len(self.joints) + 1)]
            if model_id and model_version:
                try:
                    robot_model = self.robot_models.get(model_id, model_version)
                    joint_names = [joint["name"] for joint in robot_model["manifest"]["joints"]]
                    if len(self.joints) != len(joint_names):
                        self.joints = [0.0] * len(joint_names)
                except RobotModelError:
                    pass
            joint_state = self._published_joint_state()
            observability = {
                "foxglove": {
                    **self.telemetry.status(),
                    "enabled": True,
                    "available": True,
                }
                if self.telemetry
                else {
                    "state": "disabled" if self.telemetry_available else "stopped",
                    "enabled": False,
                    "available": self.telemetry_available,
                    "host": "0.0.0.0",
                    "port": 8765,
                    "model_id": model_id,
                    "model_version": model_version,
                    "last_sequence": None,
                    "last_message_ns": None,
                    "error_code": "TELEMETRY_DISABLED",
                }
            }
            controller = self._controller_status()
            return dict(
                revision=self.revision,
                sequence=sequence,
                hardware_connected=controller.get("connected", False),
                controller_telemetry_available=controller.get(
                    "telemetry_available", False
                ),
                camera_available=camera_configured,
                simulation_available=True,
                physical_motion_enabled=self.physical_ready(),
                operator_run_available=self._link_ready_for_operator_run(),
                pose_check=self.pose_check(),
                motion_speeds=self.database.setting("motion_speeds"),
                safety_area=area_to_dict(active_safety_area()),
                safety_area_controller=self._safety_area_controller_state(),
                destination_points=self.database.setting("destination_points"),
                part_methods=self.part_methods(),
                laser=self.laser_state(),
                opcua=self.opcua_state(),
                vision_robot_output=bool(self.database.setting("vision_robot_output", False)),
                opcua_settings=self.opcua_settings_public(),
                plate_fiducials=self.database.setting("plate_fiducials"),
                plate_fiducials_pending=self._fiducial_pending_state(),
                plate_correction_fixed=self._plate_fixed_state(),
                link_features=self._link_features(),
                outcome_unknown=bool(self.robot_link.status().get("outcome_unknown")),
                server_version=__version__,
                server_commit=SOURCE_COMMIT,
                workstation_adapter=self.workstation().get("adapter"),
                physical_motion_blockers=self._physical_blockers(),
                engine="dora" if self.dora else "in_process",
                control=lease,
                active=active,
                latest_job=job,
                physical_preview=self.database.setting("last_physical_preview"),
                assistant=self._assistant_state(user, client),
                workstation=station,
                active_tool_profile=active_tool,
                active_tcp=(active_tool or {}).get("tcp_mm_deg"),
                robot_model=robot_model,
                capabilities={
                    "tasks": True,
                    "step_jog": True,
                    "continuous_jog": True,
                    "physical_motion": self.physical_ready(),
                    "controller_service": controller.get("capabilities", {}),
                    "rgbd": camera_configured,
                    "teaching_images": True,
                    "live_simulation": True,
                    "robot_model_catalog": True,
                    "mujoco": self._mujoco_available(),
                    "foxglove_live": observability["foxglove"]["state"] == "running",
                    "mcap_export": True,
                },
                joints=self.joints[:],
                joint_state=joint_state,
                controller_joint_state=self.controller_joint_state,
                tcp=self.tcp[:],
                jog=self.jog and {"id": self.jog["id"], "axis": self.jog["axis"]},
                pallet=self.database.setting("pallet"),
                simulation=self.database.setting("last_simulation"),
                simulation_playback=(
                    {
                        key: self.simulation_playback[key]
                        for key in ("simulation_id", "state", "frame_index", "frame_count")
                    }
                    if self.simulation_playback
                    else None
                ),
                observability=observability,
                controller=controller,
                commissioning=self._commissioning(),
                commissioning_evidence={
                    "poses": self.database.setting(
                        "commissioning_pose_observations", []
                    ),
                    "binding": self.database.setting(
                        "commissioning_binding_validation"
                    ),
                    "skills": self.database.setting(
                        "commissioning_skill_acceptance", {}
                    ),
                },
                busy=self.busy(),
            )

    def _joint_state_value(self):
        station = self.workstation()
        model_id = station.get("robot_model_id")
        model_version = station.get("robot_model_version")
        names = [f"joint_{index}" for index in range(1, len(self.joints) + 1)]
        if model_id and model_version:
            try:
                record = self.robot_models.get(model_id, model_version)
                names = [joint["name"] for joint in record["manifest"]["joints"]]
            except RobotModelError:
                pass
        if len(self.joints) != len(names):
            self.joints = [0.0] * len(names)
        return {
            "schema": "JointState.v1",
            "schema_version": 1,
            "model_id": model_id or "synthetic-model-v1",
            "model_version": model_version or "1.0.0",
            "source": "replay" if self.simulation_playback else "simulation",
            "sequence": self.joint_sequence,
            "source_time_ns": None,
            "received_time_ns": self.joint_received_time_ns,
            "stale": time.time_ns() - self.joint_received_time_ns > 2_000_000_000,
            "names": names,
            "positions": self.joints[:],
            "velocities": None,
        }

    @staticmethod
    def _mujoco_available():
        try:
            import mujoco  # noqa: F401
        except ImportError:
            return False
        return True

    def command(self, user, client, request_id, expected_revision, action, params):
        actor = user["id"] + ":" + client
        fingerprint = hashlib.sha256(
            json.dumps([action, params], sort_keys=True).encode()
        ).hexdigest()
        with self.lock:
            old = self.db.execute(
                "SELECT * FROM receipts WHERE id=?", (request_id,)
            ).fetchone()
            if old:
                if old["actor"] != actor or old["fingerprint"] != fingerprint:
                    raise Rejected("REQUEST_ID_CONFLICT")
                if old["result"] is None:
                    raise Rejected("REQUEST_OUTCOME_UNKNOWN")
                result = json.loads(old["result"])
                if "error" in result:
                    raise Rejected(result["error"], result["status"])
                return result
            if expected_revision != self.revision and action not in (
                "tasks.stop",
                "paths.stop",
                "jog.stop",
            ):
                raise Rejected("STALE_STATE")
            tech_actions = (
                "profiles.",
                "workstations.",
                "users.",
                "jog.",
                "pallet.",
                "maintenance.",
                "simulation.",
                "observability.",
                "controller.",
                "calibration.",
                "laser.",
                "commissioning.",
                "ai.",
                "fiducials.",
                "safety.",
            )
            if action.startswith(tech_actions) and user["role"] != "technician":
                raise Rejected("TECHNICIAN_REQUIRED", 403)
            # A language-model client (MCP token) may only look and propose.
            self._assistant_guard(user, action, params)
            free = {
                "control.acquire",
                "control.takeover",
                "control.release",
                "tasks.stop",
                "paths.stop",
                "jog.stop",
            }
            if action not in free and not self.owns(user, client):
                raise Rejected("CONTROL_REQUIRED", 403)
            with self.db:
                self.db.execute(
                    "INSERT INTO receipts VALUES(?,?,?,NULL)",
                    (request_id, actor, fingerprint),
                )
            try:
                with self.db:
                    self.db.execute("BEGIN IMMEDIATE")
                    result = self._dispatch(user, client, action, params) or {}
                    self._bump(
                        "CommandAccepted",
                        {"action": action, "request_id": request_id},
                        user.get("actor") or user["username"],
                    )
                    result.update(state_revision=self.revision, request_id=request_id)
                    self.db.execute(
                        "UPDATE receipts SET result=? WHERE id=?",
                        (json.dumps(result), request_id),
                    )
            except (Rejected, ValueError, KeyError, TypeError) as error:
                code = error.code if isinstance(error, Rejected) else "INVALID_REQUEST"
                status = error.status if isinstance(error, Rejected) else 422
                with self.db:
                    self.db.execute(
                        "UPDATE receipts SET result=? WHERE id=?",
                        (json.dumps(dict(error=code, status=status)), request_id),
                    )
                    self.database.event(
                        "CommandRejected",
                        dict(action=action, code=code),
                        user.get("actor") or user["username"],
                    )
                raise Rejected(code, status) from error
            return result

    def _idle(self):
        if self.busy() or self.jog or self.simulation_playback:
            raise Rejected("WORKSTATION_BUSY")

    def _dispatch(self, user, client, action, p):
        if action.startswith("assistant."):
            return self._assistant_command(user, client, action, p)
        if action in ("control.acquire", "control.takeover"):
            if (
                self.lease
                and self.lease["expires"] > time.monotonic()
                and not self.owns(user, client)
            ):
                if action != "control.takeover" or user["role"] != "technician":
                    raise Rejected("CONTROL_BUSY")
            self.jog = None
            self.lease = dict(
                session=user["session"],
                client=client,
                username=user["username"],
                expires=time.monotonic() + self.LEASE_SECONDS,
            )
            return {}
        if action == "control.release":
            if not self.owns(user, client):
                raise Rejected("CONTROL_REQUIRED", 403)
            self.jog = None
            self.lease = None
            return {}
        if action == "users.create":
            username = str(p["username"]).strip()
            if not 3 <= len(username) <= 40 or p["role"] not in (
                "operator",
                "technician",
            ):
                raise Rejected("INVALID_USER", 422)
            if self.db.execute(
                "SELECT 1 FROM users WHERE username=?", (username,)
            ).fetchone():
                raise Rejected("USER_EXISTS")
            self.db.execute(
                "INSERT INTO users VALUES(?,?,?,?,1)",
                (str(uuid4()), username, password_hash(p["password"]), p["role"]),
            )
            return {}
        if action == "users.disable":
            if p["id"] == user["id"]:
                raise Rejected("CANNOT_DISABLE_SELF")
            self.db.execute("UPDATE users SET enabled=0 WHERE id=?", (p["id"],))
            sessions = [
                r[0]
                for r in self.db.execute(
                    "SELECT token FROM sessions WHERE user_id=?", (p["id"],)
                )
            ]
            if self.lease and self.lease["session"] in sessions:
                self.lease = self.jog = None
            self.db.execute("DELETE FROM sessions WHERE user_id=?", (p["id"],))
            return {}
        if action == "pallet.save":
            self._idle()
            grid = PalletGrid(**p)
            grid.validate()
            if grid.capacity > 100:
                raise Rejected("GRID_TOO_LARGE", 422)
            self.database.set_setting("pallet", asdict(grid))
            return {}
        if action == "profiles.save":
            return self._save_profile(p)
        if action == "profiles.test":
            return self._test_profile(p)
        if action == "objects.measure_limits":
            # The teaching method of T-051: measure real parts and things that
            # are not the part with the classic recognizer, then suggest the
            # limits from what it read. No robot motion and no camera capture
            # happens here; the operator adds captures in the Parts dialog.
            return self._measure_limits(p, user)
        if action == "profiles.rebase":
            return self._rebase_profile(p)
        if action in ("profiles.archive", "profiles.restore"):
            self._idle()
            kind = p.get("kind")
            if kind not in ("objects", "workstations"):
                raise Rejected("INVALID_PROFILE_KIND", 422)
            profile = self.database.profile(kind, p["id"])
            archived = action == "profiles.archive"
            if (
                archived
                and kind == "workstations"
                and profile["id"] == self.database.setting("active_workstation", "simulation")
            ):
                raise Rejected("WORKSTATION_ACTIVE", 409)
            self.database.set_profile_archived(
                kind, profile["id"], archived, user["username"]
            )
            self.database.event(
                "ProfileArchived" if archived else "ProfileRestored",
                {
                    "kind": kind,
                    "id": profile["id"],
                    "revision": profile["revision"],
                },
                user["username"],
            )
            return {"id": profile["id"], "archived": archived}
        if action == "profiles.delete_archived" and p.get("kind") == "workstations":
            self._idle()
            station = self.database.profile("workstations", p["id"])
            if station["id"] == self.database.setting("active_workstation", "simulation"):
                raise Rejected("WORKSTATION_ACTIVE", 409)
            if not self.database.profile_archived("workstations", station["id"]):
                raise Rejected("PROFILE_NOT_ARCHIVED", 409)
            # Job snapshots, manipulations and audit events keep their own copy
            # of the workstation, so only its profile revisions go.
            revisions = self.database.delete_archived_profile("workstations", station["id"])
            self.database.event(
                "ArchivedProfileDeleted",
                {
                    "kind": "workstations",
                    "id": station["id"],
                    "name": station["name"],
                    "revisions_deleted": revisions,
                },
                user["username"],
            )
            return {"id": station["id"], "revisions_deleted": revisions}
        if action == "profiles.delete_archived":
            self._idle()
            if p.get("kind") != "objects":
                raise Rejected("INVALID_PROFILE_KIND", 422)
            profile = self.database.profile("objects", p["id"])
            if not self.database.profile_archived("objects", profile["id"]):
                raise Rejected("PROFILE_NOT_ARCHIVED", 409)
            summary = self.database.delete_archived_object(profile["id"])
            self.database.event(
                "ArchivedProfileDeleted",
                {
                    "kind": "objects",
                    "id": profile["id"],
                    "name": profile["name"],
                    **summary,
                },
                user["username"],
            )
            return {"id": profile["id"], **summary}
        if action == "workstations.activate":
            self._idle()
            station = self.database.profile("workstations", p["id"])
            if self.database.profile_archived("workstations", station["id"]):
                raise Rejected("WORKSTATION_ARCHIVED", 409)
            self.database.set_setting("active_workstation", station["id"])
            self._synchronize_joint_vector(station)
            if self.telemetry:
                self.telemetry.configure(station, self._active_tool_profile(station))
            self.controller.configure(station)
            self._configure_estun()
            return {}
        if action in (
            "controller.communication.start",
            "controller.communication.stop",
            "controller.communication.restart",
        ):
            self._idle()
            if self.workstation().get("adapter") != "estun_socket":
                raise Rejected("ESTUN_WORKSTATION_REQUIRED", 422)
            if action == "controller.communication.start":
                self.database.set_setting("controller_communication_enabled", True)
                self._configure_estun()
            elif action == "controller.communication.stop":
                self.database.set_setting("controller_communication_enabled", False)
                self._configure_estun()
            else:
                if not self.database.setting("controller_communication_enabled", False):
                    raise Rejected("CONTROLLER_COMMUNICATION_STOPPED", 409)
                self.robot_link.restart()
            return self._controller_status()
        if action == "controller.test":
            if self.workstation().get("adapter") == "estun_socket":
                return self._controller_status()
            return self.controller.probe()
        if action in ("controller.hold", "controller.stop"):
            try:
                return self.robot_link.dispatch(action.split(".")[1], timeout=3)
            except RobotLinkError as error:
                raise Rejected(error.code, 409) from error
        if action.startswith("controller.motion") or action in (
            "controller.program.start",
            "controller.jog",
        ):
            raise Rejected("PHYSICAL_MOTION_DISABLED", 403)
        if action.startswith("controller."):
            raise Rejected("CONTROLLER_PROTOCOL_NOT_COMMISSIONED", 409)
        if action == "calibration.solve":
            return self._solve_calibration(p)
        if action == "commissioning.pose.capture":
            return self._capture_commissioning_pose(p, user["username"])
        if action == "commissioning.binding.validate":
            return self._validate_commissioning_binding(p, user["username"])
        if action == "commissioning.skill.test":
            return self._test_commissioning_skill(p, user["username"])
        if action == "commissioning.complete":
            return self._complete_commissioning(p, user["username"])
        if action == "simulation.replay":
            if self.simulation_playback:
                raise Rejected("SIMULATION_ALREADY_PLAYING")
            self._idle()
            simulation = self.database.setting("last_simulation")
            if not simulation or not simulation.get("joint_trajectory"):
                raise Rejected("SIMULATION_NOT_AVAILABLE", 404)
            self._start_simulation_playback(
                simulation["id"], simulation["joint_trajectory"]
            )
            return {"simulation_id": simulation["id"], "playing": True}
        if action == "observability.set_enabled":
            enabled = p.get("enabled")
            if type(enabled) is not bool:
                raise Rejected("INVALID_REQUEST", 422)
            if enabled and not self.telemetry_available:
                raise Rejected("TELEMETRY_UNAVAILABLE", 409)
            self.database.set_setting("foxglove_enabled", enabled)
            if enabled and not self.telemetry:
                self._start_telemetry()
            elif not enabled and self.telemetry:
                telemetry, self.telemetry = self.telemetry, None
                telemetry.close()
            self.database.event("FoxgloveEnabledChanged", {"enabled": enabled}, user["username"])
            return {"enabled": enabled}
        if action == "observability.restart":
            if not self.telemetry:
                raise Rejected("TELEMETRY_DISABLED", 409)
            self.telemetry.restart()
            return {"state": "restarting"}
        if action == "tasks.start":
            self._idle()
            return self._start_job(p)
        if action == "link.outcome.acknowledge":
            return self._acknowledge_unknown_outcome(p, user["username"])
        if action == "motion.speeds.save":
            return self._save_speeds(p, user["username"])
        if action == "safety.area.save":
            return self._save_safety_area(p, user["username"])
        if action == "destination.save":
            return self._save_destination(p, user["username"])
        if action.startswith("fiducials."):
            return self._fiducials_command(action, p, user["username"])
        if action.startswith("calibration.reference."):
            return self._reference_command(action, p, user["username"])
        if action == "destination.point_from_pixel":
            return self._destination_point_from_pixel(p)
        if action == "cells.adopt_pose":
            return self._adopt_pose(p, user["username"])
        if action == "tasks.physical.one.preview":
            self._idle()
            return self._preview_physical_part(p)
        if action == "tasks.physical.one.start":
            self._idle()
            return self._start_physical_job({**p, "count": 1}, user["username"])
        if action == "tasks.physical.start":
            self._idle()
            return self._start_physical_job(p, user["username"])
        if action == "tasks.physical.finish":
            # Production mode: finish the part in hand, then go home.
            if not self.active or not self.active.get("production"):
                raise Rejected("NO_PRODUCTION_RUN", 409)
            self.active["production"]["finish_requested"] = True
            if self.physical_runner:
                self.physical_runner.finish()
            self.database.event("PhysicalProductionFinishRequested", {"job_id": self.active["id"]}, user["username"])
            return {}
        if action == "paths.stop":
            # Path v1: the run stops after the current chunk and retreats.
            action = "tasks.stop"
        elif action.startswith("paths."):
            if action in ("paths.capture", "paths.save") and user["role"] != "technician":
                raise Rejected("TECHNICIAN_REQUIRED", 403)
            return self._path_command(action, p, user["username"])
        elif action == "outputs.opcua.save":
            # Vision stage 4B (docs/VISION_TOOLS.md): the OPC UA server settings.
            if user["role"] != "technician":
                raise Rejected("TECHNICIAN_REQUIRED", 403)
            return self._opcua_save(p, user["username"])
        elif action.startswith("laser."):
            return self._laser_command(action, p, user["username"])
        elif action == "vision.robot_output.save":
            if user["role"] != "technician":
                raise Rejected("TECHNICIAN_REQUIRED", 403)
            return self._vision_robot_output_save(p, user["username"])
        elif action.startswith("vision."):
            if action != "vision.test" and user["role"] != "technician":
                raise Rejected("TECHNICIAN_REQUIRED", 403)
            return self._vision_command(action, p, user["username"])
        if action in ("tasks.pause", "tasks.resume", "tasks.stop"):
            if not self.active:
                raise Rejected("NO_ACTIVE_TASK")
            if action == "tasks.pause" and self.active.get("mode") == "path":
                raise Rejected("TASK_PAUSE_UNSUPPORTED", 409)
            if action == "tasks.pause":
                self.active["pause"] = True
                if self.physical_runner:
                    self.physical_runner.pause()
                self.db.execute(
                    "UPDATE jobs SET state='pause_requested' WHERE id=?",
                    (self.active["id"],),
                )
            elif action == "tasks.resume":
                if self.active["phase"] != "paused":
                    raise Rejected("TASK_NOT_PAUSED")
                self.active["pause"] = False
                if self.physical_runner:
                    self.physical_runner.resume()
                self.db.execute(
                    "UPDATE jobs SET state='running' WHERE id=?", (self.active["id"],)
                )
            else:
                self.active["stop"] = True
                if self.physical_runner:
                    self.physical_runner.stop()
                self.db.execute(
                    "UPDATE jobs SET state='stopping' WHERE id=?", (self.active["id"],)
                )
            return {}
        if action.startswith("review."):
            return self._review(action, p)
        if action == "jog.stop":
            # Stopping simulated motion is always available to an authenticated technician.
            self.jog = None
            return {}
        if action.startswith("ai."):
            return self._ai_command(action, p, user["username"])
        if action == "jog.physical":
            return self._physical_jog_step(p, user["username"])
        if action in ("jog.step", "jog.start"):
            self._idle()
            if self.database.setting("maintenance", False):
                raise Rejected("MAINTENANCE_MODE")
            axis = p["axis"]
            if axis not in [f"J{i}" for i in range(1, len(self.joints) + 1)] + ["X", "Y", "Z"]:
                raise Rejected("INVALID_AXIS", 422)
            direction = p["direction"]
            if type(direction) is not int or direction not in (-1, 1):
                raise Rejected("INVALID_DIRECTION", 422)
            if action == "jog.step":
                amount = number(p.get("amount", 0.01), 0.0001, 0.1)
                self._jog_delta(axis, direction * amount)
                return {}
            speed = number(p.get("speed", 0.05), 0.001, 0.1)
            self.jog = dict(
                id=str(uuid4()),
                axis=axis,
                direction=direction,
                speed=speed,
                expires=time.monotonic() + self.JOG_SECONDS,
            )
            return {"jog_id": self.jog["id"]}
        if action == "maintenance.prepare":
            self._idle()
            self.database.set_setting("maintenance", True)
            return {}
        if action == "maintenance.cancel":
            self.database.set_setting("maintenance", False)
            return {}
        raise Rejected("UNKNOWN_ACTION", 422)

    def _jog_delta(self, axis, amount):
        if axis.startswith("J"):
            try:
                index = int(axis[1:]) - 1
            except ValueError as error:
                raise Rejected("INVALID_AXIS", 422) from error
            if index < 0 or index >= len(self.joints):
                raise Rejected("INVALID_AXIS", 422)
            lower, upper = -math.pi, math.pi
            station = self.workstation()
            model_id = station.get("robot_model_id")
            model_version = station.get("robot_model_version")
            if model_id and model_version:
                try:
                    joint = self.robot_models.get(model_id, model_version)["manifest"][
                        "joints"
                    ][index]
                    lower, upper = float(joint["lower"]), float(joint["upper"])
                except (RobotModelError, IndexError):
                    pass
            self.joints[index] = min(
                upper, max(lower, self.joints[index] + amount)
            )
        else:
            index = "XYZ".index(axis)
            self.tcp[index] = min(1.0, max(-1.0, self.tcp[index] + amount))
        self.joint_sequence += 1
        self.joint_received_time_ns = time.time_ns()

    def _save_profile(self, p):
        kind = p["kind"]
        if kind not in (
            "objects",
            "manipulations",
            "workstations",
            "tools",
            "calibrations",
            "cells",
            "cameras",
        ):
            raise Rejected("INVALID_PROFILE_KIND", 422)
        previous = None
        id = p.get("id") or str(uuid4())
        if p.get("id"):
            previous = self.database.profile(kind, id)
            if p.get("base_revision") != previous["revision"]:
                raise Rejected("STALE_PROFILE")
        name = str(p.get("name", "")).strip()
        if not name or len(name) > 120:
            raise Rejected("INVALID_NAME", 422)
        value = dict(
            id=id,
            name=name,
            revision=previous["revision"] + 1 if previous else 1,
            status="draft",
            physical_verified=False,
        )
        if kind == "objects":
            dimensions = vector(p["dimensions_mm"], 3, 0.1, 2000)
            tolerances = vector(p.get("tolerances_mm", [2, 2, 1]), 3, 0, 100)
            samples = p.get("samples", [])
            if not 1 <= len(samples) <= 12:
                raise Rejected("SAMPLES_REQUIRED", 422)
            for sample in samples:
                self.asset_path(sample["asset_id"])
                descriptor(self.asset_path(sample["asset_id"]), sample["roi"])
            value.update(
                dimensions_mm=dimensions,
                tolerances_mm=tolerances,
                samples=samples,
                orientations=p.get("orientations", "flat"),
                confidence_min=number(p.get("confidence_min", 0.85), 0.5, 1.0),
            )
            # T-051: a tolerance the operator measured from real parts and from
            # things that are not the part.  Absent means the fixed rule above
            # stays in charge, so an old profile is unchanged.
            size_tolerance = p.get("size_tolerance_mm")
            if size_tolerance is not None:
                if not isinstance(size_tolerance, dict) or set(size_tolerance) != {
                    "footprint",
                    "height",
                }:
                    raise Rejected("SIZE_TOLERANCE_INVALID", 422)
                value["size_tolerance_mm"] = {
                    "footprint": number(size_tolerance["footprint"], 1.0, 50.0),
                    "height": number(size_tolerance["height"], 1.0, 50.0),
                }
            # Where the measured limits came from, so the audit of a later pick
            # can name the captures the operator showed.  It is evidence, not a
            # rule: the bands above are what the recognizer reads.
            limits_source = p.get("limits_source")
            if limits_source is not None:
                if not isinstance(limits_source, dict) or set(limits_source) != {
                    "measured_ns",
                    "asset_ids",
                    "part_count",
                    "not_part_count",
                }:
                    raise Rejected("LIMITS_SOURCE_INVALID", 422)
                asset_ids = limits_source["asset_ids"]
                if (
                    not isinstance(asset_ids, list)
                    or not 1 <= len(asset_ids) <= 10
                    or len(set(asset_ids)) != len(asset_ids)
                    or any(
                        not isinstance(asset_id, str)
                        or len(asset_id) != 32
                        or any(char not in "0123456789abcdef" for char in asset_id)
                        for asset_id in asset_ids
                    )
                ):
                    raise Rejected("LIMITS_SOURCE_INVALID", 422)
                measured_ns = limits_source["measured_ns"]
                if type(measured_ns) is not int or measured_ns <= 0:
                    raise Rejected("LIMITS_SOURCE_INVALID", 422)
                counts = {}
                for key in ("part_count", "not_part_count"):
                    count = limits_source[key]
                    if type(count) is not int or count < 0:
                        raise Rejected("LIMITS_SOURCE_INVALID", 422)
                    counts[key] = count
                value["limits_source"] = {
                    "measured_ns": measured_ns,
                    "asset_ids": list(asset_ids),
                    **counts,
                }
            if value["orientations"] not in ("flat", "flat_rotated"):
                raise Rejected("INVALID_ORIENTATION", 422)
        elif kind == "manipulations":
            object_profile = self.database.profile(
                "objects", p["object_id"], p["object_revision"]
            )
            # A manipulation made from a draft part can never be validated
            # (seen twice on 2026-10-22: saving measured limits makes a draft,
            # and the manipulation was added right after). Refuse it here.
            if object_profile.get("status") != "verified":
                raise Rejected("OBJECT_NOT_VERIFIED")
            station = self.workstation()
            value.update(
                object_id=object_profile["id"],
                object_revision=object_profile["revision"],
                workstation_id=station["id"],
                workstation_revision=station["revision"],
                tool=station["tool"],
                grasp_m=vector(p.get("grasp_m", [0, 0, 0]), 3),
                orientation_xyzw=vector(
                    p.get("orientation_xyzw", [0, 0, 0, 1]), 4, -1, 1
                ),
                approach_m=number(p.get("approach_m", 0.1), 0.001, 1),
                skill="pick_place",
            )
            if abs(sum(v * v for v in value["orientation_xyzw"]) - 1) > 1e-5:
                raise Rejected("INVALID_QUATERNION", 422)
        elif kind == "workstations":
            self._idle()
            adapter = p.get("adapter", "simulation")
            if adapter not in ("simulation", *get_robot_link_registry()):
                raise Rejected("UNKNOWN_ADAPTER", 422)
            robot_model_id = p.get("robot_model_id") or None
            robot_model_version = p.get("robot_model_version") or None
            controller_binding = p.get("controller_binding") or adapter
            if bool(robot_model_id) != bool(robot_model_version):
                raise Rejected("ROBOT_MODEL_REVISION_REQUIRED", 422)
            if robot_model_id:
                try:
                    model_record = self.robot_models.get(robot_model_id, robot_model_version)
                except RobotModelError as error:
                    raise Rejected(error.code, 422) from error
                binding_path = (
                    self.robot_models.root
                    / robot_model_id
                    / robot_model_version
                    / "bindings"
                    / f"{controller_binding}.json"
                )
                if not binding_path.is_file():
                    raise Rejected("CONTROLLER_BINDING_NOT_FOUND", 422)
                model_name = f"{model_record['manifest']['manufacturer']} {model_record['manifest']['model']}"
            else:
                model_name = str(p.get("model", "synthetic-model-v1"))
            value.update(
                adapter=adapter,
                model=model_name,
                robot_model_id=robot_model_id,
                robot_model_version=robot_model_version,
                controller_binding=controller_binding,
                calibration=str(p.get("calibration", "synthetic-calibration-v1")),
                tool=str(p.get("tool", "synthetic-gripper")),
                tool_profile_id=p.get("tool_profile_id") or None,
                tool_profile_revision=p.get("tool_profile_revision") or None,
                calibration_profile_id=p.get("calibration_profile_id") or None,
                calibration_profile_revision=p.get("calibration_profile_revision") or None,
                cell_profile_id=p.get("cell_profile_id") or None,
                cell_profile_revision=p.get("cell_profile_revision") or None,
                camera_profile_id=p.get("camera_profile_id") or None,
                camera_profile_revision=p.get("camera_profile_revision") or None,
            )
            if adapter == "estun_socket":
                controller = p.get("controller") or {}
                try:
                    value["controller"] = get_robot_link_registry()[adapter].validate_controller_config(controller)
                except RobotLinkError as error:
                    raise Rejected(error.code, 422) from error
            if not all(value[k].strip() for k in ("model", "calibration", "tool")):
                raise Rejected("MISSING_WORKSTATION_CONFIGURATION", 422)
        elif kind == "tools":
            verified = bool(p.get("verified"))
            gripper_control_mode = p.get("gripper_control_mode", "dual_output")
            if gripper_control_mode not in ("dual_output", "single_output"):
                raise Rejected("GRIPPER_CONTROL_MODE_INVALID", 422)
            open_output = self._io_channel(
                p.get("open_output"), optional=not verified or gripper_control_mode == "single_output"
            )
            close_output = self._io_channel(
                p.get("close_output"), optional=not verified or gripper_control_mode == "single_output"
            )
            control_output = self._io_channel(
                p.get("control_output"), optional=not verified or gripper_control_mode == "dual_output"
            )
            open_level = p.get("open_level")
            closed_level = p.get("closed_level")
            if gripper_control_mode == "single_output":
                if open_output is not None or close_output is not None:
                    raise Rejected("GRIPPER_OUTPUT_MODE_CONFLICT", 422)
                if verified and (
                    type(open_level) is not int
                    or type(closed_level) is not int
                    or {open_level, closed_level} != {0, 1}
                ):
                    raise Rejected("GRIPPER_OUTPUT_LEVELS_REQUIRED", 422)
            elif control_output is not None or open_level is not None or closed_level is not None:
                raise Rejected("GRIPPER_OUTPUT_MODE_CONFLICT", 422)
            controller_tool_id = p.get("controller_tool_id")
            if type(controller_tool_id) is not int or not 0 <= controller_tool_id <= 255:
                raise Rejected("CONTROLLER_TOOL_ID_INVALID", 422)
            if p.get("tcp_frame", "flange") != "flange":
                raise Rejected("TOOL_TCP_FRAME_INVALID", 422)
            tcp_mm_deg = vector(
                p.get("tcp_mm_deg", [0, 0, 140, 0, 0, 0]), 6, -5000, 5000
            )
            vacuum_cup_diameter_mm = number(
                p.get("vacuum_cup_diameter_mm", 0), 0, 200
            )
            telemetry = self.controller_joint_state or {}
            # Link v2 sends no tool readback. The operator may confirm the tool
            # instead; the profile then says so and carries no readback.
            operator_confirmed = verified and p.get("verification") == "operator_confirmed"
            if verified and not operator_confirmed:
                received_ns = telemetry.get("received_time_ns")
                if (
                    type(received_ns) is not int
                    or time.time_ns() - received_ns > 3_000_000_000
                    or telemetry.get("active_tool_id") is None
                    or telemetry.get("controller_tool_tcp_mm_deg") is None
                ):
                    raise Rejected("CONTROLLER_TOOL_READBACK_UNAVAILABLE", 422)
            readback = (
                {
                    "active_tool_id": telemetry.get("active_tool_id"),
                    "tcp_mm_deg": telemetry.get("controller_tool_tcp_mm_deg"),
                    "captured_ns": telemetry.get("received_time_ns"),
                }
                if verified and not operator_confirmed else None
            )
            normalized_readback = None
            if readback is not None:
                if not isinstance(readback, dict):
                    raise Rejected("CONTROLLER_TOOL_READBACK_INVALID", 422)
                normalized_readback = {
                    "active_tool_id": readback.get("active_tool_id"),
                    "tcp_mm_deg": vector(
                        readback.get("tcp_mm_deg"), 6, -5000, 5000
                    ),
                    "captured_ns": int(readback["captured_ns"]),
                }
            if verified and not operator_confirmed and (
                not normalized_readback
                or normalized_readback["active_tool_id"] != controller_tool_id
                or any(
                    abs(actual - expected) > 0.01
                    for actual, expected in zip(
                        normalized_readback["tcp_mm_deg"], tcp_mm_deg
                    )
                )
            ):
                raise Rejected("CONTROLLER_TOOL_MISMATCH", 422)
            value.update(
                controller_tool_id=controller_tool_id,
                tcp_frame="flange",
                tcp_mm_deg=tcp_mm_deg,
                vacuum_cup_diameter_mm=vacuum_cup_diameter_mm,
                controller_readback=normalized_readback,
                verification=(
                    "operator_confirmed" if operator_confirmed
                    else "controller_readback" if verified else None
                ),
                open_output=open_output,
                close_output=close_output,
                gripper_control_mode=gripper_control_mode,
                control_output=control_output,
                open_level=open_level,
                closed_level=closed_level,
                open_input=self._io_channel(p.get("open_input"), optional=True),
                closed_input=self._io_channel(p.get("closed_input"), optional=True),
                pick_depth_mm=number(p.get("pick_depth_mm", 3.0), 0.0, 10.0),
                settle_s=number(p.get("settle_s", 0.3), 0.0, 10.0),
                timeout_s=number(p.get("timeout_s", 3.0), 0.1, 30.0),
                status="verified" if verified else "draft",
            )
            if open_output is not None and open_output == close_output:
                raise Rejected("GRIPPER_OUTPUTS_MUST_DIFFER", 422)
        elif kind == "calibrations":
            from .rgbd import validate_transform

            flange_to_camera = validate_transform(p["flange_to_camera"]).tolist()
            translation_limit_m = number(
                p.get("translation_limit_m", 0.002), 0.0001, 0.05
            )
            rotation_limit_deg = number(
                p.get("rotation_limit_deg", 0.5), 0.01, 10
            )
            value.update(
                flange_to_camera=flange_to_camera,
                translation_rms_m=number(p["translation_rms_m"], 0, 1),
                rotation_rms_deg=number(p["rotation_rms_deg"], 0, 180),
                translation_limit_m=translation_limit_m,
                rotation_limit_deg=rotation_limit_deg,
                observations=int(p.get("observations", 0)),
                status="verified" if p.get("verified") else "draft",
            )
            if value["status"] == "verified" and (
                value["translation_rms_m"] > translation_limit_m
                or value["rotation_rms_deg"] > rotation_limit_deg
            ):
                raise Rejected("CALIBRATION_TOLERANCE_EXCEEDED", 422)
        elif kind == "cameras":
            reference = (previous or {}).get("light_reference")
            if p.get("light_reference_asset_id"):
                bundle = self.asset_path(p["light_reference_asset_id"]).with_suffix(".rgbd")
                try:
                    reference = lighting.assess(
                        bundle, p.get("light_region") or self.default_light_region()
                    )
                except lighting.LightingError as error:
                    raise Rejected(error.code, 422) from error
                reference["asset_id"] = p["light_reference_asset_id"]
            elif p.get("clear_light_reference"):
                reference = None
            tolerance = p.get("light_tolerance") or {}
            if not isinstance(tolerance, dict) or any(
                key not in lighting.DEFAULT_TOLERANCE for key in tolerance
            ):
                raise Rejected("LIGHT_TOLERANCE_INVALID", 422)
            value.update(
                settings=camera_settings(p.get("settings")),
                light_reference=reference,
                light_tolerance={
                    key: number(tolerance[key], 0.0, 255.0) for key in tolerance
                },
                stop_cycle_on_light_change=bool(p.get("stop_cycle_on_light_change", True)),
                status="verified",
            )
        else:
            verified = bool(p.get("verified"))
            flange_to_camera = None
            calibration_profile = None
            if verified:
                if not p.get("calibration_profile_id") or not p.get(
                    "calibration_profile_revision"
                ):
                    raise Rejected("COMMISSIONING_PROFILE_REQUIRED", 422)
                calibration_profile = self.database.profile(
                    "calibrations",
                    p.get("calibration_profile_id"),
                    p.get("calibration_profile_revision"),
                )
                if calibration_profile.get("status") != "verified":
                    raise Rejected("COMMISSIONING_PROFILE_NOT_VERIFIED", 422)
                station = self.workstation()
                if not station.get("robot_model_id") or not station.get("robot_model_version"):
                    raise Rejected("ROBOT_MODEL_REVISION_REQUIRED", 422)
                robot_model = self.robot_models.get(
                    station["robot_model_id"], station["robot_model_version"]
                )
                if robot_model.get("status") != "validated":
                    raise Rejected("ROBOT_MODEL_NOT_VALIDATED", 422)
                flange_to_camera = calibration_profile["flange_to_camera"]
            inspect_a = self._inspect_pose(p.get("inspect_a"), flange_to_camera)
            inspect_b = self._inspect_pose(p.get("inspect_b"), flange_to_camera)
            value.update(
                inspect_a=inspect_a,
                inspect_b=inspect_b,
                safe_home=vector(
                    p.get("safe_home"), len(self.joints), -math.tau, math.tau
                ),
                above_b=vector(
                    p.get("above_b"), len(self.joints), -math.tau, math.tau
                ),
                detection_region=p.get("detection_region", [0.05, 0.05, 0.9, 0.9]),
                calibration_profile_id=(calibration_profile or {}).get("id"),
                calibration_profile_revision=(calibration_profile or {}).get("revision"),
                status="verified" if verified else "draft",
            )
        self.database.save_profile(kind, value)
        if (
            kind == "workstations"
            and id == self.database.setting("active_workstation", "simulation")
        ):
            self._synchronize_joint_vector(value)
            if getattr(self, "telemetry", None) is not None:
                self.telemetry.configure(value, self._active_tool_profile(value))
            self.controller.configure(value)
            self._configure_estun()
        return value

    def _solve_calibration(self, p):
        self._idle()
        try:
            result = solve_eye_in_hand(p.get("observations", []))
        except (RgbdError, KeyError, TypeError, ValueError) as error:
            code = error.code if isinstance(error, RgbdError) else "HAND_EYE_INPUT_INVALID"
            raise Rejected(code, 422) from error
        translation_limit = number(p.get("translation_limit_m", 0.002), 0.0001, 0.05)
        rotation_limit = number(p.get("rotation_limit_deg", 0.5), 0.01, 10)
        verified = (
            result["translation_rms_m"] <= translation_limit
            and result["rotation_rms_deg"] <= rotation_limit
        )
        result["verified"] = verified
        profile = self._save_profile(
            {
                "kind": "calibrations",
                "name": str(p.get("name") or "Camera eye-in-hand"),
                "flange_to_camera": result["flange_to_camera"],
                "translation_rms_m": result["translation_rms_m"],
                "rotation_rms_deg": result["rotation_rms_deg"],
                "translation_limit_m": translation_limit,
                "rotation_limit_deg": rotation_limit,
                "observations": result["observations"],
                "verified": verified,
            }
        )
        self.database.event(
            "HandEyeCalibrationSolved",
            {
                "profile_id": profile["id"],
                "revision": profile["revision"],
                "verified": verified,
                "translation_rms_m": result["translation_rms_m"],
                "rotation_rms_deg": result["rotation_rms_deg"],
                "translation_limit_m": translation_limit,
                "rotation_limit_deg": rotation_limit,
            },
        )
        return {"profile": profile, "result": result}

    def _profile_reference(self, kind, id_key, revision_key, station, verified=True):
        profile_id = station.get(id_key)
        revision = station.get(revision_key)
        if not profile_id or not revision:
            raise Rejected("COMMISSIONING_PROFILE_REQUIRED", 422)
        profile = self.database.profile(kind, profile_id, revision)
        if verified and profile.get("status") != "verified":
            raise Rejected("COMMISSIONING_PROFILE_NOT_VERIFIED", 422)
        return profile

    def _capture_commissioning_pose(self, payload, actor):
        self._idle()
        station = self.workstation()
        controller = station.get("controller") or {}
        value = dict(payload)
        if not value.get("positions_deg"):
            telemetry = self.controller_joint_state or {}
            value["positions_deg"] = telemetry.get("controller_positions_deg")
            value["controller_pose_raw"] = telemetry.get("controller_pose_raw")
            value["source"] = "controller_telemetry"
        value.setdefault(
            "capture_context",
            {
                "tool": "null_tool",
                "tool_tcp_mm_deg": [0.0] * 6,
                "coordinate_system": "World",
            },
        )
        try:
            observation = pose_observation(
                value, controller.get("robot_id") or "ESTUN-ER7"
            )
        except CommissioningError as error:
            raise Rejected(error.code, 422) from error
        observations = self.database.setting("commissioning_pose_observations", [])
        observations = [item for item in observations if item.get("id") != observation["id"]]
        observations.append(observation)
        self.database.set_setting("commissioning_pose_observations", observations)
        self.database.event(
            "CommissioningPoseCaptured",
            {"id": observation["id"], "label": observation["label"]},
            actor,
        )
        return {"observation": observation, "observations": observations}

    def _validate_commissioning_binding(self, payload, actor):
        self._idle()
        station = self.workstation()
        model_id = station.get("robot_model_id")
        model_version = station.get("robot_model_version")
        if not model_id or not model_version:
            raise Rejected("ROBOT_MODEL_REVISION_REQUIRED", 422)
        raw_observations = payload.get("observations") or self.database.setting(
            "commissioning_pose_observations", []
        )
        controller = station.get("controller") or {}
        try:
            observations = [
                pose_observation(value, controller.get("robot_id") or "ESTUN-ER7")
                for value in raw_observations
            ]
            model = self.robot_models.get(model_id, model_version)
            report = validate_estun_binding(
                self.robot_models.root / model_id / model_version,
                model["manifest"],
                observations,
                position_tolerance_m=0.002,
                orientation_tolerance_rad=math.radians(0.1),
                expected_signs=[-1] * len(model["manifest"]["joints"]),
            )
        except (CommissioningError, RobotModelError) as error:
            raise Rejected(getattr(error, "code", "BINDING_VALIDATION_FAILED"), 422) from error
        self.database.set_setting("commissioning_binding_validation", report)
        self.database.set_setting("commissioning_pose_observations", observations)
        self.database.event(
            "ControllerBindingValidated",
            {
                "status": report["status"],
                "model_id": model_id,
                "model_version": model_version,
                "position_error_m": report["independent_result"]["position_error_m"],
                "orientation_error_rad": report["independent_result"]["orientation_error_rad"],
            },
            actor,
        )
        return report

    def _complete_commissioning(self, p, actor):
        self._idle()
        station = self.workstation()
        if station.get("adapter") != "estun_socket":
            raise Rejected("ESTUN_WORKSTATION_REQUIRED", 422)
        if not station.get("robot_model_id") or not station.get("robot_model_version"):
            raise Rejected("ROBOT_MODEL_REVISION_REQUIRED", 422)
        try:
            robot_model = self.robot_models.get(
                station["robot_model_id"], station["robot_model_version"]
            )
        except RobotModelError as error:
            raise Rejected(error.code, 422) from error
        if robot_model.get("status") != "validated":
            raise Rejected("ROBOT_MODEL_NOT_VALIDATED", 422)
        if station.get("controller_binding") != "estun_socket":
            raise Rejected("ESTUN_BINDING_REQUIRED", 422)
        binding_validation = self.database.setting("commissioning_binding_validation")
        if (
            not binding_validation
            or binding_validation.get("status") != "validated"
            or binding_validation.get("model_id") != station.get("robot_model_id")
            or binding_validation.get("model_version") != station.get("robot_model_version")
        ):
            raise Rejected("ESTUN_BINDING_VALIDATION_REQUIRED", 422)
        required = (
            "joint_directions_checked",
            "joint_units_checked",
            "tcp_checked",
            "limits_checked",
            "skills_checked",
            "io_checked",
            "dry_run_passed",
        )
        if any(p.get(key) is not True for key in required):
            raise Rejected("COMMISSIONING_CHECKLIST_INCOMPLETE", 422)
        status = self._controller_status()
        if not status["connected"] or not status["telemetry_available"]:
            raise Rejected("CONTROLLER_TELEMETRY_REQUIRED")
        if (self.controller_joint_state or {}).get("controller_state") != "ready":
            raise Rejected("CONTROLLER_NOT_READY")
        if (self.controller_joint_state or {}).get("mode") != "automatic":
            raise Rejected("CONTROLLER_AUTOMATIC_MODE_REQUIRED")
        if (self.controller_joint_state or {}).get("alarms"):
            raise Rejected("CONTROLLER_ALARM_ACTIVE")
        tool = self._profile_reference(
            "tools", "tool_profile_id", "tool_profile_revision", station
        )
        calibration = self._profile_reference(
            "calibrations",
            "calibration_profile_id",
            "calibration_profile_revision",
            station,
        )
        cell = self._profile_reference(
            "cells", "cell_profile_id", "cell_profile_revision", station
        )
        simulation = self.database.setting("last_simulation")
        if not simulation or not simulation.get("passed"):
            raise Rejected("SIMULATION_VALIDATION_REQUIRED")
        simulation_station = simulation.get("workstation") or {}
        if (
            simulation_station.get("id"),
            simulation_station.get("revision"),
        ) != (station["id"], station["revision"]):
            raise Rejected("SIMULATION_WORKSTATION_CHANGED")
        skill_acceptance = self.database.setting("commissioning_skill_acceptance", {})
        accepted_skills = {
            name
            for name, evidence in skill_acceptance.items()
            if evidence.get("state") == "completed"
            and evidence.get("workstation_id") == station["id"]
            and evidence.get("workstation_revision") == station["revision"]
        }
        # set_speeds is a setting, not a skill to be accepted.
        required_skills = set(SKILLS) - {"set_speeds", "set_limits"}
        if not required_skills.issubset(accepted_skills):
            raise Rejected("COMMISSIONING_SKILLS_NOT_ACCEPTED", 422)
        value = {
            "id": str(uuid4()),
            "name": f"{station['name']} commissioning",
            "revision": 1,
            "status": "verified",
            "physical_verified": True,
            "workstation_id": station["id"],
            "workstation_revision": station["revision"],
            "robot_model_id": station.get("robot_model_id"),
            "robot_model_version": station.get("robot_model_version"),
            "tool_profile": {"id": tool["id"], "revision": tool["revision"]},
            "calibration_profile": {
                "id": calibration["id"],
                "revision": calibration["revision"],
            },
            "cell_profile": {"id": cell["id"], "revision": cell["revision"]},
            "controller": station["controller"],
            "binding_validation": binding_validation,
            "skill_acceptance": {
                name: skill_acceptance[name] for name in sorted(required_skills)
            },
            "checklist": {key: True for key in required},
            "completed_ns": time.time_ns(),
            "actor": actor,
        }
        self.database.save_profile("commissionings", value)
        self.database.event(
            "CommissioningCompleted",
            {"id": value["id"], "workstation_revision": station["revision"]},
            actor,
        )
        return value

    def _pick_depth_m(self, station):
        """How far below the measured top of the part the grasp goes."""
        try:
            tool = self._profile_reference(
                "tools", "tool_profile_id", "tool_profile_revision", station, verified=False
            )
        except (Rejected, ValueError):
            tool = {}
        return float(tool.get("pick_depth_mm", 3.0)) / 1000.0

    def _test_commissioning_skill(self, payload, actor):
        self._idle()
        skill = str(payload.get("skill") or "")
        taught_poses = {"safe_home", "inspect_a", "inspect_b", "move_above_b"}
        if skill not in SKILLS or skill in ("set_speeds", "set_limits"):
            raise Rejected("ESTUN_SKILL_NOT_ALLOWED", 422)
        if payload.get("confirmed") is not True:
            raise Rejected("COMMISSIONING_CONFIRMATION_REQUIRED", 422)
        parameters = payload.get("params") or {}
        if not isinstance(parameters, dict):
            raise Rejected("INVALID_REQUEST", 422)
        if skill in taught_poses:
            if parameters or not self._commissioning_skill_authorized(skill, parameters):
                raise Rejected("ESTUN_TAUGHT_POSE_UNAVAILABLE", 409)
        elif skill in {"approach_pick", "pick", "retreat", "drop"}:
            if skill == "approach_pick" and set(parameters) <= {"approach_m"}:
                # No pick point typed in: take it from the last part preview,
                # so the operator does not copy coordinates by hand.
                station = self.workstation()
                preview = self.database.setting("last_physical_preview") or {}
                if (
                    preview.get("workstation_id") != station["id"]
                    or preview.get("workstation_revision") != station["revision"]
                ):
                    raise Rejected("PHYSICAL_PREVIEW_REQUIRED", 409)
                if time.time_ns() - preview.get("created_ns", 0) > 300_000_000_000:
                    raise Rejected("PHYSICAL_PREVIEW_STALE", 409)
                parameters = {
                    "position_base_m": preview["position_base_m"],
                    "orientation_xyzw": [0.0, 0.0, 0.0, 1.0],
                    "approach_m": parameters.get("approach_m", 0.1),
                    "grasp_offset_m": [0.0, 0.0, 0.0],
                    "candidate_id": preview["candidate_id"],
                }
                parameters = lower_pick_point(parameters, self._pick_depth_m(station))
            # Pick skills are accepted one at a time, like the taught poses:
            # a fresh command channel that advertises them and the operator's
            # explicit confirmation of this single request.
            if not self._commissioning_skill_authorized(skill, parameters):
                raise Rejected("ESTUN_PICK_SKILL_UNAVAILABLE", 409)
        elif skill not in ("hold", "stop"):
            blockers = self._commissioning_prerequisite_blockers()
            if blockers:
                raise Rejected(blockers[0], 409)
        command_id = str(payload.get("command_id") or uuid4())
        try:
            if skill not in ("hold", "stop"):
                self._send_speeds()
                self._send_tool()
                self._send_limits()
            result = self.robot_link.dispatch(
                skill,
                parameters,
                timeout=number(payload.get("timeout_s", 120 if skill in taught_poses else 45), 1, 120),
                command_id=command_id,
                commissioning=True,
            )
        except RobotLinkError as error:
            raise Rejected(error.code, 409) from error
        self._note_skill_completed(skill)
        station = self.workstation()
        evidence = {
            "skill": skill,
            "command_id": command_id,
            "state": result.get("state"),
            "controller_state": result.get("controller_state"),
            "workstation_id": station["id"],
            "workstation_revision": station["revision"],
            "completed_ns": time.time_ns(),
            "actor": actor,
            "acceptance_scope": "operator_confirmed_taught_pose" if skill in taught_poses else "commissioning_skill",
        }
        acceptance = self.database.setting("commissioning_skill_acceptance", {})
        acceptance[skill] = evidence
        self.database.set_setting("commissioning_skill_acceptance", acceptance)
        self.database.event("CommissioningSkillAccepted", evidence, actor)
        return evidence

    def _preview_physical_part(self, payload):
        station = self.workstation()
        if station.get("adapter") != "estun_socket":
            raise Rejected("ESTUN_WORKSTATION_REQUIRED", 422)
        telemetry = self.controller_joint_state or {}
        received_ns = telemetry.get("received_time_ns")
        if (
            type(received_ns) is not int
            or time.time_ns() - received_ns > 3_000_000_000
        ):
            raise Rejected("CONTROLLER_TELEMETRY_REQUIRED", 409)
        obj = self.database.profile("objects", payload["object_id"])
        cell = self.database.profile("cells", payload["cell_profile_id"])
        if obj.get("status") != "verified" or cell.get("status") != "verified":
            raise Rejected("PROFILE_NOT_VERIFIED", 409)
        actual = telemetry.get("positions") or []
        target = cell["inspect_a"]["joint_positions"]
        if len(actual) != len(target) or any(
            abs(a - b) > math.radians(1) for a, b in zip(actual, target)
        ):
            raise Rejected("INSPECT_A_POSE_REQUIRED", 409)
        bin_choice = None
        if payload.get("method") == "bin_picking":
            # Checked before the capture; the other methods are unchanged.
            tool = self.database.profile("tools", station.get("tool_profile_id") or "")
            bin_choice = self._bin_choice(payload, tool)
        detect = self._detector_for(payload.get("method"), bin_choice)
        asset = self._capture_physical("preview_inspect_a")
        detection = detect(asset, cell["inspect_a"])
        if detection.get("uncertain"):
            # One capture can be spoiled by depth noise; look once more before
            # refusing. Both captures stay in the audit.
            self.database.event(
                "PhysicalDetectionRetried",
                {
                    "asset_id": asset["asset_id"],
                    "unassigned_foreground_pixels": detection.get("unassigned_foreground_pixels"),
                },
            )
            asset = self._capture_physical("preview_inspect_a")
            detection = detect(asset, cell["inspect_a"])
        if detection.get("uncertain"):
            raise Rejected("PHYSICAL_DETECTION_UNCERTAIN", 409)
        method = self._recognition_method(payload, obj)
        vision = self._vision_choice(payload) if method == "vision_process" else None
        classification = self._classify_for_part(cell, method, vision)(
            asset, detection["candidates"], obj
        )
        if not classification["matches"]:
            self.database.event(
                "PhysicalPreviewNotMatched",
                {
                    "asset_id": asset["asset_id"],
                    "object_id": obj["id"],
                    "object_revision": obj["revision"],
                    # Plain JSON values only; the matcher may hand over numpy numbers.
                    **json.loads(json.dumps(
                        {
                            "candidates": classification.get("candidates"),
                            "references": classification.get("references"),
                            "method": classification.get("method", "classic"),
                            "detections": classification.get("detections"),
                        },
                        default=str,
                    )),
                },
            )
            # The refusal rolls the command's transaction back; the numbers
            # that explain it must survive, so they are committed first.
            self.db.commit()
            judged = [
                entry for entry in classification.get("candidates") or []
                if not entry.get("clipped")
            ]
            if classification.get("method") == "bin_picking":
                # The reject counts are in the BinPickingDetected event.
                raise Rejected(
                    "BIN_SOURCE_EMPTY" if detection.get("empty_confirmed") else "BIN_NO_GRIP_SPOT",
                    409,
                )
            if classification.get("method") == "vision_process":
                detections = classification.get("detections") or []
                raise Rejected(
                    "VISION_PART_NOT_FOUND"
                    if not detections
                    # T-110: confirmed by depth, but depth has no reading at
                    # the grip point, so its height is unknown.
                    else "VISION_GRIP_HEIGHT_UNMEASURED"
                    if any(d.get("verdict") == "grip_height_unmeasured" for d in detections)
                    else "VISION_DETECTION_NOT_CONFIRMED_BY_DEPTH",
                    409,
                )
            if classification.get("method") == "ai_vision":
                # The size and appearance tests are the classic method's; for
                # a part with a model the answer is what the model found.
                detections = classification.get("detections") or []
                raise Rejected(
                    "AI_PART_NOT_DETECTED"
                    if not any(d.get("verdict") not in ("low_score",) for d in detections)
                    else "AI_DETECTION_NOT_CONFIRMED_BY_DEPTH",
                    409,
                )
            raise Rejected(
                "PHYSICAL_RECOGNITION_UNCERTAIN"
                if classification["uncertain_count"]
                # Parts cut by the edge of the detection region are never
                # matched; say so instead of "not found".
                else "PARTS_CUT_BY_DETECTION_REGION"
                if classification.get("clipped_count")
                and not classification.get("unmatched_count")
                # Say which test the candidates failed: none of them had the
                # taught size, or some had it but did not look like the samples.
                else "LEARNED_PART_SIZE_MISMATCH"
                if judged and not any(entry.get("size_ok") for entry in judged)
                else "LEARNED_PART_APPEARANCE_MISMATCH"
                if any(entry.get("size_ok") for entry in judged)
                else "LEARNED_PART_NOT_FOUND",
                409,
            )
        candidate = classification["matches"][0]
        preview = {
            "id": str(uuid4()),
            "created_ns": time.time_ns(),
            "asset_id": asset["asset_id"],
            "image_width": asset["capture"]["color"]["width"],
            "image_height": asset["capture"]["color"]["height"],
            "object_id": obj["id"],
            "object_revision": obj["revision"],
            "object_name": obj["name"],
            "cell_profile_id": cell["id"],
            "cell_profile_revision": cell["revision"],
            "workstation_id": station["id"],
            "workstation_revision": station["revision"],
            "candidate_id": candidate["candidate_id"],
            "bbox_px": candidate["bbox_px"],
            "position_base_m": candidate["position_base_m"],
            "confidence": candidate["confidence"],
            "match_score": candidate["match_score"],
            "candidate_count": len(detection["candidates"]),
            "drop_skill": "move_above_b",
            "light_check": asset.get("light_check"),
            "method": classification.get("method", "classic"),
            "depth_position_base_m": candidate.get("depth_position_base_m"),
        }
        self.database.set_setting("last_physical_preview", preview)
        self.database.event("PhysicalPartPreviewed", preview)
        return preview

    NON_BLOCKING_RUN_ENDS = frozenset({
        # Checked before the first motion of a run (plan point 7).
        "CONTROLLER_TOOL_MISMATCH",
        # The markers are checked before any pick of a capture (plan point 6).
        "FIDUCIALS_NOT_FOUND",
        "FIDUCIALS_INCONSISTENT",
        "FIDUCIAL_CORRECTION_TOO_LARGE",
        "MARKER_DETECTION_FAILED",
        "ESTUN_PICK_TARGET_OUT_OF_RANGE",
        "INSPECT_POSE_CHANGED",
        "LIGHT_CONDITIONS_CHANGED",
        "PHYSICAL_DETECTION_UNCERTAIN",
        "PHYSICAL_RECOGNITION_UNCERTAIN",
        "PHYSICAL_PICK_NOT_EFFECTIVE",
        "PHYSICAL_TARGET_COUNT_UNMET",
        "PHYSICAL_VACUUM_FOOTPRINT_TOO_SMALL",
        "STOP_REQUESTED",
    })

    OPERATOR_CONFIRMATIONS = ("automatic_mode", "no_alarm", "tool_active", "workspace_clear")

    def _start_operator_confirmed_job(self, p, actor):
        """Start MoveAll on the confirmation of the operator instead of controller status.

        Decided by the user on 2026-10-08 as the first stage of automatic
        operation: the program on the controller does not report state, mode,
        alarm or tool, so the operator confirms them before every run. The
        commissioning record, the simulation validation and the destination
        check are not used on this path; the job snapshot says so.
        """
        laser_options = validate_run_options(p, verify_transfer=False)
        confirmation = p.get("operator_confirmation")
        if not isinstance(confirmation, dict) or any(
            confirmation.get(key) is not True for key in self.OPERATOR_CONFIRMATIONS
        ):
            raise Rejected("OPERATOR_CONFIRMATION_REQUIRED", 422)
        if not self._link_ready_for_operator_run():
            raise Rejected("ESTUN_COMMAND_CHANNEL_UNAVAILABLE", 409)
        target_count = p.get("count", "all")
        if target_count != "all" and (type(target_count) is not int or target_count < 1):
            raise Rejected("INVALID_COUNT", 422)
        station = self.workstation()
        obj = self.database.profile("objects", p["object_id"])
        cell = self.database.profile("cells", p["cell_profile_id"])
        tool = self.database.profile("tools", station.get("tool_profile_id") or "")
        if any(value.get("status") != "verified" for value in (obj, cell, tool)):
            raise Rejected("PROFILE_NOT_VERIFIED", 409)
        method = self._recognition_method(p, obj)
        vision = self._vision_choice(p) if method == "vision_process" else None
        bin_choice = self._bin_choice(p, tool) if method == "bin_picking" else None
        # A part previewed before the run, as an approved proposal of the
        # assistant asks for it (2026-10-30): the run picks that candidate.
        selected_position = None
        if p.get("preview_id") is not None:
            preview = self.database.setting("last_physical_preview") or {}
            if (
                preview.get("id") != p["preview_id"]
                or preview.get("object_id") != obj["id"]
                or preview.get("object_revision") != obj["revision"]
                or preview.get("cell_profile_id") != cell["id"]
                or preview.get("cell_profile_revision") != cell["revision"]
                or preview.get("workstation_id") != station["id"]
                or preview.get("workstation_revision") != station["revision"]
                or time.time_ns() - preview.get("created_ns", 0) > 300_000_000_000
            ):
                raise Rejected("PHYSICAL_PREVIEW_STALE", 409)
            if target_count != 1:
                raise Rejected("INVALID_COUNT", 422)
            selected_position = preview["position_base_m"]
        production = None
        if p.get("mode", "once") not in ("once", "production"):
            raise Rejected("RUN_MODE_INVALID", 422)
        if p.get("mode") == "production":
            # The robot waits at inspect_a and looks again every poll_s seconds
            # until the operator finishes or stops (plan point 2).
            if target_count != "all":
                raise Rejected("INVALID_COUNT", 422)
            low, high = PRODUCTION_POLL_LIMITS_S
            production = {"poll_s": number(p.get("poll_s", PRODUCTION_POLL_S), low, high)}
        calibration = self.database.profile(
            "calibrations", cell["calibration_profile_id"], cell["calibration_profile_revision"]
        )
        drop_points = self._drop_points_for_run()
        speeds = self.database.setting("motion_speeds")
        if (
            not speeds
            or set(speeds) != set(self.MOTION_SPEED_LIMITS)
            or "speeds_v1" not in self._link_features()
        ):
            speeds = None
        manipulation = {
            "id": None,
            "name": "operator-confirmed vertical pick",
            "orientation_xyzw": [0.0, 0.0, 0.0, 1.0],
            "approach_m": number(p.get("approach_m", 0.1), 0.02, 0.3),
            "grasp_m": [0.0, 0.0, 0.0],
        }
        authorization = {
            "kind": "operator_confirmed",
            "confirmed": {key: True for key in self.OPERATOR_CONFIRMATIONS},
            "actor": actor,
            "time_ns": time.time_ns(),
            "method": method,
            "vision_process": vision,
            **({"bin_picking": bin_choice} if bin_choice else {}),
            "mode": "production" if production else "once",
            "production": production,
            "proposal_id": p.get("approved_proposal_id"),
            "not_checked": [
                "controller_state", "controller_mode", "controller_alarm",
                "controller_tool_readback", "commissioning_record",
                "simulation_validation", "transfer_verification",
            ],
        }
        run_id = str(uuid4())
        snapshot = {
            "mode": "physical",
            "object": obj,
            "manipulation": manipulation,
            "workstation": station,
            "tool": tool,
            "calibration": calibration,
            "cell": cell,
            "commissioning": None,
            "authorization": authorization,
            "verify_transfer": False,
            "drop_points": drop_points,
            "speeds": speeds,
            "count": target_count,
            "selected_position_base_m": selected_position,
            "method": method,
            "vision_process": vision,
            **({"bin_picking": bin_choice} if bin_choice else {}),
            "production": production,
            "drop_rotation": "drop_yaw_v1" in self._link_features(),
            "tool_number": self._tool_number(),
            **laser_options,
            **self._laser_check_snapshot(laser_options),
        }
        self.db.execute(
            "INSERT INTO jobs VALUES(?, 'running',?,?,NULL)",
            (run_id, json.dumps(snapshot), time.time()),
        )
        self.database.event(
            "PhysicalRunAuthorizedByOperator", {"job_id": run_id, **authorization}, actor
        )
        self.active = {
            "id": run_id,
            "phase": "physical_starting",
            "pause": False,
            "stop": False,
            "shutdown": False,
            "verified": 0,
            "scene": None,
            "mode": "physical",
            "authorization": "operator_confirmed",
            "method": method,
            "production": (
                {"poll_s": production["poll_s"], "waiting": None, "finish_requested": False}
                if production else None
            ),
        }
        self.job_thread = threading.Thread(
            target=self._run_physical_job, args=(run_id, snapshot), daemon=True
        )
        self.job_thread.start()
        self.database.set_setting("last_physical_preview", None)
        return {"job_id": run_id, "mode": "physical", "authorization": "operator_confirmed"}

    def _start_physical_job(self, p, actor=None):
        laser_options = validate_run_options(p, verify_transfer=p.get("operator_confirmation") is None)
        if self.database.setting("maintenance", False):
            raise Rejected("MAINTENANCE_MODE")
        if p.get("operator_confirmation") is not None:
            return self._start_operator_confirmed_job(p, actor)
        if not self.physical_ready():
            raise Rejected("PHYSICAL_WORKSTATION_NOT_READY")
        target_count = p.get("count", "all")
        if target_count != "all" and (
            type(target_count) is not int or target_count < 1
        ):
            raise Rejected("INVALID_COUNT", 422)
        station = self.workstation()
        obj = self.database.profile("objects", p["object_id"])
        manipulation = self.database.profile("manipulations", p["manipulation_id"])
        preview = None
        if p.get("preview_id") is not None:
            preview = self.database.setting("last_physical_preview") or {}
            if (
                preview.get("id") != p["preview_id"]
                or preview.get("object_id") != obj["id"]
                or preview.get("object_revision") != obj["revision"]
                or preview.get("cell_profile_id") != station.get("cell_profile_id")
                or preview.get("cell_profile_revision") != station.get("cell_profile_revision")
                or preview.get("workstation_id") != station["id"]
                or preview.get("workstation_revision") != station["revision"]
                or time.time_ns() - preview.get("created_ns", 0) > 300_000_000_000
            ):
                raise Rejected("PHYSICAL_PREVIEW_STALE", 409)
        elif p.get("count") == 1:
            raise Rejected("PHYSICAL_PREVIEW_REQUIRED", 409)
        if obj.get("status") != "verified" or manipulation.get("status") != "verified":
            raise Rejected("PROFILE_NOT_VERIFIED")
        if (manipulation["object_id"], manipulation["object_revision"]) != (
            obj["id"],
            obj["revision"],
        ):
            raise Rejected("OBJECT_PROFILE_CHANGED")
        if (manipulation["workstation_id"], manipulation["workstation_revision"]) != (
            station["id"],
            station["revision"],
        ):
            raise Rejected("WORKSTATION_CHANGED")
        tool = self._profile_reference(
            "tools", "tool_profile_id", "tool_profile_revision", station
        )
        calibration = self._profile_reference(
            "calibrations",
            "calibration_profile_id",
            "calibration_profile_revision",
            station,
        )
        cell = self._profile_reference(
            "cells", "cell_profile_id", "cell_profile_revision", station
        )
        commissioning = self._commissioning()
        run_id = str(uuid4())
        snapshot = {
            "mode": "physical",
            "object": obj,
            "manipulation": manipulation,
            "workstation": station,
            "tool": tool,
            "calibration": calibration,
            "cell": cell,
            "commissioning": commissioning,
            "count": target_count,
            "selected_position_base_m": (preview or {}).get("position_base_m"),
            **laser_options,
            **self._laser_check_snapshot(laser_options),
        }
        self.db.execute(
            "INSERT INTO jobs VALUES(?, 'running',?,?,NULL)",
            (run_id, json.dumps(snapshot), time.time()),
        )
        self.active = {
            "id": run_id,
            "phase": "physical_starting",
            "pause": False,
            "stop": False,
            "shutdown": False,
            "verified": 0,
            "scene": None,
            "mode": "physical",
        }
        self.job_thread = threading.Thread(
            target=self._run_physical_job, args=(run_id, snapshot), daemon=True
        )
        self.job_thread.start()
        if preview:
            self.database.set_setting("last_physical_preview", None)
        return {"job_id": run_id, "mode": "physical"}

    def _physical_event(self, kind, payload):
        with self.lock, self.db:
            if kind == "PhysicalSkillCompleted":
                self._note_skill_completed(payload["skill"])
            elif kind == "PhysicalSkillRequested":
                self.last_taught_pose = None
            if self.active:
                if kind == "PhysicalSkillRequested":
                    self.active["phase"] = payload["skill"]
                elif kind == "PhysicalRunPaused":
                    self.active["phase"] = "paused"
                elif kind == "PhysicalPartTransferred":
                    self.active["verified"] = payload["transferred"]
                production = self.active.get("production")
                if production is not None:
                    if kind == "PhysicalProductionWaiting":
                        production["waiting"] = payload["reason"]
                        production["waiting_since_ns"] = production.get("waiting_since_ns") or time.time_ns()
                        production["looks"] = production.get("looks", 0) + 1
                    elif kind == "PhysicalPartTransferred":
                        production["waiting"] = None
                        production["waiting_since_ns"] = None
                        production["last_part_ns"] = time.time_ns()
            self.database.event(kind, payload)

    def camera_profile(self):
        """The camera profile attached to the active workstation, or None."""
        station = self.workstation()
        if not station.get("camera_profile_id"):
            return None
        try:
            return self.database.profile(
                "cameras", station["camera_profile_id"], station.get("camera_profile_revision")
            )
        except ValueError:
            return None

    def _acknowledge_unknown_outcome(self, p, actor):
        """The operator has checked the robot after a motion of unknown outcome.

        The link refuses further motion until then. The acknowledgement does
        not say how the motion ended and never repeats it; it only records who
        released the gate and what the operator confirmed.
        """
        self._idle()
        if p.get("robot_checked") is not True:
            raise Rejected("OPERATOR_CONFIRMATION_REQUIRED", 422)
        try:
            entries = self.robot_link.acknowledge_unknown_outcome()
        except RobotLinkError as error:
            raise Rejected(error.code, 409) from error
        self.last_taught_pose = None
        self.database.event(
            "UnknownOutcomeAcknowledgedByOperator",
            {"entries": entries, "robot_checked": True},
            actor,
        )
        return {"acknowledged": len(entries), "entries": entries}

    def _link_features(self):
        channel = self.robot_link.status().get("channels", {}).get("command", {})
        return channel.get("features", []) if channel.get("connected") else []

    def _send_speeds(self):
        """Send the stored speeds when the controller program takes them.

        Sent before every motion started from here, so the controller never
        runs on speeds it merely remembers. Returns what was sent, or None.
        """
        speeds = self.database.setting("motion_speeds")
        if (
            not speeds
            or set(speeds) != set(self.MOTION_SPEED_LIMITS)
            or "speeds_v1" not in self._link_features()
        ):
            return None
        self.robot_link.dispatch("set_speeds", dict(speeds), timeout=10)
        return speeds

    def _load_safety_area(self):
        """Make the stored safety area the one every limit check reads.

        Nothing stored means the default, which equals the limits used before
        the safety area existed.  A stored value that no longer validates is
        not used: the default applies and the audit says so.
        """
        stored = self.database.setting("safety_area")
        area = DEFAULT_SAFETY_AREA
        if stored is not None:
            try:
                area = validate_safety_area(stored)
            except SafetyAreaError:
                with self.db:
                    self.database.event("SafetyAreaStoredInvalid", {"stored": stored})
        set_active_safety_area(area)

    def _send_limits(self):
        """Send the safety area when the controller program takes it.

        Sent with the speeds and the tool before every motion started from
        here and after every connect. Returns the box sent, or None when the
        program has no safety_area_v1 and keeps its fixed limits.
        """
        if "safety_area_v1" not in self._link_features():
            return None
        area = area_to_dict(active_safety_area())
        self.robot_link.dispatch("set_limits", area, timeout=10)
        self.safety_area_sent = area
        return area

    def _safety_area_controller_state(self):
        if not self.robot_link.status().get("channels", {}).get("command", {}).get("connected"):
            return "not_connected"
        if "safety_area_v1" not in self._link_features():
            return "unsupported"
        if self.safety_area_sent == area_to_dict(active_safety_area()):
            return "applied"
        return "pending"

    def _save_safety_area(self, p, actor):
        self._idle()
        try:
            area = validate_safety_area(
                {key: p.get(key) for key in ("x_mm", "y_mm", "z_mm")}
            )
        except SafetyAreaError as error:
            raise Rejected(error.code, 422) from error
        values = area_to_dict(area)
        self.database.set_setting("safety_area", values)
        set_active_safety_area(area)
        self.database.event("SafetyAreaSaved", values, actor)
        try:
            applied = self._send_limits() is not None
        except RobotLinkError as error:
            raise Rejected(error.code, 409) from error
        return {**values, "applied": applied}

    def _tool_number(self):
        """The controller tool id of the active workstation's tool, or None.

        Plan point 7 (2026-10-26): the program selects the TOOL variable whose
        `id` field equals this number. None when the program does not offer
        tool selection.
        """
        if "tool_select_v1" not in self._link_features():
            return None
        station = self.workstation()
        try:
            tool = self.database.profile("tools", station.get("tool_profile_id") or "")
        except ValueError as error:
            raise Rejected("TOOL_PROFILE_REQUIRED", 409) from error
        number = tool.get("controller_tool_id")
        # The controller's own tool id (the `id` field of its TOOL variable,
        # for example 3 for TOOLplan2), chosen by the user on 2026-10-26.
        if type(number) is not int or not 1 <= number <= 255:
            raise Rejected("CONTROLLER_TOOL_SLOT_INVALID", 409)
        return number

    def _send_tool(self):
        """Select the tool on the controller; returns the number sent, or None."""
        number = self._tool_number()
        if number is None:
            return None
        self.robot_link.dispatch("set_tool", {"number": number}, timeout=10)
        return number

    def _confirm_tool(self, number, wait_s=3.0):
        """Wait for STATUS to report the selected tool; called without the lock."""
        deadline = time.monotonic() + wait_s
        while time.monotonic() < deadline:
            state = self.controller_joint_state or {}
            if state.get("active_tool_id") == number:
                return True
            time.sleep(0.1)
        return False

    # Travel speed in percent, vertical speed in mm/s, global speed in percent;
    # the lowest allowed value of each is 5.
    MOTION_SPEED_LIMITS = {"joint_percent": 100, "linear_mm_s": 400, "override_percent": 100}

    def _save_speeds(self, p, actor):
        self._idle()
        values = {}
        for key, highest in self.MOTION_SPEED_LIMITS.items():
            value = p.get(key)
            if type(value) is not int or not 5 <= value <= highest:
                raise Rejected("MOTION_SPEED_INVALID", 422)
            values[key] = value
        self.database.set_setting("motion_speeds", values)
        self.database.event("MotionSpeedsSaved", values, actor)
        try:
            applied = self._send_speeds() is not None
        except RobotLinkError as error:
            raise Rejected(error.code, 409) from error
        return {**values, "applied": applied}

    def _save_destination(self, p, actor):
        """Where parts are released: the taught spot, a grid, or points taught by camera."""
        self._idle()
        mode = p.get("mode")
        if mode not in ("fixed", "grid", "taught"):
            raise Rejected("DESTINATION_MODE_INVALID", 422)
        def yaw(raw):
            # Where the long side of the part points at release, about base +Z
            # (plan point 3); None leaves the part as it was picked.
            return None if raw is None or raw == "" else number(raw, -180.0, 180.0)

        value = {
            "mode": mode,
            "release_height_m": number(p.get("release_height_m", 0.03), 0.0, 0.3),
            "approach_m": number(p.get("approach_m", 0.1), 0.02, 0.3),
            "grid": None,
            "grid_yaw_deg": yaw(p.get("grid_yaw_deg")),
            "points": [],
        }
        if p.get("grid") is not None:
            grid = PalletGrid(**p["grid"])
            try:
                grid.validate()
            except (TypeError, ValueError) as error:
                raise Rejected("DESTINATION_GRID_INVALID", 422) from error
            if grid.capacity > 100:
                raise Rejected("GRID_TOO_LARGE", 422)
            value["grid"] = asdict(grid)
        points = p.get("points") or []
        if not isinstance(points, list) or len(points) > 100:
            raise Rejected("DESTINATION_POINTS_INVALID", 422)
        for index, point in enumerate(points):
            if not isinstance(point, dict):
                raise Rejected("DESTINATION_POINTS_INVALID", 422)
            value["points"].append({
                "id": str(point.get("id") or uuid4()),
                "label": str(point.get("label") or f"{index + 1}")[:40],
                "position_base_m": vector(point.get("position_base_m"), 3, -5.0, 5.0),
                "enabled": point.get("enabled") is not False,
                "pixel_px": point.get("pixel_px"),
                "asset_id": point.get("asset_id"),
                "yaw_deg": yaw(point.get("yaw_deg")),
            })
        if mode == "grid" and value["grid"] is None:
            raise Rejected("DESTINATION_GRID_INVALID", 422)
        self.database.set_setting("destination_points", value)
        self.database.event(
            "DestinationPointsSaved",
            {"mode": mode, "points": len(value["points"]), "grid": value["grid"]},
            actor,
        )
        return value

    def _drop_points_for_run(self):
        """The release points of a run in order, or None for the taught spot.

        Each is the surface point raised by the release height, which is where
        the part is let go.
        """
        destination = self.database.setting("destination_points") or {}
        mode = destination.get("mode", "fixed")
        if mode == "fixed":
            return None
        if mode == "grid":
            grid = PalletGrid(**destination["grid"])
            surfaces = [list(grid.position(slot)) for slot in range(grid.capacity)]
            yaws = [destination.get("grid_yaw_deg")] * len(surfaces)
        else:
            enabled = [
                point
                for point in destination.get("points", [])
                if point.get("enabled") is not False
            ]
            surfaces = [point["position_base_m"] for point in enabled]
            yaws = [point.get("yaw_deg") for point in enabled]
        if not surfaces:
            raise Rejected("DESTINATION_POINTS_REQUIRED", 409)
        if "drop_point_v1" not in self._link_features():
            # Say so instead of quietly dropping everything at the taught spot.
            raise Rejected("ESTUN_DROP_POINT_UNSUPPORTED", 409)
        release = float(destination.get("release_height_m", 0.03))
        return [
            {
                "position_base_m": [x, y, z + release],
                "approach_m": float(destination.get("approach_m", 0.1)),
                **({"yaw_deg": float(target)} if target is not None else {}),
            }
            for (x, y, z), target in zip(surfaces, yaws)
        ]

    def _destination_point_from_pixel(self, p):
        """A drop point from a pixel of an image taken at inspect_b."""
        cell = self.database.profile("cells", p["cell_profile_id"])
        if cell.get("status") != "verified":
            raise Rejected("PROFILE_NOT_VERIFIED", 409)
        telemetry = self.controller_joint_state or {}
        actual = telemetry.get("positions") or []
        target = cell["inspect_b"]["joint_positions"]
        if (
            time.time_ns() - telemetry.get("received_time_ns", 0) > 3_000_000_000
            or len(actual) != len(target)
            or any(abs(a - b) > math.radians(1) for a, b in zip(actual, target))
        ):
            # The camera pose is that of inspect_b; elsewhere the point is wrong.
            raise Rejected("INSPECT_B_POSE_REQUIRED", 409)
        bundle = self.asset_path(p["asset_id"]).with_suffix(".rgbd")
        if not bundle.is_dir():
            raise Rejected("DEPTH_NOT_AVAILABLE", 404)
        try:
            return point_from_pixel(
                bundle, {"camera_to_base": cell["inspect_b"]["camera_to_base"]}, p.get("pixel")
            )
        except RgbdError as error:
            raise Rejected(error.code, 422) from error

    # Reference measurement (2026-10-15): the camera's point of a marked part
    # against the robot's own tool position when the cup touches the mark.
    # It checks the whole chain (calibration, lens, depth, kinematics, tool)
    # without any part recognition.

    def _reference_command(self, action, p, actor):
        if action == "calibration.reference.capture":
            self._idle()
            cell = self._ai_at_inspect_a(p)
            asset = self._capture_physical("reference")
            self.reference_pending = {
                "cell_profile_id": cell["id"],
                "cell_profile_revision": cell["revision"],
                "asset_id": asset["asset_id"],
                "camera_point": None,
            }
            return {"asset_id": asset["asset_id"], "url": f"/api/v1/assets/{asset['asset_id']}"}
        pending = getattr(self, "reference_pending", None)
        if action == "calibration.reference.point":
            if not pending or pending["asset_id"] != p.get("asset_id"):
                raise Rejected("REFERENCE_CAPTURE_REQUIRED", 409)
            cell = self.database.profile("cells", pending["cell_profile_id"], pending["cell_profile_revision"])
            bundle = self.asset_path(pending["asset_id"]).with_suffix(".rgbd")
            try:
                point = point_from_pixel(bundle, {"camera_to_base": cell["inspect_a"]["camera_to_base"]}, p.get("pixel"))
            except RgbdError as error:
                raise Rejected(error.code, 422) from error
            x, y, z = point["position_base_m"]
            # The controller's world is the model base turned -90 degrees about Z.
            pending["camera_point"] = {
                "pixel_px": point["pixel_px"],
                "model_m": point["position_base_m"],
                "controller_mm": [round(1000.0 * y, 2), round(-1000.0 * x, 2), round(1000.0 * z, 2)],
                "depth_spread_m": point["depth_spread_m"],
            }
            return pending["camera_point"]
        if action == "calibration.reference.touch":
            if not pending or not pending.get("camera_point"):
                raise Rejected("REFERENCE_POINT_REQUIRED", 409)
            telemetry = self.controller_joint_state or {}
            raw = (telemetry.get("tcp") or {}).get("controller_pose_raw") or telemetry.get("controller_pose_raw") or {}
            xyz = raw.get("xyz_mm")
            if (
                time.time_ns() - telemetry.get("received_time_ns", 0) > 3_000_000_000
                or not isinstance(xyz, list)
                or len(xyz) != 3
            ):
                raise Rejected("CONTROLLER_TELEMETRY_REQUIRED", 409)
            camera = pending["camera_point"]["controller_mm"]
            touch = [round(float(value), 2) for value in xyz]
            record = {
                "time_ns": time.time_ns(),
                "actor": actor,
                "cell_profile_id": pending["cell_profile_id"],
                "cell_profile_revision": pending["cell_profile_revision"],
                "asset_id": pending["asset_id"],
                "pixel_px": pending["camera_point"]["pixel_px"],
                "camera_mm": camera,
                "touch_mm": touch,
                "difference_mm": [round(touch[axis] - camera[axis], 2) for axis in range(3)],
                "note": str(p.get("note") or "")[:200],
            }
            measurements = list(self.database.setting("reference_measurements", []) or [])
            measurements.append(record)
            self.database.set_setting("reference_measurements", measurements)
            self.database.event("ReferenceMeasured", record, actor)
            self.reference_pending = None
            return record
        if action == "calibration.reference.solve":
            return self._solve_from_touches(p, actor)
        if action == "calibration.reference.clear":
            self.database.set_setting("reference_measurements", [])
            self.database.event("ReferenceMeasurementsCleared", {}, actor)
            return {}
        raise Rejected("UNKNOWN_ACTION", 422)

    def _solve_from_touches(self, p, actor):
        """Correct the camera's pose on the flange from the reference touches.

        ``pin``: the touches were made with a pin; its offset to the cup comes
        from the pair of measurements named "pin-ref" and "cup-ref" (the same
        mark touched with both). ``exclude``: names of measurements to leave
        out. ``save``: store the result as a new calibration profile, which the
        cell takes as the current one when it is saved again.
        """
        self._idle()
        measurements = list(self.database.setting("reference_measurements", []) or [])
        exclude = set(p.get("exclude") or [])
        named = {m.get("note"): m for m in measurements}
        pin_offset = None
        if p.get("pin"):
            if "pin-ref" not in named or "cup-ref" not in named:
                raise Rejected("PIN_REFERENCE_REQUIRED", 409)
            pin_ref, cup_ref = named["pin-ref"], named["cup-ref"]
            # The difference of the two touches, less any move of the mark
            # between them as the camera saw it from the same pose (the part
            # moved by about 5 mm in the pair of 2026-10-19).
            same_pose = (pin_ref["cell_profile_id"], pin_ref["cell_profile_revision"]) == (
                cup_ref["cell_profile_id"], cup_ref["cell_profile_revision"]
            )
            pin_offset = [
                (cup_ref["touch_mm"][axis] - pin_ref["touch_mm"][axis])
                - ((cup_ref["camera_mm"][axis] - pin_ref["camera_mm"][axis]) if same_pose else 0.0)
                for axis in range(3)
            ]
        used = [m for m in measurements if m.get("note") not in exclude and m.get("note") not in ("pin-ref",)]
        if not used:
            raise Rejected("TOUCH_CALIBRATION_TOO_FEW", 409)
        cells, calibrations = {}, {}
        for m in used:
            key = (m["cell_profile_id"], m["cell_profile_revision"])
            if key not in cells:
                cells[key] = self.database.profile("cells", *key)
                calibration_id = cells[key]["calibration_profile_id"]
                calibrations[calibration_id] = self.database.profile(
                    "calibrations", calibration_id, cells[key]["calibration_profile_revision"]
                )["flange_to_camera"]
        cup = [m for m in used if m.get("note") == "cup-ref"]
        pin = [m for m in used if m.get("note") != "cup-ref"]
        try:
            rows = prepare_touches(pin, cells, calibrations, pin_offset) + prepare_touches(cup, cells, calibrations)
            ordered = pin + cup
            start_cell = cells[(ordered[-1]["cell_profile_id"], ordered[-1]["cell_profile_revision"])]
            result = solve_touches(rows, calibrations[start_cell["calibration_profile_id"]])
        except TouchCalibrationError as error:
            raise Rejected(error.code, 409) from error
        result["measurements"] = [
            {"note": m.get("note"), "before_mm": before, "after_mm": after}
            for m, before, after in zip(ordered, result.pop("before_mm"), result.pop("after_mm"))
        ]
        result["pin_offset_mm"] = [round(value, 2) for value in pin_offset] if pin_offset else None
        result["start_calibration_id"] = start_cell["calibration_profile_id"]
        if p.get("save"):
            profile = {
                "id": str(uuid4()),
                "name": "Camera eye-in-hand (from touches " + time.strftime("%Y-%m-%d %H:%M") + ")",
                "revision": 1,
                "status": "verified",
                "physical_verified": True,
                "method": "reference_touches",
                "flange_to_camera": result["flange_to_camera"],
                "translation_rms_m": round(
                    math.sqrt(sum(value * value for value in result["rms_after_mm"])) / 1000.0, 7
                ),
                "rotation_rms_deg": None,
                "observations": len(rows),
                "touch_result": {k: v for k, v in result.items() if k != "flange_to_camera"},
            }
            self.database.save_profile("calibrations", profile)
            self.database.event(
                "TouchCalibrationSaved",
                {"profile_id": profile["id"], "rms_after_mm": result["rms_after_mm"], "observations": len(rows)},
                actor,
            )
            result["saved_profile_id"] = profile["id"]
        return result

    TAUGHT_POSE_KEYS = {
        "inspect_a": ("inspect_a", "joint_positions"),
        "inspect_b": ("inspect_b", "joint_positions"),
        "safe_home": ("safe_home", None),
        "move_above_b": ("above_b", None),
    }

    def current_cell(self):
        """The cell profile of the workstation, else the newest verified one."""
        station = self.workstation()
        if station.get("cell_profile_id"):
            # The newest revision of the workstation's cell, not the revision
            # the workstation was attached with: adopting a re-taught pose
            # makes a new revision, and the preview and the run use the newest
            # one too. Comparing against the attached revision kept reporting
            # the old deviation and refused every further adoption.
            try:
                cell = self.database.profile("cells", station["cell_profile_id"])
                if cell.get("status") == "verified":
                    return cell
            except ValueError:
                pass
        cells = [
            value for value in self.database.profiles("cells")
            if value.get("status") == "verified"
        ]
        return cells[-1] if cells else None

    def _taught_pose_joints(self, cell, skill):
        key, inner = self.TAUGHT_POSE_KEYS[skill]
        value = cell[key]
        return value[inner] if inner else value

    def _note_skill_completed(self, skill):
        """Remember the arrival at a taught pose; any other motion forgets it."""
        if skill in self.TAUGHT_POSE_KEYS:
            self.last_taught_pose = {"skill": skill, "time_ns": time.time_ns()}
        elif skill not in ("hold", "stop", "set_speeds", "set_tool", "set_limits", "io_set", "vision_result"):
            self.last_taught_pose = None

    def pose_check(self):
        """How far the robot stands from the cell profile at the pose it reached last.

        The poses are taught on the controller. The profile holds a copy from
        which the camera pose is computed, so a pose re-taught on the pendant
        makes the two disagree until the profile adopts it. None until the
        controller has reported its axes after the arrival.
        """
        arrival = self.last_taught_pose
        telemetry = self.controller_joint_state or {}
        cell = self.current_cell()
        if not arrival or not cell or telemetry.get("received_time_ns", 0) <= arrival["time_ns"]:
            return None
        expected = self._taught_pose_joints(cell, arrival["skill"])
        actual = telemetry.get("positions") or []
        if len(actual) != len(expected):
            return None
        deviation = [math.degrees(a - b) for a, b in zip(actual, expected)]
        return {
            "skill": arrival["skill"],
            "cell_profile_id": cell["id"],
            "cell_profile_revision": cell["revision"],
            "deviation_deg": [round(value, 4) for value in deviation],
            "max_deviation_deg": round(max(abs(value) for value in deviation), 4),
            "within_tolerance": max(abs(value) for value in deviation) <= 1.0,
        }

    def _wait_pose_check(self, timeout=3.0):
        """The pose check once the controller has reported after the arrival."""
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            with self.lock:
                check = self.pose_check()
            if check is not None:
                return check
            time.sleep(0.05)
        return None

    def _adopt_pose(self, p, actor):
        """Copy the axes the robot stands at into the cell profile, as a new revision."""
        self._idle()
        pose = p.get("pose")
        check = self.pose_check()
        if pose not in self.TAUGHT_POSE_KEYS or not check or check["skill"] != pose:
            # Only right after the robot was sent to that pose, so that the
            # axes adopted are those of the pose and not of wherever it stands.
            raise Rejected("POSE_ARRIVAL_REQUIRED", 409)
        cell = self.database.profile("cells", p["cell_profile_id"])
        if (cell["id"], cell["revision"]) != (check["cell_profile_id"], check["cell_profile_revision"]):
            raise Rejected("STALE_PROFILE")
        joints = [float(value) for value in self.controller_joint_state["positions"]]
        updated = {
            "kind": "cells",
            "id": cell["id"],
            "base_revision": cell["revision"],
            "name": cell["name"],
            "inspect_a": {
                "joint_positions": cell["inspect_a"]["joint_positions"],
                "detection_region": cell["inspect_a"].get("detection_region"),
            },
            "inspect_b": {
                "joint_positions": cell["inspect_b"]["joint_positions"],
                "detection_region": cell["inspect_b"].get("detection_region"),
            },
            "safe_home": cell["safe_home"],
            "above_b": cell["above_b"],
            "detection_region": cell.get("detection_region"),
            "verified": cell.get("status") == "verified",
            "calibration_profile_id": cell.get("calibration_profile_id"),
            "calibration_profile_revision": cell.get("calibration_profile_revision"),
        }
        key, inner = self.TAUGHT_POSE_KEYS[pose]
        if inner:
            updated[key][inner] = joints
        else:
            updated[key] = joints
        saved = self._save_profile(updated)
        self.database.event(
            "CellPoseAdopted",
            {
                "cell_profile_id": saved["id"],
                "revision": saved["revision"],
                "pose": pose,
                "deviation_before_deg": check["deviation_deg"],
            },
            actor,
        )
        return saved

    def default_light_region(self):
        """The detection region of the newest verified cell profile, or None."""
        cells = [
            value for value in self.database.profiles("cells")
            if value.get("status") == "verified"
        ]
        if not cells:
            return None
        return cells[-1]["inspect_a"].get("detection_region")

    def light_check(self, bundle, profile=None):
        """Compare a capture with the stored light reference; None without one."""
        profile = profile if profile is not None else self.camera_profile()
        reference = (profile or {}).get("light_reference")
        if not reference:
            return None
        try:
            current = lighting.assess(bundle, reference.get("region"))
        except lighting.LightingError as error:
            return {"ok": False, "error": error.code, "failures": []}
        result = lighting.compare(reference, current, profile.get("light_tolerance"))
        return {
            **result,
            "current": current,
            "stop_cycle": bool(profile.get("stop_cycle_on_light_change", True)),
        }

    def _capture_physical(self, location):
        asset_id = uuid4().hex
        with self.lock:
            profile = self.camera_profile()
        report = self.camera.capture(
            self.data / "assets", asset_id, (profile or {}).get("settings") or None
        )
        with self.lock, self.db:
            run_id = self.active.get("id") if self.active else None
            self.database.event(
                "PhysicalRgbdCaptured",
                {
                    "run_id": run_id,
                    "asset_id": asset_id,
                    "location": location,
                    "capture": report,
                    "captured_time_ns": time.time_ns(),
                },
            )
        bundle = self.data / "assets" / f"{asset_id}.rgbd"
        return {
            "asset_id": asset_id,
            "bundle": bundle,
            "capture": report,
            "light_check": self.light_check(bundle, profile)
            if location.endswith("inspect_a") else None,
        }

    def _detect_physical(self, asset, inspect):
        # A scene the detector cannot read (for example no single support
        # plane inside the detection region) is a refusal with its own code,
        # not a server error (seen on the cell, 2026-10-14).
        try:
            result = detect_parts(
                asset["bundle"],
                {"camera_to_base": inspect["camera_to_base"]},
                inspect.get("detection_region"),
            )
        except RgbdError as error:
            raise Rejected(error.code, 409) from error
        return self._apply_plate_correction(asset, inspect, result)

    # Reference markers on the plate (plan point 6, 2026-10-24) ------------

    FIDUCIAL_SPEC = {"dictionary": "DICT_6X6_250", "ids": [0, 1, 2, 3]}
    FIDUCIAL_TOLERANCE_M = 0.002
    FIDUCIAL_MAX_SHIFT_M = 0.03
    # The cell needed 13.4 degrees on 2026-10-24 with residuals of 1.1 mm, so
    # the limit only catches a mix-up (wrong markers), not a real camera error.
    FIDUCIAL_MAX_ROTATION_DEG = 20.0
    # A remembered correction is taken only from captures that agree within
    # these limits (plan of 2026-10-30; on 2026-10-27, 28 captures agreed
    # within 0.5 mm and 0.1 degrees).
    PLATE_FIXED_CAPTURES = 5
    PLATE_FIXED_MAX_SPREAD_M = 0.001
    PLATE_FIXED_MAX_SPREAD_DEG = 0.2

    def _fiducial_points(self, bundle, camera_to_base):
        """Marker centres as the camera sees them, in the model base frame."""
        from .fiducials import FiducialError, marker_base_points

        found = self.camera.detect_markers(Path(bundle), self.FIDUCIAL_SPEC)
        markers = found.get("markers") or []
        # The reference point of a marker is its corner 0, the top left corner
        # of the black square in the marker's own orientation: a pin is put on
        # a sharp corner far more exactly than on a centre it has to guess
        # (the user, 2026-10-24).  The detector refines the corners to a tenth
        # of a pixel, as it does the centre.
        for marker in markers:
            corners = marker.get("corners_px") or []
            marker["reference_px"] = list(corners[0]) if corners else None
        try:
            points = marker_base_points(
                Path(bundle),
                [{**marker, "centre_px": marker["reference_px"]} for marker in markers if marker.get("reference_px")],
                camera_to_base,
            )
        except FiducialError as error:
            raise Rejected(error.code, 409) from error
        return markers, {int(key): list(value) for key, value in points.items()}

    def _plate_fit(self, measured, taught):
        from .fiducials import FiducialError, fit_plate_correction

        try:
            return fit_plate_correction(measured, taught)
        except FiducialError as error:
            code = "FIDUCIALS_NOT_FOUND" if error.code == "FIDUCIALS_TOO_FEW" else error.code
            raise Rejected(code, 409) from error

    def _apply_plate_correction(self, asset, inspect, result, keep_fit=False):
        """Correct the pick points with the markers, when markers are taught.

        Every capture at inspect_a: the markers are found, the rigid motion in
        the plate plane that maps where the camera sees them onto where they
        were touched is fitted, checked and applied to every candidate.  A run
        stops when fewer than three markers are seen, when the markers do not
        agree with each other (one moved) or when the correction is too large
        to be a calibration error.
        """
        with self.lock:
            fiducials = self.database.setting("plate_fiducials") or {}
            fixed = self.database.setting("plate_correction_fixed")
        taught = {int(key): value["base_m"] for key, value in (fiducials.get("markers") or {}).items()}
        mode = self._plate_mode(fiducials)
        if mode == "off":
            return result
        from .fiducials import apply_plate_correction

        if mode == "fixed":
            # The remembered correction holds only for the camera pose it was
            # measured at: inspect_a re-taught or a new hand-eye calibration
            # changes camera_to_base, and the run stops instead of guessing.
            if not fixed or not self._plate_fixed_matches(fixed, inspect):
                self._physical_event("PlateCorrectionRefused", {
                    "asset_id": asset.get("asset_id"), "mode": "fixed", "code": "PLATE_CORRECTION_STALE"})
                raise Rejected("PLATE_CORRECTION_STALE", 409)
            fit = fixed["fit"]
            summary = {
                "asset_id": asset.get("asset_id"),
                "mode": "fixed",
                "frozen_ns": fixed.get("frozen_ns"),
                "rotation_deg": fit["rotation_deg"],
                "translation_m": fit["translation_m"],
                "z_offset_m": fit["z_offset_m"],
                "z_plane": fit.get("z_plane"),
            }
            self._physical_event("PlateCorrectionApplied", summary)
            self._correct_candidates(result, fit, apply_plate_correction)
            result["plate_correction"] = summary
            if keep_fit:
                # A path keeps the fit to correct the points clicked later.
                result["plate_fit"] = fit
            return result
        if len(taught) < 3:
            return result

        _, measured = self._fiducial_points(asset["bundle"], inspect["camera_to_base"])
        fit = self._plate_fit(measured, taught)
        summary = {
            "mode": "markers",
            "asset_id": asset.get("asset_id"),
            "ids": fit["ids"],
            "rotation_deg": fit["rotation_deg"],
            "translation_m": fit["translation_m"],
            "z_offset_m": fit["z_offset_m"],
            "z_plane": fit.get("z_plane"),
            "max_residual_m": fit["max_residual_m"],
            "residuals_m": fit["residuals_m"],
        }
        code = self._plate_fit_problem(fit, fiducials)
        self._physical_event(
            "PlateCorrectionRefused" if code else "PlateCorrectionApplied",
            {**summary, **({"code": code} if code else {})},
        )
        if code:
            raise Rejected(code, 409)
        self._correct_candidates(result, fit, apply_plate_correction)
        result["plate_correction"] = summary
        if keep_fit:
            result["plate_fit"] = fit
        return result

    @staticmethod
    def _correct_candidates(result, fit, apply_plate_correction):
        for candidate in result.get("candidates") or []:
            target = candidate if isinstance(candidate, dict) else None
            if target is None:
                continue
            before = list(target["position_base_m"])
            target["position_base_m"] = [
                round(float(value), 6) for value in apply_plate_correction(before, fit)
            ]
            target["position_before_plate_correction_m"] = before
            # T-110: AI vision and vision processes compute their own pick
            # point from the camera; they apply the same correction to it.
            target["plate_fit"] = {
                key: fit[key]
                for key in ("centre_m", "rotation_deg", "translation_m", "z_offset_m", "z_plane")
                if key in fit
            }

    @staticmethod
    def _plate_mode(fiducials):
        """markers, fixed or off; before 2026-10-30 only `enabled` existed."""
        mode = (fiducials or {}).get("mode")
        if mode in ("markers", "fixed", "off"):
            return mode
        return "markers" if (fiducials or {}).get("enabled") else "off"

    def _plate_fit_problem(self, fit, fiducials):
        tolerance = float((fiducials or {}).get("tolerance_m", self.FIDUCIAL_TOLERANCE_M))
        if fit["max_residual_m"] > tolerance:
            return "FIDUCIALS_INCONSISTENT"
        if (
            math.hypot(*fit["translation_m"]) > self.FIDUCIAL_MAX_SHIFT_M
            or abs(fit["rotation_deg"]) > self.FIDUCIAL_MAX_ROTATION_DEG
            or abs(fit["z_offset_m"]) > self.FIDUCIAL_MAX_SHIFT_M
            # A plate tilted by more than about 6 degrees is not a camera error.
            or any(abs(slope) > 0.1 for slope in (fit.get("z_plane") or [0.0, 0.0, 0.0])[1:])
        ):
            return "FIDUCIAL_CORRECTION_TOO_LARGE"
        return None

    @staticmethod
    def _plate_fixed_matches(fixed, inspect):
        def rounded(value):
            return [[round(float(item), 9) for item in row] for row in value or []]

        return (
            rounded(fixed.get("camera_to_base")) == rounded((inspect or {}).get("camera_to_base"))
            and [round(float(v), 6) for v in fixed.get("joint_positions") or []]
            == [round(float(v), 6) for v in (inspect or {}).get("joint_positions") or []]
        )

    @staticmethod
    def _plate_correction_gap(first, second, points):
        """Largest distance between two corrections over the given points, and the turn between them."""
        from .fiducials import apply_plate_correction

        gap = max(
            math.dist(apply_plate_correction(point, first), apply_plate_correction(point, second))
            for point in points
        )
        return gap, abs(float(first["rotation_deg"]) - float(second["rotation_deg"]))

    def _freeze_plate_correction(self, p, actor):
        """Measure the markers several times at inspect_a and remember the correction."""
        fiducials = self.database.setting("plate_fiducials") or {}
        taught = {int(k): v["base_m"] for k, v in (fiducials.get("markers") or {}).items()}
        if len(taught) < 3:
            raise Rejected("FIDUCIALS_NOT_TAUGHT", 409)
        count = p.get("captures", self.PLATE_FIXED_CAPTURES)
        if type(count) is not int or not 3 <= count <= 20:
            raise Rejected("INVALID_CAPTURE_COUNT", 422)
        self._idle()
        cell = self._ai_at_inspect_a(p)
        inspect = cell["inspect_a"]
        samples = []
        for _ in range(count):
            asset = self._capture_physical("fiducials")
            _, measured = self._fiducial_points(asset["bundle"], inspect["camera_to_base"])
            fit = self._plate_fit(measured, taught)
            code = self._plate_fit_problem(fit, fiducials)
            if code:
                raise Rejected(code, 409)
            samples.append((asset["asset_id"], measured))
        # One fit over the mean of the measured marker points; every single
        # capture must agree with it.
        common = sorted(set.intersection(*(set(m) for _, m in samples)) & set(taught))
        if len(common) < 3:
            raise Rejected("FIDUCIALS_NOT_FOUND", 409)
        mean = {
            marker_id: [sum(m[marker_id][axis] for _, m in samples) / len(samples) for axis in range(3)]
            for marker_id in common
        }
        fit = self._plate_fit(mean, {k: taught[k] for k in common})
        code = self._plate_fit_problem(fit, fiducials)
        if code:
            raise Rejected(code, 409)
        points = [mean[k] for k in common]
        spread_m = spread_deg = 0.0
        for _, measured in samples:
            single = self._plate_fit({k: measured[k] for k in common}, {k: taught[k] for k in common})
            gap, turn = self._plate_correction_gap(single, fit, points)
            spread_m, spread_deg = max(spread_m, gap), max(spread_deg, turn)
        record = {
            "spread_m": spread_m, "spread_deg": spread_deg, "captures": count,
            "asset_ids": [asset_id for asset_id, _ in samples], "ids": common,
        }
        if spread_m > self.PLATE_FIXED_MAX_SPREAD_M or spread_deg > self.PLATE_FIXED_MAX_SPREAD_DEG:
            self.database.event("PlateCorrectionFreezeRefused", {**record, "code": "PLATE_CORRECTION_UNSTABLE"}, actor)
            raise Rejected("PLATE_CORRECTION_UNSTABLE", 409)
        value = {
            **record,
            "fit": fit,
            "frozen_ns": time.time_ns(),
            "frozen_by": actor,
            "cell_profile_id": cell["id"],
            "cell_profile_revision": cell["revision"],
            "camera_to_base": inspect["camera_to_base"],
            "joint_positions": inspect.get("joint_positions"),
        }
        self.database.set_setting("plate_correction_fixed", value)
        self.database.event("PlateCorrectionFrozen", {k: v for k, v in value.items() if k != "camera_to_base"}, actor)
        return value

    def _pin_offset_mm(self):
        """The pin's offset to the cup from the pin-ref / cup-ref pair, or None."""
        named = {m.get("note"): m for m in self.database.setting("reference_measurements", []) or []}
        if "pin-ref" not in named or "cup-ref" not in named:
            return None
        pin_ref, cup_ref = named["pin-ref"], named["cup-ref"]
        same_pose = (pin_ref["cell_profile_id"], pin_ref["cell_profile_revision"]) == (
            cup_ref["cell_profile_id"], cup_ref["cell_profile_revision"]
        )
        return [
            (cup_ref["touch_mm"][axis] - pin_ref["touch_mm"][axis])
            - ((cup_ref["camera_mm"][axis] - pin_ref["camera_mm"][axis]) if same_pose else 0.0)
            for axis in range(3)
        ]

    def _fiducial_pending(self):
        """The marker teaching in progress, kept in the database across restarts."""
        value = self.database.setting("plate_fiducials_pending")
        if not value:
            return None
        # JSON keys are strings; the teaching code uses the marker ids.
        return {
            **value,
            "markers": {int(k): v for k, v in (value.get("markers") or {}).items()},
            "touches": {int(k): v for k, v in (value.get("touches") or {}).items()},
        }

    def _store_fiducial_pending(self, value):
        self.database.set_setting("plate_fiducials_pending", value)

    def _plate_fixed_state(self):
        fixed = self.database.setting("plate_correction_fixed")
        if not fixed:
            return None
        return {k: fixed.get(k) for k in (
            "frozen_ns", "frozen_by", "captures", "spread_m", "spread_deg", "ids",
            "cell_profile_id", "cell_profile_revision")} | {"fit": {
                k: fixed["fit"].get(k) for k in ("rotation_deg", "translation_m", "z_offset_m", "z_plane")}}

    def _fiducial_pending_state(self):
        pending = self._fiducial_pending()
        if not pending:
            return None
        return {
            "cell_profile_id": pending.get("cell_profile_id"),
            "asset_id": pending.get("asset_id"),
            "url": pending.get("url") or f"/api/v1/assets/{pending.get('asset_id')}",
            "markers": list(pending["markers"].values()),
            "touches": self._fiducial_touch_summary(pending),
        }

    @staticmethod
    def _fiducial_touch_summary(pending):
        return {
            str(marker_id): {"touches": len(touches), "touch_m": touches[-1]}
            for marker_id, touches in ((pending or {}).get("touches") or {}).items()
        }

    def _fiducials_command(self, action, p, actor):
        """Teach the markers by touch, check them, switch the correction on or off."""
        from .touch_calibration import controller_to_model, model_to_controller

        pending = self._fiducial_pending()
        if action == "fiducials.discard":
            self._store_fiducial_pending(None)
            self.database.event("FiducialTouchesDiscarded", {}, actor)
            return {}
        if action in ("fiducials.capture", "fiducials.check"):
            self._idle()
            cell = self._ai_at_inspect_a(p)
            asset = self._capture_physical("fiducials")
            markers, points = self._fiducial_points(asset["bundle"], cell["inspect_a"]["camera_to_base"])
            seen = [
                {
                    "id": int(marker["id"]),
                    "centre_px": marker.get("centre_px"),
                    "corners_px": marker.get("corners_px"),
                    "reference_px": marker.get("reference_px"),
                    "side_px": marker.get("side_px"),
                    "camera_m": points.get(int(marker["id"])),
                    "camera_controller_mm": (
                        [round(float(v) * 1000.0, 2) for v in model_to_controller(points[int(marker["id"])])]
                        if int(marker["id"]) in points else None
                    ),
                }
                for marker in markers
            ]
            answer = {"asset_id": asset["asset_id"], "url": f"/api/v1/assets/{asset['asset_id']}", "markers": seen}
            if action == "fiducials.check":
                fiducials = self.database.setting("plate_fiducials") or {}
                taught = {int(k): v["base_m"] for k, v in (fiducials.get("markers") or {}).items()}
                if len(taught) < 3:
                    raise Rejected("FIDUCIALS_NOT_TAUGHT", 409)
                answer["correction"] = self._plate_fit(points, taught)
                fixed = self.database.setting("plate_correction_fixed")
                if fixed:
                    common = [k for k in answer["correction"]["ids"]]
                    gap, turn = self._plate_correction_gap(
                        answer["correction"], fixed["fit"], [points[k] for k in common])
                    answer["fixed_difference"] = {
                        "max_m": gap, "rotation_deg": turn,
                        "pose_matches": self._plate_fixed_matches(fixed, cell["inspect_a"]),
                    }
                self.database.event("PlateCorrectionChecked", {"asset_id": asset["asset_id"], **answer["correction"]}, actor)
                return answer
            # Touches are robot positions, independent of the image, so a new
            # capture of the same cell keeps them (2026-10-27: a controller
            # restart forced a new capture and three touches were lost).
            kept = pending["touches"] if pending and pending.get("cell_profile_id") == cell["id"] else {}
            self._store_fiducial_pending({
                "cell_profile_id": cell["id"],
                "cell_profile_revision": cell["revision"],
                "asset_id": asset["asset_id"],
                "url": answer["url"],
                "markers": {entry["id"]: entry for entry in seen},
                "touches": kept,
            })
            answer["touches"] = self._fiducial_touch_summary(self._fiducial_pending())
            return answer
        if action == "fiducials.touch":
            if not pending:
                raise Rejected("FIDUCIAL_CAPTURE_REQUIRED", 409)
            marker_id = p.get("id")
            if type(marker_id) is not int or marker_id not in pending["markers"]:
                raise Rejected("FIDUCIAL_UNKNOWN", 422)
            telemetry = self.controller_joint_state or {}
            raw = (telemetry.get("tcp") or {}).get("controller_pose_raw") or telemetry.get("controller_pose_raw") or {}
            xyz = raw.get("xyz_mm")
            if (
                time.time_ns() - telemetry.get("received_time_ns", 0) > 3_000_000_000
                or not isinstance(xyz, list)
                or len(xyz) != 3
            ):
                raise Rejected("CONTROLLER_TELEMETRY_REQUIRED", 409)
            # Markers are touched with the pin, and the tool's TCP is taught on
            # the pin tip (user, 2026-10-27), so the reported TCP is the touched
            # point. The old pin-ref / cup-ref offset belonged to an earlier
            # tool and is no longer added.
            touch_mm = [float(value) for value in xyz]
            base_m = [round(float(v), 6) for v in controller_to_model(touch_mm)]
            pending["touches"].setdefault(marker_id, []).append(base_m)
            self._store_fiducial_pending(pending)
            camera_m = pending["markers"][marker_id].get("camera_m")
            record = {
                "id": marker_id,
                "touch_m": base_m,
                "touch_controller_mm": [round(v, 2) for v in touch_mm],
                "camera_m": camera_m,
                "difference_mm": (
                    [round((base_m[axis] - camera_m[axis]) * 1000.0, 2) for axis in range(3)]
                    if camera_m else None
                ),
                "touches": len(pending["touches"][marker_id]),
                "pin": True,
                "method": "tool_tip",
            }
            self.database.event("FiducialTouched", record, actor)
            return record
        if action == "fiducials.save":
            if not pending:
                raise Rejected("FIDUCIAL_CAPTURE_REQUIRED", 409)
            if not pending["touches"]:
                raise Rejected("FIDUCIAL_TOUCH_REQUIRED", 409)
            # Markers taught earlier for the same cell are kept unless touched
            # again, so a fourth marker can be added to three (2026-10-27).
            # "Delete markers" starts over when a marker has moved.
            previous = self.database.setting("plate_fiducials") or {}
            markers = (
                dict(previous.get("markers") or {})
                if previous.get("cell_profile_id") == pending["cell_profile_id"] else {}
            )
            for marker_id, touches in pending["touches"].items():
                mean = [sum(t[axis] for t in touches) / len(touches) for axis in range(3)]
                spread = max(math.dist(t, mean) for t in touches) * 1000.0
                markers[str(marker_id)] = {
                    "base_m": [round(v, 6) for v in mean],
                    "touches": len(touches),
                    "spread_mm": round(spread, 2),
                }
            if len(markers) < 3:
                raise Rejected("FIDUCIALS_TOO_FEW", 409)
            value = {
                **self.FIDUCIAL_SPEC,
                "reference": "corner_0",
                "markers": markers,
                "enabled": True,
                "mode": "markers",
                "tolerance_m": self.FIDUCIAL_TOLERANCE_M,
                "taught_ns": time.time_ns(),
                "taught_by": actor,
                "cell_profile_id": pending["cell_profile_id"],
                "cell_profile_revision": pending["cell_profile_revision"],
                "asset_id": pending["asset_id"],
            }
            measured = {
                int(k): v["camera_m"] for k, v in pending["markers"].items() if v.get("camera_m")
            }
            correction = None
            try:
                correction = self._plate_fit(measured, {int(k): v["base_m"] for k, v in markers.items()})
            except Rejected:
                correction = None
            self.database.set_setting("plate_fiducials", value)
            self.database.event("FiducialsTaught", {**value, "correction": correction}, actor)
            self._store_fiducial_pending(None)
            return {"fiducials": value, "correction": correction}
        if action == "fiducials.freeze":
            return self._freeze_plate_correction(p, actor)
        if action in ("fiducials.enable", "fiducials.mode"):
            value = self.database.setting("plate_fiducials") or {}
            mode = p.get("mode") if action == "fiducials.mode" else ("markers" if p.get("enabled") else "off")
            if mode not in ("markers", "fixed", "off"):
                raise Rejected("INVALID_PLATE_MODE", 422)
            if mode == "markers" and len(value.get("markers") or {}) < 3:
                raise Rejected("FIDUCIALS_NOT_TAUGHT", 409)
            if mode == "fixed" and not self.database.setting("plate_correction_fixed"):
                raise Rejected("PLATE_CORRECTION_NOT_FROZEN", 409)
            value["mode"] = mode
            value["enabled"] = mode == "markers"
            self.database.set_setting("plate_fiducials", value)
            self.database.event("FiducialsEnabled", {"enabled": value["enabled"], "mode": mode}, actor)
            return value
        if action == "fiducials.clear":
            # The remembered correction stays: it does not need the markers.
            fixed_mode = self._plate_mode(self.database.setting("plate_fiducials")) == "fixed"
            self.database.set_setting("plate_fiducials", {"mode": "fixed", "enabled": False} if fixed_mode else None)
            self._store_fiducial_pending(None)
            self.database.event("FiducialsCleared", {}, actor)
            return {}
        raise Rejected("UNKNOWN_ACTION", 422)

    def _run_physical_job(self, run_id, snapshot):
        method = snapshot.get("method", "part")
        bin_choice = snapshot.get("bin_picking") if method == "bin_picking" else None
        # Bin picking only: in a pile the part underneath lies at the same XY,
        # so "the part is still there" uses the detector's 5 mm XY / 3 mm Z rule,
        # and every pick is followed by a new capture, because a pick moves the
        # parts around it.  Every other method passes neither and runs as before.
        bin_options = (
            {"remains": bin_picking.candidate_remains, "batch_limit": 1} if bin_choice else {}
        )
        runner = PhysicalMoveAll(
            self.robot_link,
            self._capture_physical,
            self._detector_for(method, bin_choice),
            self._physical_event,
            snapshot["tool"],
            pose_check=self._wait_pose_check,
            telemetry_snapshot=lambda: self._laser_pose(snapshot["cell"], snapshot["calibration"]),
            laser_analysis=self._laser_analyze,
            close_look=self._laser_close_look,
            pick_model_frame={"model_id": snapshot["workstation"].get("robot_model_id"),
                              "version": snapshot["workstation"].get("robot_model_version")},
            classify=self._classify_for_part(
                snapshot["cell"], snapshot.get("method", "part"), snapshot.get("vision_process")
            ),
            **bin_options,
        )
        self.physical_runner = runner
        state, reason, transferred, unmatched_count = "review", None, 0, 0
        try:
            # Before the first motion: the controller checks the box the PC
            # checks, not values it merely remembers.
            try:
                self._send_limits()
            except RobotLinkError as error:
                raise PhysicalRunError(error.code) from error
            number = snapshot.get("tool_number")
            if number is not None:
                # Before the first motion: the program uses this tool slot and
                # reports it in STATUS; a run never starts on another tool.
                try:
                    self.robot_link.dispatch("set_tool", {"number": number}, timeout=10)
                except RobotLinkError as error:
                    raise PhysicalRunError(error.code) from error
                confirmed = self._confirm_tool(number)
                self._physical_event(
                    "ControllerToolSelected",
                    {"run_id": run_id, "tool_number": number, "confirmed": confirmed},
                )
                if not confirmed:
                    raise PhysicalRunError("CONTROLLER_TOOL_MISMATCH")
            result = runner.run(
                run_id,
                snapshot["object"],
                snapshot["manipulation"],
                snapshot["cell"],
                target_count=snapshot["count"],
                selected_position_base_m=snapshot.get("selected_position_base_m"),
                verify_transfer=snapshot.get("verify_transfer", True),
                drop_points=snapshot.get("drop_points"),
                speeds=snapshot.get("speeds"),
                production=snapshot.get("production"),
                drop_rotation=bool(snapshot.get("drop_rotation")),
                laser_look=snapshot.get("laser_look"),
                laser_log=snapshot.get("laser_log", False),
                laser_check=snapshot.get("laser_check"),
            )
            state, transferred = result["state"], result["transferred"]
            reason = result.get("completion_reason")
            unmatched_count = result.get("unmatched_count", 0)
        except (PhysicalRunError, RgbdError, Rejected) as error:
            reason = error.code
            if reason in self.NON_BLOCKING_RUN_ENDS and not runner.holding:
                # Refused before or between parts: no part on the cup and no
                # motion whose outcome is unknown, so nothing needs a review.
                state = "failed"
        except Exception as error:
            reason = type(error).__name__
        finally:
            with self.lock, self.db:
                self.physical_runner = None
                # A run that ends with an error returns no result; the parts it
                # had moved by then are counted from its transfer events.
                transferred = max(transferred, int((self.active or {}).get("verified") or 0))
                self.db.execute(
                    "UPDATE jobs SET state=?,reason=? WHERE id=?",
                    (state, reason, run_id),
                )
                self.database.set_setting("last_physical_result", {
                    "job_id": run_id,
                    "state": state,
                    "reason": reason,
                    "transferred": transferred,
                    "unmatched_count": unmatched_count,
                })
                self.active = None
                self._bump(
                    "PhysicalRunFinished",
                    {
                        "job_id": run_id,
                        "state": state,
                        "reason": reason,
                        "transferred": transferred,
                        "unmatched_count": unmatched_count,
                    },
                )
                self._write_physical_report(
                    run_id, snapshot, state, reason, transferred, unmatched_count
                )

    def _write_physical_report(self, run_id, snapshot, state, reason, transferred, unmatched_count):
        events = [
            event
            for event in self.database.events(0, 100000)
            if event["payload"].get("run_id") == run_id
            or event["payload"].get("job_id") == run_id
        ]
        report = {
            "schema": "PhysicalMoveAllReport.v1",
            "simulation_only": False,
            "physical_motion": True,
            "run_id": run_id,
            "state": state,
            "reason": reason,
            "transferred": transferred,
            "unmatched_count": unmatched_count,
            "snapshot": snapshot,
            "events": events,
        }
        output = self.data / "runs" / run_id
        output.mkdir(parents=True, exist_ok=True)
        (output / "moveall.json").write_text(
            json.dumps(report, indent=2), encoding="utf-8"
        )
        try:
            from estun_platform.recording import export_physical_run

            export_physical_run(report, output / "moveall.mcap")
        except Exception as error:
            self.database.event(
                "PhysicalRecordingFailed",
                {"run_id": run_id, "error": type(error).__name__},
            )

    @staticmethod
    def _io_channel(value, optional=False):
        if optional and value in (None, ""):
            return None
        if type(value) is not int or not 0 <= value <= 4095:
            raise Rejected("INVALID_IO_CHANNEL", 422)
        return value

    def _inspect_pose(self, value, flange_to_camera=None):
        from .rgbd import validate_transform

        if not isinstance(value, dict):
            raise Rejected("INSPECT_POSE_REQUIRED", 422)
        positions = vector(
            value.get("joint_positions"), len(self.joints), -math.tau, math.tau
        )
        region = value.get("detection_region") or [0.05, 0.05, 0.9, 0.9]
        if (
            not isinstance(region, list)
            or len(region) != 4
            or any(type(item) not in (int, float) or not 0 <= item <= 1 for item in region)
            or region[2] <= 0
            or region[3] <= 0
            or region[0] + region[2] > 1.000001
            or region[1] + region[3] > 1.000001
        ):
            # x, y, width, height as fractions of the image; the rectangle
            # must lie inside the image.
            raise Rejected("DETECTION_REGION_INVALID", 422)
        result = {
            "joint_positions": positions,
            "detection_region": [float(item) for item in region],
        }
        if flange_to_camera is not None:
            try:
                base_to_flange = self.base_to_flange(positions)
                result["camera_to_base"] = camera_to_base(
                    base_to_flange, flange_to_camera
                )
            except (RobotModelError, RgbdError) as error:
                code = getattr(error, "code", "INSPECT_TRANSFORM_INVALID")
                raise Rejected(code, 422) from error
        elif value.get("camera_to_base") is not None:
            result["camera_to_base"] = validate_transform(
                value["camera_to_base"]
            ).tolist()
        return result

    def base_to_flange(self, positions=None):
        """Calculate the current flange transform from the active validated model."""

        from .mujoco_engine import MuJoCoRobot, SimulationError

        station = self.workstation()
        if not station.get("robot_model_id") or not station.get("robot_model_version"):
            raise Rejected("ROBOT_MODEL_REVISION_REQUIRED", 422)
        record = self.robot_models.get(
            station["robot_model_id"], station["robot_model_version"]
        )
        if record.get("status") != "validated":
            raise Rejected("ROBOT_MODEL_NOT_VALIDATED", 422)
        robot = MuJoCoRobot(
            self.robot_models.root
            / station["robot_model_id"]
            / station["robot_model_version"],
            record["manifest"],
        )
        positions = positions or (self.controller_joint_state or {}).get("positions")
        if positions is None:
            raise Rejected("CONTROLLER_TELEMETRY_REQUIRED", 409)
        try:
            robot.set_positions(positions)
        except SimulationError as error:
            raise Rejected(error.code, 422) from error
        pose = robot.pose()
        return transform_from_pose(pose.position_m, pose.orientation_xyzw)

    def _rebase_profile(self, p):
        self._idle()
        profile = self.database.profile("manipulations", p["id"])
        if profile["revision"] != p["revision"]:
            raise Rejected("STALE_PROFILE")
        station = self.workstation()
        if p.get("workstation_id") != station["id"] or p.get(
            "workstation_revision"
        ) != station["revision"]:
            raise Rejected("STALE_STATE")
        if profile["workstation_id"] != station["id"] or profile["tool"] != station["tool"]:
            raise Rejected("MANIPULATION_REBASE_INCOMPATIBLE")
        # The part follows too (2026-10-22): a manipulation made from a draft
        # revision of its part stayed on it after the part was verified as a
        # newer revision, and every test answered OBJECT_NOT_VERIFIED. Rebase
        # moves it to the newest verified revision of the same part.
        latest = self.database.profile("objects", profile["object_id"])
        object_revision = profile["object_revision"]
        for revision in range(latest["revision"], 0, -1):
            candidate = self.database.profile("objects", profile["object_id"], revision)
            if candidate.get("status") == "verified":
                object_revision = revision
                break
        rebased = dict(
            profile,
            revision=profile["revision"] + 1,
            workstation_revision=station["revision"],
            object_revision=object_revision,
            status="draft",
            physical_verified=False,
            rebased_from_revision=profile["revision"],
        )
        rebased.pop("verification", None)
        self.database.save_profile("manipulations", rebased)
        self.database.event(
            "ManipulationProfileRebased",
            {
                "profile_id": rebased["id"],
                "from_revision": profile["revision"],
                "to_revision": rebased["revision"],
                "workstation_revision": station["revision"],
                "object_revision_from": profile["object_revision"],
                "object_revision": object_revision,
            },
        )
        return {"profile": rebased}

    def asset_path(self, id):
        if (
            not isinstance(id, str)
            or len(id) != 32
            or any(c not in "0123456789abcdef" for c in id)
        ):
            raise Rejected("INVALID_ASSET", 422)
        path = self.data / "assets" / (id + ".png")
        if not path.is_file():
            raise Rejected("ASSET_NOT_FOUND", 404)
        return path

    def _measure_limits(self, p, user):
        """Measure labelled candidates and suggest the part's limits (T-051).

        The operator captures several real parts and, if wanted, objects that
        are not the part, labels the candidates, and this command returns what
        the classic method measured next to the limits the profile uses now,
        together with the suggested bands and threshold.  It never captures and
        never moves the robot; the captures come from the Parts dialog.  A part
        with an AI model chosen is measured by the classic method on purpose:
        the limits being taught are the classic method's.
        """

        if user.get("role") != "technician":
            raise Rejected("TECHNICIAN_REQUIRED", 403)
        object_id = p.get("object_id")
        revision = p.get("revision")
        if not isinstance(object_id, str) or type(revision) is not int:
            raise Rejected("INVALID_REQUEST", 422)
        try:
            obj = self.database.profile("objects", object_id)
        except ValueError as error:
            raise Rejected("PROFILE_NOT_FOUND", 404) from error
        if obj.get("revision") != revision:
            raise Rejected("STALE_PROFILE")
        try:
            cell = self.database.profile("cells", p.get("cell_profile_id"))
        except ValueError as error:
            raise Rejected("PROFILE_NOT_FOUND", 404) from error
        asset_ids = p.get("asset_ids")
        if (
            not isinstance(asset_ids, list)
            or not 1 <= len(asset_ids) <= 10
            or any(not isinstance(asset_id, str) for asset_id in asset_ids)
            or len(set(asset_ids)) != len(asset_ids)
        ):
            raise Rejected("DEPTH_NOT_AVAILABLE", 422)
        labels = p.get("labels") or {}
        if not isinstance(labels, dict):
            raise Rejected("INVALID_LABELS", 422)

        def plain(value):
            """A JSON-safe copy: numpy scalars unwrapped, no NaN or infinity."""

            if isinstance(value, dict):
                return {str(key): plain(item) for key, item in value.items()}
            if isinstance(value, (list, tuple)):
                return [plain(item) for item in value]
            if value is None or isinstance(value, (str, bool)):
                return value
            if isinstance(value, int):
                return int(value)
            if isinstance(value, float):
                return float(value) if math.isfinite(value) else None
            item = getattr(value, "item", None)
            if callable(item):
                try:
                    return plain(item())
                except (TypeError, ValueError):
                    return None
            try:
                return plain(float(value))
            except (TypeError, ValueError):
                return str(value)

        assets = []
        measured_entries = []
        labels_flat = []
        for asset_id in asset_ids:
            bundle = self.asset_path(asset_id).with_suffix(".rgbd")
            report_path = bundle / "report.json"
            if not bundle.is_dir() or not report_path.is_file():
                raise Rejected("DEPTH_NOT_AVAILABLE", 404)
            try:
                report = json.loads(report_path.read_text(encoding="utf-8"))
            except (OSError, ValueError) as error:
                raise Rejected("DEPTH_NOT_AVAILABLE", 404) from error
            asset = {"asset_id": asset_id, "bundle": bundle, "capture": report}
            asset_labels = labels.get(asset_id) or {}
            if not isinstance(asset_labels, dict):
                raise Rejected("INVALID_LABELS", 422)
            try:
                detection = self._detect_physical(asset, cell["inspect_a"])
            except Rejected as error:
                # A scene the detector cannot read is one failed capture, not a
                # failed measurement: the other captures still count.
                assets.append(
                    {
                        "asset_id": asset_id,
                        "error": error.code,
                        "candidates": [],
                        "size_groups": [],
                        "size_source": None,
                        "labels": {},
                    }
                )
                continue
            try:
                classification = PhysicalMoveAll._classify_candidates(
                    asset, detection["candidates"], obj
                )
            except PhysicalRunError as error:
                raise Rejected(error.code, 409) from error
            by_id = {
                candidate.get("candidate_id"): candidate
                for candidate in detection.get("candidates") or []
            }
            candidates = []
            asset_labels_used = {}
            for record in classification.get("candidates") or []:
                entry = dict(record)
                located = by_id.get(record.get("candidate_id")) or {}
                if located.get("bbox_px") is not None:
                    entry["bbox_px"] = located["bbox_px"]
                entry["outline_px"] = located.get("outline_px") or []
                measurement = limit_measures(record, classification.get("size_groups") or [])
                entry["measures"] = measurement["measures"]
                entry["measure_group"] = measurement["group"]
                label = asset_labels.get(record.get("candidate_id"))
                if label not in ("part", "not_part"):
                    label = None
                if label is not None:
                    asset_labels_used[record.get("candidate_id")] = label
                candidates.append(entry)
                measured_entries.append(measurement)
                labels_flat.append(label)
            color = report.get("color") or {}
            intrinsic = report.get("projection_intrinsic") or {}
            assets.append(
                {
                    "asset_id": asset_id,
                    "error": None,
                    "image_width": color.get("width") or intrinsic.get("width"),
                    "image_height": color.get("height") or intrinsic.get("height"),
                    "region": detection.get("region"),
                    "uncertain": bool(detection.get("uncertain")),
                    "size_source": classification.get("size_source"),
                    "size_groups": classification.get("size_groups") or [],
                    "candidates": candidates,
                    "labels": asset_labels_used,
                }
            )

        # The current bands: the profile's measured tolerance when it has one,
        # otherwise the bands the classifier really used.  A summary number is
        # enough here; every record above names its own band.
        groups = [
            group
            for asset in assets
            for group in asset.get("size_groups") or []
        ]
        size_tolerance = obj.get("size_tolerance_mm")
        if isinstance(size_tolerance, dict):
            current_footprint = float(size_tolerance["footprint"])
            current_height = float(size_tolerance["height"])
        elif groups:
            current_footprint = max(
                half
                for group in groups
                for half in (
                    (group["size_band_footprint_mm"][0][1] - group["size_band_footprint_mm"][0][0]) / 2.0,
                    (group["size_band_footprint_mm"][1][1] - group["size_band_footprint_mm"][1][0]) / 2.0,
                    (group["size_band_disc_mm"][1] - group["size_band_disc_mm"][0]) / 2.0,
                )
            )
            current_height = max(
                (group["size_band_height_mm"][1] - group["size_band_height_mm"][0]) / 2.0
                for group in groups
            )
        else:
            current_footprint = max(
                float(obj["tolerances_mm"][0]), float(obj["tolerances_mm"][1])
            )
            current_height = float(obj["tolerances_mm"][2])
        current = {
            "footprint_mm": round(float(current_footprint), 3),
            "height_mm": round(float(current_height), 3),
            "score_min": float(obj["confidence_min"]),
        }
        suggestion = suggest_limits(measured_entries, labels_flat, current)
        measured_ns = time.time_ns()
        result = plain(
            {
                "object_id": obj["id"],
                "object_name": obj["name"],
                "object_revision": obj["revision"],
                "cell_profile_id": cell["id"],
                "cell_profile_revision": cell["revision"],
                "measured_ns": measured_ns,
                "asset_ids": list(asset_ids),
                "assets": assets,
                "suggestion": suggestion,
            }
        )
        # The command answer is stored in the receipt and replayed on a retry,
        # so it must be plain JSON with no NaN.
        json.dumps(result, allow_nan=False)
        self.database.event(
            "ObjectLimitsMeasured",
            {
                "object_id": result["object_id"],
                "object_revision": result["object_revision"],
                "cell_profile_id": result["cell_profile_id"],
                "cell_profile_revision": result["cell_profile_revision"],
                "asset_ids": result["asset_ids"],
                "part_count": suggestion["part_count"],
                "not_part_count": suggestion["not_part_count"],
                "suggestion": result["suggestion"],
            },
            user["username"],
        )
        return result

    def _test_profile(self, p):
        kind = p["kind"]
        profile = self.database.profile(kind, p["id"])
        simulation = None
        if profile["revision"] != p["revision"]:
            raise Rejected("STALE_PROFILE")
        if kind == "objects":
            if any(s["asset_id"] == p["asset_id"] for s in profile["samples"]):
                raise Rejected("NEW_TEST_SAMPLE_REQUIRED", 422)
            candidate = descriptor(self.asset_path(p["asset_id"]), p["roi"])
            score = max(
                compare(descriptor(self.asset_path(s["asset_id"]), s["roi"]), candidate)
                for s in profile["samples"]
            )
            if score < profile["confidence_min"]:
                return {"passed": False, "score": score, "scope": "test_images_only"}
            proof = dict(
                asset_id=p["asset_id"],
                roi=p["roi"],
                score=score,
                scope="test_images_only",
            )
        elif kind == "manipulations":
            station = self.workstation()
            if (station["id"], station["revision"]) != (
                profile["workstation_id"],
                profile["workstation_revision"],
            ):
                raise Rejected("WORKSTATION_CHANGED")
            obj = self.database.profile(
                "objects", profile["object_id"], profile["object_revision"]
            )
            if obj["status"] != "verified":
                raise Rejected("OBJECT_NOT_VERIFIED")
            joint_trajectory = self._simulation_joint_trajectory(station)
            simulation_id = str(uuid4())
            proof = dict(
                scope=(
                    "mujoco_kinematics_and_collision_preview"
                    if joint_trajectory
                    else "simulation_configuration_only"
                ),
                workstation_revision=station["revision"],
                simulation_id=simulation_id,
            )
        else:
            raise Rejected("INVALID_PROFILE_KIND", 422)
        # Verification creates a new immutable revision, never mutates an active snapshot.
        profile = dict(
            profile,
            revision=profile["revision"] + 1,
            status="verified",
            verification=proof,
        )
        self.database.save_profile(kind, profile)
        if kind == "manipulations":
            simulation = dict(
                id=simulation_id,
                created_ns=time.time_ns(),
                passed=True,
                scope=proof["scope"],
                manipulation=dict(
                    id=profile["id"],
                    name=profile["name"],
                    revision=profile["revision"],
                    grasp_m=profile["grasp_m"],
                    approach_m=profile["approach_m"],
                ),
                object=dict(
                    id=obj["id"],
                    name=obj["name"],
                    revision=obj["revision"],
                    dimensions_mm=obj["dimensions_mm"],
                ),
                workstation=dict(
                    id=station["id"],
                    name=station["name"],
                    revision=station["revision"],
                    model=station["model"],
                    tool=station["tool"],
                ),
                phases=["home", "approach", "pick", "transfer", "place", "home"],
                joint_trajectory=joint_trajectory,
            )
            self.database.set_setting("last_simulation", simulation)
            self.database.event(
                "SimulationValidationCompleted",
                dict(
                    simulation_id=simulation_id,
                    manipulation_id=profile["id"],
                    passed=True,
                    scope=simulation["scope"],
                ),
            )
        return dict(passed=True, profile=profile, simulation=simulation, **proof)

    def _start_simulation_playback(self, simulation_id, trajectory):
        if not trajectory or not trajectory.get("frames"):
            return
        if trajectory.get("joint_names") != self._joint_state_value()["names"]:
            raise Rejected("JOINT_STATE_MODEL_MISMATCH", 422)
        self.simulation_playback = {
            "simulation_id": simulation_id,
            "state": "playing",
            "trajectory": trajectory,
            "frame_index": 0,
            "frame_count": len(trajectory["frames"]),
            "next_frame": time.monotonic(),
        }
        self.database.event(
            "SimulationPlaybackStarted", {"simulation_id": simulation_id}
        )

    def _simulation_joint_trajectory(self, station):
        model_id = station.get("robot_model_id")
        model_version = station.get("robot_model_version")
        if not model_id or not model_version:
            return None
        from .mujoco_engine import MuJoCoRobot, SimulationError, rrt_connect

        try:
            record = self.robot_models.get(model_id, model_version)
            if (
                record["report"].get("mujoco") != "passed"
                or record["report"].get("reference_validation") != "passed"
            ):
                raise Rejected("ROBOT_MODEL_NOT_VALIDATED")
            robot = MuJoCoRobot(
                self.robot_models.root / model_id / model_version,
                record["manifest"],
            )
            zero = [
                min(max(0.0, joint["lower"]), joint["upper"])
                for joint in record["manifest"]["joints"]
            ]
            waypoints = [zero]
            for index, joint in enumerate(record["manifest"]["joints"]):
                span = joint["upper"] - joint["lower"]
                candidate = list(zero)
                candidate[index] = min(joint["upper"], zero[index] + min(0.18, span * 0.08))
                if not robot.collision_free(candidate):
                    candidate[index] = max(joint["lower"], zero[index] - min(0.18, span * 0.08))
                if not robot.collision_free(candidate):
                    raise Rejected("SIMULATION_PATH_COLLISION")
                waypoints.append(candidate)
            waypoints.append(zero)
            trajectory = [waypoints[0]]
            for start, goal in zip(waypoints, waypoints[1:]):
                segment = rrt_connect(start, goal, robot.limits, robot.collision_free)
                trajectory.extend(segment[1:])
            return {
                "source": "planned",
                "model_id": model_id,
                "model_version": model_version,
                "joint_names": robot.names,
                "frames": trajectory,
                "controller_interpolation": False,
                "safety_authority": False,
            }
        except RobotModelError as error:
            raise Rejected(error.code, 422) from error
        except SimulationError as error:
            raise Rejected(error.code, 422) from error

    def _start_job(self, p):
        if self.database.setting("maintenance", False):
            raise Rejected("MAINTENANCE_MODE")
        station = self.workstation()
        obj = self.database.profile("objects", p["object_id"])
        if self.database.profile_archived("objects", obj["id"]):
            raise Rejected("PROFILE_ARCHIVED", 409)
        manipulation = self.database.profile("manipulations", p["manipulation_id"])
        if obj["status"] != "verified" or manipulation["status"] != "verified":
            raise Rejected("PROFILE_NOT_VERIFIED")
        if (manipulation["object_id"], manipulation["object_revision"]) != (
            obj["id"],
            obj["revision"],
        ):
            raise Rejected("OBJECT_PROFILE_CHANGED")
        if (manipulation["workstation_id"], manipulation["workstation_revision"]) != (
            station["id"],
            station["revision"],
        ):
            raise Rejected("WORKSTATION_CHANGED")
        count = p.get("count", 3)
        if type(count) is not int or not 1 <= count <= 30:
            raise Rejected("INVALID_COUNT", 422)
        fault = p.get("fault") or None
        if fault not in (None, "camera", "grip", "place", "disconnect"):
            raise Rejected("INVALID_FAULT", 422)
        grid = PalletGrid(**self.database.setting("pallet"))
        grid.validate()
        if count > grid.capacity:
            raise Rejected("DESTINATION_FULL")
        # Validate footprint clearance even though physical collision checks are unavailable.
        if (
            grid.columns > 1
            and grid.spacing_m[0] * 1000
            < obj["dimensions_mm"][0] + obj["tolerances_mm"][0]
        ):
            raise Rejected("PALLET_CLEARANCE")
        if (
            grid.rows > 1
            and grid.spacing_m[1] * 1000
            < obj["dimensions_mm"][1] + obj["tolerances_mm"][1]
        ):
            raise Rejected("PALLET_CLEARANCE")
        id = str(uuid4())
        snapshot = dict(
            object=obj,
            manipulation=manipulation,
            workstation=station,
            pallet=asdict(grid),
            count=count,
            fault=fault,
        )
        self.db.execute(
            "INSERT INTO jobs VALUES(?, 'running',?,?,NULL)",
            (id, json.dumps(snapshot), time.time()),
        )
        self.active = dict(
            id=id,
            phase="starting",
            pause=False,
            stop=False,
            shutdown=False,
            verified=0,
            scene=None,
        )
        self.job_thread = threading.Thread(
            target=self._run_job, args=(id, snapshot), daemon=True
        )
        self.job_thread.start()
        return {"job_id": id}

    def _run_job(self, id, snapshot, resume_world=None):
        try:
            self._execute_job(id, snapshot, resume_world)
        except Exception as error:
            # Even filesystem/startup failures must release the worker into review.
            with self.lock, self.db:
                self.db.execute(
                    "UPDATE jobs SET state='review',reason=? WHERE id=?",
                    (type(error).__name__, id),
                )
                self.active = None
                self._bump(
                    "RunFinished",
                    dict(job_id=id, state="review", reason=type(error).__name__),
                )

    def _execute_job(self, id, snapshot, resume_world=None):
        output = self.data / "runs" / id
        output.mkdir(parents=True, exist_ok=True)
        store = MoveAllStore(output / "moveall.sqlite3")
        world = resume_world
        cursor = (
            store.events()[-1]["sequence"] if resume_world and store.events() else 0
        )
        result_state = "review"
        reason = None
        try:
            if world is None and self.dora:
                from .dora_bridge import DoraCell

                world = DoraCell(snapshot, output)
            world = world or SimulatedCell(
                parts=[
                    Part(
                        f"part-{i+1}",
                        snapshot["object"]["id"],
                        (0.1 + i * 0.06, 0.1, 0.1),
                    )
                    for i in range(snapshot["count"])
                ],
                fault=snapshot["fault"],
            )
            world.model_revision = snapshot["workstation"]["model"]
            world.calibration_revision = snapshot["workstation"]["calibration"]
            request = MoveAllRequest(
                id,
                id,
                object_type=snapshot["object"]["id"],
                model_revision=world.model_revision,
                calibration_revision=world.calibration_revision,
            )
            engine = MoveAll(store, world, world)
            for phase in engine.iter_run(
                request,
                PalletGrid(**snapshot["pallet"]),
                verified_resume=resume_world is not None,
            ):
                with self.lock:
                    self.active["phase"] = phase
                    should_stop = (
                        self.active["stop"]
                        or self.active["shutdown"]
                        or self.closing.is_set()
                    )
                if should_stop:
                    store.stop("STOP_REQUESTED")
                    reason = "STOP_REQUESTED"
                    break
                if phase == "cycle_boundary":
                    while True:
                        with self.lock, self.db:
                            if (
                                not self.active["pause"]
                                or self.active["stop"]
                                or self.closing.is_set()
                            ):
                                break
                            self.active["phase"] = "paused"
                            self.db.execute(
                                "UPDATE jobs SET state='paused' WHERE id=?", (id,)
                            )
                        self.closing.wait(0.05)
                    with self.lock:
                        if self.active["stop"] or self.closing.is_set():
                            store.stop("STOP_REQUESTED")
                            reason = "STOP_REQUESTED"
                            break
                        self.active["phase"] = phase
                events = store.events(cursor)
                with self.lock, self.db:
                    for event in events:
                        cursor = event["sequence"]
                        self.database.event(
                            event["type"], dict(job_id=id, **event["payload"])
                        )
                        if event["type"] == "SceneCaptured":
                            self.active["scene"] = event["payload"]
                        if event["type"] == "PartTransferred":
                            self.active["verified"] += 1
                self.closing.wait(self.interval)
            result_state = store.state()
            report = store.report()
            if result_state == "review" and reason is None:
                faults = [
                    e for e in report["events"] if e["type"] == "TaskReviewRequired"
                ]
                reason = (
                    faults[-1]["payload"].get("code") if faults else "REVIEW_REQUIRED"
                )
            (output / "moveall.json").write_text(
                json.dumps(report, indent=2), encoding="utf-8"
            )
            from estun_platform.recording import export_moveall

            if (output / "moveall.mcap").exists():
                (output / "moveall.mcap").rename(
                    output / f"moveall-{time.time_ns()}.mcap"
                )
            export_moveall(report, output / "moveall.mcap")
            # The simulated world is evidence for service-side review, never physical truth.
            (output / "simulation.json").write_text(
                json.dumps(world.capture().payload()), encoding="utf-8"
            )
        except Exception as error:
            reason = type(error).__name__
            result_state = "review"
        finally:
            store.close()
            with self.lock, self.db:
                if result_state == "review" and world is not None:
                    self.review_worlds[id] = world
                elif world is not None and hasattr(world, "close"):
                    world.close()
                self.db.execute(
                    "UPDATE jobs SET state=?,reason=? WHERE id=?",
                    (result_state, reason, id),
                )
                self.active = None
                self._bump(
                    "RunFinished", dict(job_id=id, state=result_state, reason=reason)
                )

    def _review(self, action, p):
        if self.active:
            raise Rejected("WORKSTATION_BUSY")
        job = self.db.execute(
            "SELECT * FROM jobs WHERE id=?", (p["job_id"],)
        ).fetchone()
        if not job or job["state"] != "review":
            raise Rejected("NO_REVIEW_TASK")
        root = self.data / "runs" / job["id"]
        if action in ("review.inspect", "review.continue"):
            report = (
                json.loads((root / "moveall.json").read_text(encoding="utf-8"))
                if (root / "moveall.json").exists()
                else None
            )
            scene = (
                json.loads((root / "simulation.json").read_text(encoding="utf-8"))
                if (root / "simulation.json").exists()
                else None
            )
            world = self.review_worlds.get(job["id"])
            can_continue = False
            if world is not None:
                store = MoveAllStore(root / "moveall.sqlite3")
                try:
                    MoveAll(store, world, world).reconcile()
                    fresh = world.capture()
                    fresh.validate()
                    scene = fresh.payload()
                    report = store.report()
                    snapshot = json.loads(job["snapshot"])
                    verified = {
                        r["part_id"]: r["slot"]
                        for r in report["transfers"]
                        if r["state"] == "verified"
                    }
                    expected = {f"part-{i+1}" for i in range(snapshot["count"])} - set(
                        verified
                    )
                    can_continue = (
                        fresh.held_part is None
                        and all(r["state"] == "verified" for r in report["transfers"])
                        and not store.db.execute(
                            "SELECT 1 FROM commands WHERE state!='complete'"
                        ).fetchone()
                        and {p.part_id for p in fresh.source} == expected
                        and dict(fresh.destinations)
                        == {slot: part for part, slot in verified.items()}
                        and fresh.model_revision == snapshot["workstation"]["model"]
                        and fresh.calibration_revision
                        == snapshot["workstation"]["calibration"]
                    )
                except Exception:
                    can_continue = False
                finally:
                    store.close()
            if action == "review.continue":
                if not can_continue:
                    raise Rejected("FRESH_ADAPTER_RECONCILIATION_REQUIRED")
                self.active = dict(
                    id=job["id"],
                    phase="starting",
                    pause=False,
                    stop=False,
                    shutdown=False,
                    verified=len(verified),
                    scene=scene,
                )
                self.db.execute(
                    "UPDATE jobs SET state='running',reason=NULL WHERE id=?",
                    (job["id"],),
                )
                self.review_worlds.pop(job["id"], None)
                self.job_thread = threading.Thread(
                    target=self._run_job, args=(job["id"], snapshot, world), daemon=True
                )
                self.job_thread.start()
                return {"job_id": job["id"]}
            self.database.event("ReviewInspected", dict(job_id=job["id"]))
            return dict(
                report=report,
                scene=scene,
                can_continue=can_continue,
                reason=(
                    None if can_continue else "FRESH_ADAPTER_RECONCILIATION_REQUIRED"
                ),
            )
        if action == "review.cancel":
            world = self.review_worlds.pop(job["id"], None)
            if world is not None and hasattr(world, "close"):
                world.close()
            self.db.execute(
                "UPDATE jobs SET state='cancelled' WHERE id=?", (job["id"],)
            )
            self.database.event("TaskCancelled", dict(job_id=job["id"]))
            return {}
        if action == "review.continue":
            raise Rejected("FRESH_ADAPTER_RECONCILIATION_REQUIRED")
        raise Rejected("UNKNOWN_ACTION", 422)
