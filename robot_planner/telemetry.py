"""Supervise the installed Dora telemetry graph without blocking robot control."""

from __future__ import annotations

import json
import os
from pathlib import Path
import secrets
import socket
import subprocess
import sys
import threading
import time

import yaml

class TelemetrySupervisor:
    """Publish the latest complete joint state through Dora and Foxglove."""

    STARTUP_TIMEOUT_SECONDS = 30.0
    STALE_SECONDS = 3.0
    RESTART_SECONDS = 5.0
    LOG_LIMIT_BYTES = 5 * 1024 * 1024
    LOG_BACKUPS = 3

    def __init__(self, data: Path, model_root: Path, workstation, tool_profile=None):
        self.data = data
        self.model_root = model_root
        self.runtime = data / "telemetry"
        self.runtime.mkdir(parents=True, exist_ok=True)
        self.status_path = self.runtime / "foxglove-status.json"
        self.graph_path = self.runtime / "dataflow.yml"
        self.log_path = self.runtime / "dora-telemetry.log"
        self.lock = threading.RLock()
        self.latest = None
        self.process = None
        self.error_code = None
        self.port_available = False
        self.model_id = workstation.get("robot_model_id")
        self.model_version = workstation.get("robot_model_version")
        self.tool_profile = dict(tool_profile) if tool_profile else None
        self.started_monotonic = None
        self.restart_count = 0
        self.start_count = 0
        self.token = secrets.token_urlsafe(32)
        self.closing = threading.Event()
        self.restart_requested = threading.Event()
        self.listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.listener.bind(("127.0.0.1", 0))
        self.listener.listen(4)
        self.listener.settimeout(0.5)
        self.port = self.listener.getsockname()[1]
        self.server_thread = threading.Thread(target=self._serve, daemon=True)
        self.manager_thread = threading.Thread(target=self._manage, daemon=True)
        self.server_thread.start()
        self.manager_thread.start()

    def publish(self, state):
        with self.lock:
            self.latest = dict(state)

    def configure(self, workstation, tool_profile=None):
        revision = (
            workstation.get("robot_model_id"),
            workstation.get("robot_model_version"),
            (tool_profile or {}).get("id"),
            (tool_profile or {}).get("revision"),
        )
        with self.lock:
            current = (
                self.model_id,
                self.model_version,
                (self.tool_profile or {}).get("id"),
                (self.tool_profile or {}).get("revision"),
            )
            if revision == current:
                return
            self.model_id, self.model_version = revision[:2]
            self.tool_profile = dict(tool_profile) if tool_profile else None
        self.restart()

    def restart(self):
        self.error_code = None
        self.restart_requested.set()

    def status(self):
        payload = {}
        try:
            payload = json.loads(self.status_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            pass
        process_running = self.process is not None and self.process.poll() is None
        state = payload.get("state") if process_running else None
        last_message_ns = payload.get("last_message_ns")
        last_message_age_ms = (
            max(0, (time.time_ns() - last_message_ns) // 1_000_000)
            if isinstance(last_message_ns, int)
            else None
        )
        joint_stream_ready = bool(
            isinstance(payload.get("last_sequence"), int)
            and last_message_age_ms is not None
            and last_message_age_ms <= int(self.STALE_SECONDS * 1000)
        )
        if state == "running" and not (joint_stream_ready and self.port_available):
            state = "degraded"
        if state not in ("starting", "running", "degraded"):
            state = "degraded" if self.error_code else "stopped"
        with self.lock:
            latest = self.latest or {}
            model_id, model_version = self.model_id, self.model_version
        return {
            "state": state,
            "host": "0.0.0.0",
            "port": 8765,
            "model_id": model_id,
            "model_version": model_version,
            "active_model": model_id,
            "last_sequence": payload.get("last_sequence", latest.get("sequence")),
            "last_message_ns": last_message_ns,
            "last_message_age_ms": last_message_age_ms,
            "last_age_ms": last_message_age_ms,
            "joint_stream_ready": joint_stream_ready,
            "startup_phase": payload.get(
                "startup_phase", "loading_model" if state == "starting" else None
            ),
            "restart_count": self.restart_count,
            "fresh": joint_stream_ready and self.port_available,
            "error_code": (
                payload.get("error_code")
                or self.error_code
                or ("FOXGLOVE_HEARTBEAT_STALE" if state == "degraded" else None)
            ),
        }

    def close(self):
        self.closing.set()
        self.restart_requested.set()
        self._stop_process()
        try:
            self.listener.close()
        except OSError:
            pass
        self.manager_thread.join(timeout=5)
        self.server_thread.join(timeout=2)

    def _serve(self):
        while not self.closing.is_set():
            try:
                connection, _ = self.listener.accept()
            except (TimeoutError, OSError):
                continue
            threading.Thread(
                target=self._serve_connection, args=(connection,), daemon=True
            ).start()

    def _serve_connection(self, connection):
        try:
            connection.settimeout(5)
            with connection, connection.makefile("rwb") as stream:
                hello = json.loads(stream.readline(4096))
                if not secrets.compare_digest(hello.get("token", ""), self.token):
                    return
                stream.write(b'{"accepted":true}\n')
                stream.flush()
                connection.settimeout(None)
                while not self.closing.is_set() and (line := stream.readline(4096)):
                    request = json.loads(line)
                    if request.get("operation") != "latest":
                        reply = {"error": "UNKNOWN_OPERATION"}
                    else:
                        with self.lock:
                            reply = {"payload": self.latest}
                    stream.write((json.dumps(reply) + "\n").encode("utf-8"))
                    stream.flush()
        except (OSError, ValueError):
            return

    def _model_directory(self):
        with self.lock:
            if not self.model_id or not self.model_version:
                return None
            directory = self.model_root / self.model_id / self.model_version
        return directory if (directory / "robot.urdf").is_file() else None

    def _write_graph(self):
        executable = str(Path(sys.executable).resolve())
        model_directory = self._model_directory()
        common = {
            "RP_MODEL_ID": self.model_id or "unconfigured",
            "RP_MODEL_VERSION": self.model_version or "unconfigured",
        }
        graph = {
            "nodes": [
                {
                    "id": "planner_joint_source",
                    "path": executable,
                    "args": "-m estun_platform.robot_state_graph joint_state_source",
                    "env": {
                        **common,
                        "RP_PORT": str(self.port),
                        "RP_TOKEN": self.token,
                    },
                    "inputs": {"tick": "dora/timer/millis/50"},
                    "outputs": ["joint_state"],
                },
                {
                    "id": "mujoco_simulator",
                    "path": executable,
                    "args": "-m estun_platform.robot_state_graph mujoco_simulator",
                    "env": {
                        **common,
                        "RP_MODEL_DIR": str(model_directory or ""),
                        "RP_TOOL_PROFILE_JSON": json.dumps(
                            self.tool_profile, separators=(",", ":")
                        )
                        if self.tool_profile
                        else "",
                    },
                    "inputs": {"joint_state": "planner_joint_source/joint_state"},
                    "outputs": ["state"],
                },
                {
                    "id": "foxglove_bridge",
                    "path": executable,
                    "args": "-m estun_platform.robot_state_graph foxglove_bridge",
                    "env": {
                        **common,
                        "RP_MODEL_DIR": str(model_directory or ""),
                        "RP_TOOL_PROFILE_JSON": json.dumps(
                            self.tool_profile, separators=(",", ":")
                        )
                        if self.tool_profile
                        else "",
                        "RP_STATUS_PATH": str(self.status_path.resolve()),
                        "RP_FOXGLOVE_HOST": "0.0.0.0",
                        "RP_FOXGLOVE_PORT": "8765",
                    },
                    "inputs": {"state": "mujoco_simulator/state"},
                },
            ]
        }
        self.graph_path.write_text(
            yaml.safe_dump(graph, sort_keys=False), encoding="utf-8"
        )

    def _start_process(self):
        self.status_path.unlink(missing_ok=True)
        self._write_graph()
        self._rotate_log()
        root = Path(__file__).resolve().parents[1]
        environment = dict(os.environ, PYTHONPATH=str(root))
        log = self.log_path.open("ab", buffering=0)
        try:
            self.process = subprocess.Popen(
                [
                    sys.executable,
                    "-c",
                    "from dora_cli import py_main; py_main()",
                    "run",
                    str(self.graph_path.resolve()),
                ],
                cwd=self.runtime,
                env=environment,
                stdin=subprocess.DEVNULL,
                stdout=log,
                stderr=subprocess.STDOUT,
                creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
            )
        except Exception:
            log.close()
            raise
        self._process_log = log
        self.started_monotonic = time.monotonic()
        if self.start_count:
            self.restart_count += 1
        self.start_count += 1

    def _rotate_log(self):
        try:
            if not self.log_path.is_file() or self.log_path.stat().st_size < self.LOG_LIMIT_BYTES:
                return
            oldest = self.log_path.with_name(
                f"{self.log_path.name}.{self.LOG_BACKUPS}"
            )
            oldest.unlink(missing_ok=True)
            for index in range(self.LOG_BACKUPS - 1, 0, -1):
                source = self.log_path.with_name(f"{self.log_path.name}.{index}")
                if source.exists():
                    source.replace(
                        self.log_path.with_name(f"{self.log_path.name}.{index + 1}")
                    )
            self.log_path.replace(self.log_path.with_name(f"{self.log_path.name}.1"))
        except OSError:
            return

    @staticmethod
    def _probe_websocket():
        try:
            from websockets.sync.client import connect

            with connect(
                "ws://127.0.0.1:8765",
                subprotocols=["foxglove.sdk.v1"],
                open_timeout=0.5,
                close_timeout=0.2,
            ):
                return True
        except Exception:
            return False

    def _stop_process(self):
        process = self.process
        self.process = None
        if process and process.poll() is None:
            if os.name == "nt":
                subprocess.run(
                    ["taskkill.exe", "/PID", str(process.pid), "/T", "/F"],
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    check=False,
                    creationflags=subprocess.CREATE_NO_WINDOW,
                )
            else:
                process.terminate()
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=5)
        log = getattr(self, "_process_log", None)
        if log:
            log.close()
            self._process_log = None

    def _manage(self):
        delay = 1.0
        while not self.closing.is_set():
            try:
                self._start_process()
                delay = 1.0
                last_probe = 0.0
                while not self.closing.wait(0.5):
                    now = time.monotonic()
                    if now - last_probe >= 1.0:
                        self.port_available = self._probe_websocket()
                        last_probe = now
                    payload = {}
                    try:
                        payload = json.loads(
                            self.status_path.read_text(encoding="utf-8")
                        )
                    except (OSError, ValueError):
                        pass
                    last_message_ns = payload.get("last_message_ns")
                    if self.port_available and isinstance(last_message_ns, int):
                        self.error_code = None
                    if isinstance(last_message_ns, int) and (
                        time.time_ns() - last_message_ns
                        > int(self.RESTART_SECONDS * 1_000_000_000)
                    ):
                        self.error_code = "FOXGLOVE_HEARTBEAT_STALE"
                        break
                    if (
                        not isinstance(last_message_ns, int)
                        and self.started_monotonic is not None
                        and now - self.started_monotonic > self.STARTUP_TIMEOUT_SECONDS
                    ):
                        self.error_code = "FOXGLOVE_STARTUP_TIMEOUT"
                        break
                    if self.restart_requested.is_set() or self.process.poll() is not None:
                        break
                if self.process and self.process.poll() not in (None, 0):
                    self.error_code = "DORA_TELEMETRY_STOPPED"
            except Exception:
                self.error_code = "DORA_TELEMETRY_START_FAILED"
            finally:
                self.port_available = False
                self._stop_process()
                self.restart_requested.clear()
            if not self.closing.is_set():
                self.closing.wait(delay)
                delay = min(delay * 2, 30.0)
