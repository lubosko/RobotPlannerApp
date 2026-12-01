"""Inbound, fail-closed ESTUN socket protocol for bounded robot skills."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import json
import socket
import threading
import time
from typing import Callable
from uuid import uuid4

from .robot_link import RobotLinkError, SKILLS, _number, validate_skill_parameters as _validate_skill_parameters
from .link_codecs import BracketSplitter, CodecError, Hello, Status, parse_frame, format_reply
from .link_v2 import V2Session, telemetry_record, PROTOCOL as V2_PROTOCOL


PROTOCOL = "RobotPlanner.ESTUN.v1"
HANDSHAKE_TIMEOUT_S = 10.0
COMMAND_HEARTBEAT_TIMEOUT_S = 5.0
CHANNELS = ("command", "telemetry")


class EstunProtocolError(RobotLinkError):
    pass


def validate_skill_parameters(skill: str, params: dict) -> None:
    return _validate_skill_parameters(skill, params, EstunProtocolError)


@dataclass(frozen=True)
class SkillResult:
    command_id: str
    sequence: int
    state: str
    controller_state: str
    detail: str | None = None

    def as_dict(self) -> dict:
        return {
            "schema": "SkillResult.v1",
            "command_id": self.command_id,
            "sequence": self.sequence,
            "state": self.state,
            "controller_state": self.controller_state,
            "detail": self.detail,
        }


class _Channel:
    def __init__(self, connection: socket.socket, address: tuple, name: str):
        self.connection = connection
        self.address = address
        self.name = name
        self.lock = threading.Lock()
        self.last_message_ns = time.time_ns()
        self.last_sequence = -1
        self.features: list[str] = []

    def send(self, payload: dict):
        encoded = json.dumps(payload, separators=(",", ":"), allow_nan=False).encode()
        if len(encoded) > 64 * 1024:
            raise EstunProtocolError("ESTUN_FRAME_TOO_LARGE")
        with self.lock:
            self.connection.sendall(encoded + b"\n")

    def close(self):
        try:
            self.connection.shutdown(socket.SHUT_RDWR)
        except OSError:
            pass
        self.connection.close()


class EstunSocketServer:
    """Accept controller-initiated command and telemetry connections.

    The server never exposes arbitrary joint or Cartesian motion. Only the
    bounded skills in ``SKILLS`` can cross this boundary.
    """

    def __init__(
        self,
        on_telemetry: Callable[[dict], None],
        on_event: Callable[[str, dict], None] | None = None,
        motion_authorizer: Callable[[], bool] | None = None,
        commissioning_authorizer: Callable[[str, dict], bool] | None = None,
        sequence_store: tuple[Callable[[], int], Callable[[int], None]] | None = None,
    ):
        self.on_telemetry = on_telemetry
        self.on_event = on_event or (lambda _kind, _payload: None)
        self.motion_authorizer = motion_authorizer or (lambda: False)
        self.commissioning_authorizer = commissioning_authorizer or (
            lambda _skill, _params: False
        )
        self.lock = threading.RLock()
        self.closing = threading.Event()
        self.listeners: list[socket.socket] = []
        self.threads: list[threading.Thread] = []
        self.channels: dict[str, _Channel] = {}
        self.pending: dict[str, tuple[threading.Event, dict | None]] = {}
        self.completed: dict[str, dict] = {}
        self.uncertain: set[str] = set()
        self.v1_commands: dict[str, dict] = {}
        self.command_execution_active = False
        self.sequence = 0
        self.v2_events = []
        self.sequence_store = sequence_store
        self.sequence_lock = threading.Lock()
        # Only the dispatch caller saves sequences. The reader may share an
        # application DB lock with that caller and must never invoke the store.
        deferred_store = (sequence_store[0], lambda _value: None) if sequence_store else None
        self.v2 = V2Session(deferred_store, lambda kind, payload: self.v2_events.append((kind, payload)))
        self.persisted_sequence = self.v2.sequence
        self.config = {
            "enabled": False,
            "bind_host": "0.0.0.0",
            "command_port": 9100,
            "telemetry_port": 9101,
            "expected_robot_ip": None,
            "robot_id": None,
        }
        self.error_code = None
        self.delivery_condition = threading.Condition()
        self.delivery_queue = deque()
        self.delivery_limit = 1024
        self.delivery_thread = threading.Thread(target=self._deliver_v2, daemon=True)
        self.delivery_thread.start()

    def _queue_v2(self, callback, *args):
        with self.delivery_condition:
            if self.closing.is_set():
                return
            if len(self.delivery_queue) >= self.delivery_limit:
                for index, (queued_callback, _) in enumerate(self.delivery_queue):
                    if queued_callback == self.on_telemetry:
                        del self.delivery_queue[index]
                        break
                else:
                    if callback == self.on_telemetry:
                        return
                    raise EstunProtocolError("ESTUN_APPLICATION_QUEUE_FULL")
            self.delivery_queue.append((callback, args))
            self.delivery_condition.notify()

    def _deliver_v2(self):
        while True:
            with self.delivery_condition:
                self.delivery_condition.wait_for(lambda: self.closing.is_set() or self.delivery_queue)
                if self.closing.is_set():
                    self.delivery_queue.clear()
                    return
                callback, args = self.delivery_queue.popleft()
            try:
                callback(*args)
            except Exception:
                # Application failures must not stop subsequent deliveries.
                pass
            try:
                self._flush_v2_events()
            except EstunProtocolError:
                pass

    @staticmethod
    def validate_controller_config(controller: dict) -> dict:
        host = str(controller.get("host", "192.168.6.63")).strip()
        command_port = controller.get("command_port") or controller.get("port") or 9100
        telemetry_port = controller.get("telemetry_port") or 9101
        if type(command_port) is not int or not 1 <= command_port <= 65535:
            raise EstunProtocolError("INVALID_CONTROLLER_PORT")
        if type(telemetry_port) is not int or not 1 <= telemetry_port <= 65535:
            raise EstunProtocolError("INVALID_CONTROLLER_PORT")
        if command_port == telemetry_port:
            raise EstunProtocolError("ESTUN_PORTS_MUST_DIFFER")
        protocol = str(controller.get("protocol", "")).strip()
        robot_code = controller.get("robot_code")
        if robot_code is not None and type(robot_code) is not int:
            raise EstunProtocolError("INVALID_CONTROLLER_ROBOT_CODE")
        return {
            **({"robot_code": robot_code} if robot_code is not None else {}),
            "host": host,
            "socket_peer_ip": str(
                controller.get("socket_peer_ip") or host
            ).strip(),
            "bind_host": str(controller.get("bind_host") or "0.0.0.0"),
            "command_port": command_port,
            "telemetry_port": telemetry_port,
            "protocol": protocol or "RobotPlanner.ESTUN.v1",
            "robot_id": str(controller.get("robot_id") or "ESTUN-ER7"),
            "listen_enabled": bool(controller.get("listen_enabled", False)),
            "access_mode": "commissioned_skills_only",
        }

    def configure(self, workstation: dict):
        controller = workstation.get("controller") or {}
        new_config = {
            "enabled": workstation.get("adapter") == "estun_socket"
            and bool(controller.get("listen_enabled")),
            "bind_host": str(controller.get("bind_host") or "0.0.0.0"),
            "command_port": int(controller.get("command_port") or 9100),
            "telemetry_port": int(controller.get("telemetry_port") or 9101),
            "expected_robot_ip": (
                controller.get("socket_peer_ip") or controller.get("host") or None
            ),
            "robot_id": controller.get("robot_id") or None,
            "robot_code": controller.get("robot_code"),
            "joint_binding": workstation.get("joint_binding"),
            "pick_model_frame": workstation.get("pick_model_frame"),
        }
        for key in ("command_port", "telemetry_port"):
            if not 1 <= new_config[key] <= 65535:
                raise EstunProtocolError("INVALID_CONTROLLER_PORT")
        if new_config["command_port"] == new_config["telemetry_port"]:
            raise EstunProtocolError("ESTUN_PORTS_MUST_DIFFER")
        with self.lock:
            changed = new_config != self.config
            self.config = new_config
        if changed:
            self.restart()

    def restart(self):
        self._stop_listeners()
        with self.lock:
            self.error_code = None
            enabled = self.config["enabled"]
        if not enabled or self.closing.is_set():
            return
        for channel, port in (
            ("command", self.config["command_port"]),
            ("telemetry", self.config["telemetry_port"]),
        ):
            thread = threading.Thread(
                target=self._listen, args=(channel, port), daemon=True
            )
            self.threads.append(thread)
            thread.start()

    def close(self):
        self.closing.set()
        with self.delivery_condition:
            self.delivery_condition.notify_all()
        self._stop_listeners()
        for thread in self.threads:
            thread.join(timeout=2)

    def _stop_listeners(self):
        with self.lock:
            listeners, self.listeners = self.listeners, []
            channels, self.channels = list(self.channels.values()), {}
            self.v2.disconnected()
            for event, _ in self.pending.values():
                event.set()
        for listener in listeners:
            listener.close()
        for channel in channels:
            channel.close()

    def _listen(self, expected_channel: str, port: int):
        listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            listener.bind((self.config["bind_host"], port))
            listener.listen(2)
            listener.settimeout(0.5)
            with self.lock:
                self.listeners.append(listener)
            while not self.closing.is_set() and self.config["enabled"]:
                try:
                    connection, address = listener.accept()
                except socket.timeout:
                    continue
                except OSError:
                    break
                threading.Thread(
                    target=self._connection,
                    args=(connection, address, expected_channel),
                    daemon=True,
                ).start()
        except OSError:
            with self.lock:
                self.error_code = "ESTUN_LISTEN_FAILED"
            self.on_event("EstunSocketListenFailed", {"channel": expected_channel, "port": port})
        finally:
            listener.close()

    def _connection(self, connection, address, expected_channel):
        accepted_ns = time.monotonic_ns()
        buffer = bytearray()
        connection.settimeout(HANDSHAKE_TIMEOUT_S)
        channel = None
        try:
            expected_ip = self.config.get("expected_robot_ip")
            if expected_ip and address[0] != expected_ip:
                raise EstunProtocolError("ESTUN_UNEXPECTED_PEER")
            while not buffer or not buffer.strip(b" \r\n"):
                try:
                    chunk = connection.recv(4096)
                except socket.timeout as error:
                    raise EstunProtocolError("ESTUN_HANDSHAKE_TIMEOUT") from error
                if not chunk:
                    raise EstunProtocolError("ESTUN_CONNECTION_LOST")
                buffer.extend(chunk)
                if len(buffer) > 64 * 1024:
                    raise EstunProtocolError("ESTUN_FRAME_TOO_LARGE")
            if buffer.lstrip(b" \r\n").startswith(b"["):
                self._connection_v2(connection, address, expected_channel, bytes(buffer))
                return
            hello = self._read(connection, buffer)
            if hello is None:
                raise EstunProtocolError("ESTUN_HANDSHAKE_TIMEOUT")
            if (
                hello.get("schema") != PROTOCOL
                or hello.get("type") != "hello"
                or hello.get("channel") != expected_channel
            ):
                raise EstunProtocolError("ESTUN_HANDSHAKE_REJECTED")
            expected_robot = self.config.get("robot_id")
            if expected_robot and hello.get("robot_id") != expected_robot:
                raise EstunProtocolError("ESTUN_ROBOT_ID_MISMATCH")
            features = hello.get("features") if isinstance(hello.get("features"), list) else []
            supports_heartbeat = (
                expected_channel == "command" and "server_heartbeat_v1" in features
            )
            channel = _Channel(connection, address, expected_channel)
            channel.features = [item for item in features if isinstance(item, str)]
            with self.lock:
                old = self.channels.get(expected_channel)
                self.channels[expected_channel] = channel
            if old:
                old.close()
            channel.send(
                {
                    "schema": PROTOCOL,
                    "type": "hello_ack",
                    "channel": expected_channel,
                    "server_time_ns": time.time_ns(),
                }
            )
            self.on_event("EstunSocketConnected", {"channel": expected_channel, "peer": address[0]})
            connection.settimeout(1.0)
            next_heartbeat_ns = time.monotonic_ns() + 1_000_000_000
            while not self.closing.is_set():
                with self.lock:
                    command_execution_active = self.command_execution_active
                if supports_heartbeat and not command_execution_active:
                    if time.time_ns() - channel.last_message_ns > COMMAND_HEARTBEAT_TIMEOUT_S * 1_000_000_000:
                        raise EstunProtocolError("ESTUN_HEARTBEAT_STALE")
                    if time.monotonic_ns() >= next_heartbeat_ns:
                        channel.send({"schema": PROTOCOL, "type": "heartbeat"})
                        next_heartbeat_ns = time.monotonic_ns() + 1_000_000_000
                try:
                    message = self._read(connection, buffer)
                except socket.timeout:
                    continue
                if message is None:
                    continue
                channel.last_message_ns = time.time_ns()
                self._message(expected_channel, message)
        except (OSError, ValueError, json.JSONDecodeError, EstunProtocolError) as error:
            code = error.code if isinstance(error, EstunProtocolError) else "ESTUN_CONNECTION_LOST"
            self.on_event(
                "EstunSocketDisconnected",
                {
                    "channel": expected_channel,
                    "code": code,
                    "peer": address[0],
                    "handshake_completed": channel is not None,
                    "connection_age_ms": round(
                        (time.monotonic_ns() - accepted_ns) / 1_000_000, 1
                    ),
                    "handshake_buffered_bytes": len(buffer) if channel is None else None,
                    "last_message_age_ms": (
                        max(0.0, (time.time_ns() - channel.last_message_ns) / 1_000_000)
                        if channel else None
                    ),
                    "last_sequence": channel.last_sequence if channel else None,
                    "features": list(channel.features) if channel else [],
                },
            )
        finally:
            if channel:
                with self.lock:
                    was_current = self.channels.get(expected_channel) is channel
                    if was_current:
                        self.channels.pop(expected_channel, None)
                        if expected_channel == "command":
                            self.command_execution_active = False
                    telemetry = (
                        self.channels.get("telemetry")
                        if was_current and expected_channel == "command"
                        else None
                    )
                if telemetry:
                    telemetry.close()
            try:
                connection.close()
            except OSError:
                pass

    def _connection_v2(self, connection, address, expected_channel, initial):
        splitter = BracketSplitter()
        channel = None
        sample_count = {"inbound": 0, "outbound": 0}
        last_poll = time.monotonic()
        awaiting_frame_after_command = False
        malformed_sampled = False

        def sample(direction, raw, malformed=False):
            sample_count[direction] += 1
            if malformed or sample_count[direction] <= 20:
                self._queue_v2(self.on_event, "EstunLinkFrameSample", {
                    "direction": direction, "raw": raw.decode("ascii", errors="replace"),
                    "malformed": malformed, "peer": address[0], "codec": "bracket",
                })

        try:
            if expected_channel != "command":
                sample("inbound", initial, True)
                raise EstunProtocolError("ESTUN_HANDSHAKE_REJECTED")
            chunk = initial
            while not self.closing.is_set():
                for raw in splitter.feed(chunk):
                    awaiting_frame_after_command = False
                    try:
                        frame = parse_frame(raw)
                        if channel is None and not isinstance(frame, Hello):
                            raise EstunProtocolError("ESTUN_HANDSHAKE_REJECTED")
                        if channel is not None and isinstance(frame, Hello):
                            raise EstunProtocolError("ESTUN_UNEXPECTED_MESSAGE")
                        with self.lock:
                            if channel is not None and self.channels.get("command") is not channel:
                                raise EstunProtocolError("ESTUN_CONNECTION_LOST")
                            reply = self.v2.receive(frame, self.config.get("robot_code"))
                            if channel is None:
                                channel = _Channel(connection, address, "command")
                                channel.codec = "bracket"
                                channel.features = []
                                if frame.features & 1:
                                    channel.features.append("taught_poses_v1")
                                if frame.features & 2:
                                    channel.features.append("inband_params_v1")
                                if frame.features & 4:
                                    channel.features.append("speeds_v1")
                                if frame.features & 8:
                                    channel.features.append("drop_point_v1")
                                if frame.features & 16:
                                    channel.features.append("jog_step_v1")
                                if frame.features & 32:
                                    channel.features.append("drop_yaw_v1")
                                if frame.features & 64:
                                    channel.features.append("tool_select_v1")
                                if frame.features & 128:
                                    channel.features.append("path_v1")
                                if frame.features & 256:
                                    channel.features.append("path_actions_v1")
                                if frame.features & 512:
                                    channel.features.append("pick_correction_v1")
                                if frame.features & 1024:
                                    channel.features.append("io_set_v1")
                                if frame.features & 2048:
                                    channel.features.append("vision_vars_v1")
                                if frame.features & 4096:
                                    channel.features.append("safety_area_v1")
                                old = self.channels.get("command")
                                self.channels["command"] = channel
                                if old:
                                    old.close()
                            channel.last_message_ns = time.time_ns()
                            if isinstance(frame, Status):
                                channel.last_sequence = frame.poll_seq
                        with self.lock:
                            if self.channels.get("command") is not channel:
                                raise EstunProtocolError("ESTUN_CONNECTION_LOST")
                            if reply.startswith(b"[3,"):
                                sequence = int(reply.split(b",")[2])
                                if not self.v2.command or self.v2.command.sequence != sequence:
                                    reply = format_reply(2, frame.poll_seq)
                                elif self.sequence_store and sequence > self.persisted_sequence:
                                    self.v2.command.persistence_needed.set()
                                    reply = format_reply(2, frame.poll_seq)
                            # A failed write can have delivered bytes; preserve
                            # its identity conservatively until controller readback.
                            self.v2.written(reply)
                            connection.sendall(reply)
                            awaiting_frame_after_command = reply.startswith(b"[3,")
                            self.command_execution_active = self.v2.running
                        sample("inbound", raw)
                        sample("outbound", reply)
                        self._flush_v2_events()
                        last_poll = time.monotonic()
                        if isinstance(frame, Hello):
                            self._queue_v2(self.on_event, "EstunSocketConnected", {
                                "channel": "command", "peer": address[0], "protocol": V2_PROTOCOL,
                                "codec": "bracket", "program_rev": frame.program_rev,
                                "robot_code": frame.robot_code, "features": list(channel.features),
                            })
                            if not self.config.get("joint_binding"):
                                self._queue_v2(self.on_event, "EstunLinkTelemetryUnavailable", {"code": "ESTUN_JOINT_BINDING_REQUIRED"})
                            connection.settimeout(0.25)
                        else:
                            record = telemetry_record(frame, self.config.get("joint_binding"), self.v2.hello.program_rev)
                            if record:
                                self._queue_v2(self.on_telemetry, record)
                    except RobotLinkError:
                        sample("inbound", raw, True)
                        malformed_sampled = True
                        raise
                if channel and not awaiting_frame_after_command and time.monotonic() - last_poll >= 3:
                    raise EstunProtocolError("ESTUN_POLL_STALE")
                try:
                    chunk = connection.recv(4096)
                except socket.timeout:
                    if channel is None:
                        raise EstunProtocolError("ESTUN_HANDSHAKE_TIMEOUT")
                    chunk = b""
                    continue
                if not chunk:
                    raise EstunProtocolError("ESTUN_CONNECTION_LOST")
        except (OSError, RobotLinkError, ValueError, KeyError, IndexError) as error:
            if isinstance(error, CodecError) and not malformed_sampled:
                sample("inbound", error.raw.encode("ascii", errors="replace"), True)
            code = error.code if isinstance(error, RobotLinkError) else "ESTUN_CONNECTION_LOST"
            try:
                self._queue_v2(self.on_event, "EstunSocketDisconnected", {
                    "channel": expected_channel, "code": code, "peer": address[0],
                    "handshake_completed": channel is not None,
                })
            except EstunProtocolError:
                pass
        finally:
            with self.lock:
                if channel and self.channels.get("command") is channel:
                    self.channels.pop("command", None)
                    self.v2.disconnected()
                    self.command_execution_active = False
            try:
                self._flush_v2_events()
            except EstunProtocolError:
                self.error_code = "ESTUN_APPLICATION_QUEUE_FULL"

    def _flush_v2_events(self):
        with self.lock:
            while self.v2_events:
                kind, payload = self.v2_events[0]
                self._queue_v2(self.on_event, kind, payload)
                self.v2_events.pop(0)

    def _persist_v2_sequence(self):
        if self.sequence_store:
            with self.sequence_lock:
                with self.lock:
                    sequence = self.v2.sequence
                if sequence > self.persisted_sequence:
                    try:
                        self.sequence_store[1](sequence)
                    except Exception as error:
                        raise EstunProtocolError("ESTUN_COMMAND_SEQUENCE_STORE_FAILED") from error
                    self.persisted_sequence = sequence

    @staticmethod
    def _read(connection: socket.socket, buffer: bytearray) -> dict | None:
        while True:
            end = buffer.find(b"\n")
            if end >= 0:
                if end + 1 > 64 * 1024:
                    raise EstunProtocolError("ESTUN_FRAME_TOO_LARGE")
                line = bytes(buffer[: end + 1])
                del buffer[: end + 1]
                value = json.loads(line)
                if not isinstance(value, dict):
                    raise EstunProtocolError("ESTUN_INVALID_FRAME")
                return value
            if len(buffer) > 64 * 1024:
                raise EstunProtocolError("ESTUN_FRAME_TOO_LARGE")
            try:
                chunk = connection.recv(4096)
            except socket.timeout:
                return None
            if not chunk:
                raise EstunProtocolError("ESTUN_CONNECTION_LOST")
            buffer.extend(chunk)

    def _message(self, channel: str, value: dict):
        if value.get("schema") == "JointState.v1" and channel == "telemetry":
            names, positions = value.get("names"), value.get("positions")
            if (
                value.get("units") != "rad_m"
                or not isinstance(names, list)
                or not isinstance(positions, list)
                or len(names) != len(positions)
                or not names
                or value.get("source") != "controller"
                or "source_time_ns" not in value
                or not isinstance(value.get("controller_state"), str)
                or not isinstance(value.get("mode"), str)
                or not isinstance(value.get("program"), str)
                or not isinstance(value.get("alarms"), list)
                or not isinstance(value.get("io"), dict)
                or not isinstance(value.get("tcp") or value.get("controller_pose_raw"), dict)
            ):
                raise EstunProtocolError("ESTUN_INVALID_JOINT_STATE")
            if "active_tool_id" in value and type(value["active_tool_id"]) is not int:
                raise EstunProtocolError("ESTUN_INVALID_JOINT_STATE")
            if "controller_tool_tcp_mm_deg" in value:
                readback = value["controller_tool_tcp_mm_deg"]
                if (
                    not isinstance(readback, list)
                    or len(readback) != 6
                    or not all(_number(item, -5000.0, 5000.0) for item in readback)
                ):
                    raise EstunProtocolError("ESTUN_INVALID_JOINT_STATE")
            sequence = value.get("sequence")
            with self.lock:
                active = self.channels.get(channel)
                if not active:
                    raise EstunProtocolError("ESTUN_CONNECTION_LOST")
                if type(sequence) is not int or sequence <= active.last_sequence:
                    raise EstunProtocolError("ESTUN_TELEMETRY_SEQUENCE_INVALID")
                active.last_sequence = sequence
            self.on_telemetry(value)
            return
        if value.get("schema") == "SkillResult.v1" and channel == "command":
            command_id = str(value.get("command_id") or "")
            if value.get("state") not in ("accepted", "completed", "failed", "unknown"):
                raise EstunProtocolError("ESTUN_INVALID_SKILL_RESULT")
            with self.lock:
                pending = self.pending.get(command_id)
                if value.get("state") in ("completed", "failed", "unknown"):
                    if self.completed.get(command_id, {}).get("state") == "unknown_acknowledged":
                        return
                    # The identity kept for a possible acknowledgement is only
                    # merged into an unknown result; a completed or failed one
                    # is stored exactly as the controller reported it.
                    metadata = self.v1_commands.pop(command_id, {})
                    self.completed[command_id] = (
                        {**metadata, **value} if value.get("state") == "unknown" else dict(value)
                    )
                    self.uncertain.discard(command_id)
                    if value.get("state") == "unknown":
                        self.uncertain.add(command_id)
                    self.command_execution_active = False
                    if len(self.completed) > 1024:
                        self.completed.pop(next(iter(self.completed)))
                if pending and value.get("state") in ("completed", "failed", "unknown"):
                    self.pending[command_id] = (pending[0], dict(value))
                    pending[0].set()
            self.on_event("EstunSkillResult", dict(value))
            return
        if value.get("type") in ("heartbeat", "heartbeat_ack"):
            return
        raise EstunProtocolError("ESTUN_UNEXPECTED_MESSAGE")

    def dispatch(
        self,
        skill: str,
        params: dict | None = None,
        expected_state: str = "ready",
        timeout: float = 30.0,
        command_id: str | None = None,
        commissioning: bool = False,
    ) -> dict:
        if skill not in SKILLS:
            raise EstunProtocolError("ESTUN_SKILL_NOT_ALLOWED")
        parameters = {} if params is None else params
        validate_skill_parameters(skill, parameters)
        authorized = self.motion_authorizer() or (
            commissioning and self.commissioning_authorizer(skill, parameters)
        )
        if skill not in ("hold", "stop", "set_speeds", "set_limits", "set_tool", "path_point", "path_action", "io_set", "vision_result") and not authorized:
            raise EstunProtocolError("PHYSICAL_MOTION_DISABLED")
        command_id = command_id or str(uuid4())
        with self.lock:
            if self.completed.get(command_id, {}).get("state") == "unknown_acknowledged":
                raise EstunProtocolError("ESTUN_SKILL_UNKNOWN")
            channel = self.channels.get("command")
            is_v2 = channel is not None and getattr(channel, "codec", None) == "bracket"
            if (skill in ("set_speeds", "set_limits", "jog_step", "set_tool", "path_point", "path_run", "path_action", "io_set", "vision_result") or (skill == "pick" and parameters)) and not is_v2 and command_id not in self.v2.completed:
                raise EstunProtocolError("ESTUN_SKILL_PARAMS_UNSUPPORTED")
            if skill in ("hold", "stop") and self.v2.running:
                raise EstunProtocolError("ESTUN_STOP_NOT_DELIVERABLE")
            if is_v2 or command_id in self.v2.completed:
                return self._dispatch_v2_locked(skill, parameters, command_id, timeout)
            if self.v2.command:
                raise EstunProtocolError("ESTUN_COMMAND_OUTCOME_UNKNOWN")
        with self.lock:
            if command_id in self.completed:
                result = dict(self.completed[command_id])
                if result.get("state") == "unknown_acknowledged":
                    raise EstunProtocolError("ESTUN_SKILL_UNKNOWN")
                if result.get("state") != "completed":
                    if result.get("skill", skill) == "path_run" and result.get("state") == "failed" and result.get("detail") == "5":
                        raise EstunProtocolError("ESTUN_PATH_INPUT_TIMEOUT")
                    raise EstunProtocolError("ESTUN_SKILL_" + result.get("state", "UNKNOWN").upper())
                return result
            if command_id in self.pending:
                raise EstunProtocolError("ESTUN_COMMAND_IN_PROGRESS")
            if command_id in self.uncertain:
                raise EstunProtocolError("ESTUN_COMMAND_OUTCOME_UNKNOWN")
            if skill not in ("hold", "stop") and (self.command_execution_active or self.uncertain):
                raise EstunProtocolError("ESTUN_COMMAND_OUTCOME_UNKNOWN")
            channel = self.channels.get("command")
            if not channel:
                raise EstunProtocolError("ESTUN_COMMAND_CHANNEL_UNAVAILABLE")
            self.sequence += 1
            event = threading.Event()
            self.pending[command_id] = (event, None)
            self.command_execution_active = True
            command = {
                "schema": "SkillCommand.v1",
                "protocol": PROTOCOL,
                "command_id": command_id,
                "sequence": self.sequence,
                "skill": skill,
                "params": parameters,
                "expected_state": expected_state,
                "created_ns": time.time_ns(),
            }
            self.v1_commands[command_id] = {
                **SkillResult(command_id, self.sequence, "unknown", "not_ready",
                              "ESTUN_COMMAND_OUTCOME_UNKNOWN").as_dict(), "skill": skill,
            }
            try:
                channel.send(command)
            except OSError as error:
                self.pending.pop(command_id, None)
                self.uncertain.add(command_id)
                self.command_execution_active = False
                raise EstunProtocolError("ESTUN_COMMAND_OUTCOME_UNKNOWN") from error
        self.on_event("EstunSkillDispatched", {"command_id": command_id, "skill": skill})
        if not event.wait(timeout):
            with self.lock:
                self.pending.pop(command_id, None)
                self.uncertain.add(command_id)
            raise EstunProtocolError("ESTUN_COMMAND_OUTCOME_UNKNOWN")
        with self.lock:
            _, result = self.pending.pop(command_id, (event, None))
        if not result:
            with self.lock:
                self.uncertain.add(command_id)
            raise EstunProtocolError("ESTUN_COMMAND_OUTCOME_UNKNOWN")
        if result.get("state") != "completed":
            if result.get("skill", skill) == "path_run" and result.get("state") == "failed" and result.get("detail") == "5":
                raise EstunProtocolError("ESTUN_PATH_INPUT_TIMEOUT")
            raise EstunProtocolError("ESTUN_SKILL_" + result.get("state", "UNKNOWN").upper())
        return result

    def _dispatch_v2_locked(self, skill, parameters, command_id, timeout):
        # Release the server lock while waiting; only the reader writes CMD.
        if command_id in self.v2.completed:
            return self._v2_result(self.v2.completed[command_id])
        if self.uncertain and skill not in ("set_speeds", "set_limits", "set_tool", "io_set", "vision_result"):
            raise EstunProtocolError("ESTUN_COMMAND_OUTCOME_UNKNOWN")
        if self.pending:
            raise EstunProtocolError("ESTUN_COMMAND_IN_PROGRESS")
        with self.delivery_condition:
            if len(self.delivery_queue) >= self.delivery_limit:
                raise EstunProtocolError("ESTUN_APPLICATION_QUEUE_FULL")
        try:
            command = self.v2.enqueue(command_id, skill, parameters, self.config.get("pick_model_frame"))
            command.deliverable = False
        except RobotLinkError as error:
            raise EstunProtocolError(error.code) from error
        self.lock.release()
        try:
            try:
                self._persist_v2_sequence()
            except EstunProtocolError:
                with self.lock:
                    self.v2.expire(command)
                self._flush_v2_events()
                raise
            with self.lock:
                self._queue_v2(self.on_event, "EstunSkillDispatched", {
                    "command_id": command_id, "skill": skill, "sequence": command.sequence})
                if self.v2.command is command:
                    command.deliverable = True
            deadline = time.monotonic() + timeout
            finished = False
            while time.monotonic() < deadline:
                if command.persistence_needed.is_set():
                    command.persistence_needed.clear()
                    try:
                        self._persist_v2_sequence()
                    except EstunProtocolError:
                        with self.lock:
                            self.v2.expire(command)
                        self._flush_v2_events()
                        raise
                if command.event.wait(min(0.01, max(0, deadline - time.monotonic()))):
                    finished = True
                    break
        except EstunProtocolError:
            with self.lock:
                self.v2.expire(command)
            raise
        finally:
            self.lock.acquire()
        if not finished and command.result is None:
            self.v2.expire(command)
        self.lock.release()
        try:
            self._flush_v2_events()
        finally:
            self.lock.acquire()
        return self._v2_result(command.result)

    @staticmethod
    def _v2_result(result):
        if result["state"] == "unknown_acknowledged":
            raise EstunProtocolError("ESTUN_SKILL_UNKNOWN")
        if result["detail"] == "ESTUN_COMMAND_NOT_SENT":
            raise EstunProtocolError("ESTUN_COMMAND_NOT_SENT")
        if result["state"] != "completed":
            if result.get("skill") == "path_run" and result["state"] == "failed" and result["detail"] == "5":
                raise EstunProtocolError("ESTUN_PATH_INPUT_TIMEOUT")
            raise EstunProtocolError("ESTUN_SKILL_" + result["state"].upper())
        return dict(result)

    def acknowledge_unknown_outcome(self) -> list[dict]:
        """Release the motion gate without resolving or retrying unknown commands."""
        with self.lock:
            if self.v2.command is not None or any(result is None for _, result in self.pending.values()):
                raise EstunProtocolError("ESTUN_COMMAND_IN_PROGRESS")
            acknowledged = []
            for results in (self.v2.completed, self.completed):
                for command_id, result in list(results.items()):
                    if result.get("state") == "unknown":
                        results[command_id] = {**result, "state": "unknown_acknowledged"}
                        acknowledged.append(dict(results[command_id]))
            for command_id in sorted(self.uncertain):
                if self.completed.get(command_id, {}).get("state") == "unknown_acknowledged":
                    continue
                result = self.v1_commands.pop(command_id)
                self.completed[command_id] = {**result, "state": "unknown_acknowledged"}
                acknowledged.append(dict(self.completed[command_id]))
            self.uncertain.clear()
            self.command_execution_active = False
            if acknowledged:
                self._queue_v2(self.on_event, "EstunUnknownOutcomeAcknowledged", {
                    "entries": [dict(entry) for entry in acknowledged],
                })
            return acknowledged

    def status(self) -> dict:
        now = time.time_ns()
        with self.lock:
            channels = {
                name: {
                    "connected": name in self.channels,
                    "peer": self.channels[name].address[0] if name in self.channels else None,
                    "features": list(self.channels[name].features) if name in self.channels else [],
                    "age_ms": (
                        round((now - self.channels[name].last_message_ns) / 1_000_000, 1)
                        if name in self.channels
                        else None
                    ),
                }
                for name in CHANNELS
            }
            command = self.channels.get("command")
            is_v2 = command is not None and getattr(command, "codec", None) == "bracket"
            if is_v2:
                axes_ns = self.v2.last_axes_ns
                age = (now - axes_ns) / 1_000_000 if axes_ns else None
                channels["telemetry"] = {
                    "connected": age is not None and age <= 3000,
                    "peer": command.address[0], "features": [],
                    "age_ms": round(age, 1) if age is not None else None,
                }
            return {
                **{key: value for key, value in self.config.items() if key != "joint_binding"},
                "protocol": V2_PROTOCOL if is_v2 else PROTOCOL,
                "codec": ("bracket" if is_v2 else "json") if command else None,
                "channels": channels,
                "ready": all(value["connected"] for value in channels.values()),
                "error_code": self.error_code,
                "outcome_unknown": self.v2.motion_outcome_unknown or bool(self.uncertain),
                "sequence": self.v2.sequence if is_v2 else self.sequence,
            }
