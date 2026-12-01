"""Socket-independent, single-command session for RobotPlanner.Link.v2."""

from dataclasses import dataclass, field
import math
import threading
import time

from .link_codecs import Hello, Status, format_reply
from .robot_link import RobotLinkError, encode_pick_parameters, encode_drop_parameters, encode_jog_parameters, validate_skill_parameters
from .robot_link import encode_path_point_parameters, encode_path_run_parameters, encode_path_action_parameters
from .robot_link import encode_pick_correction_parameters, encode_io_set_parameters, encode_vision_result_parameters
from .robot_link import encode_set_limits_parameters


PROTOCOL = "RobotPlanner.Link.v2"
SKILL_CODES = {name: index + 1 for index, name in enumerate((
    "inspect_a", "inspect_b", "approach_pick", "pick", "retreat",
    "move_above_b", "drop", "safe_home", "hold", "stop", "set_speeds", "jog_step", "set_tool",
    "path_point", "path_run", "path_action", "io_set", "vision_result", "set_limits",
))}


@dataclass
class Command:
    command_id: str
    skill: str
    sequence: int
    parameters: tuple = (0,) * 8
    event: threading.Event = field(default_factory=threading.Event)
    persistence_needed: threading.Event = field(default_factory=threading.Event)
    sent: bool = False
    deliverable: bool = True
    result: dict | None = None


class V2Session:
    """Caller serializes state changes, including write confirmation."""

    def __init__(self, sequence_store=None, on_event=None):
        self.sequence_store = sequence_store
        self.sequence = sequence_store[0]() if sequence_store else 0
        if type(self.sequence) is not int or not 0 <= self.sequence <= 999_999_999:
            raise RobotLinkError("ESTUN_COMMAND_SEQUENCE_INVALID")
        self.on_event = on_event or (lambda _kind, _payload: None)
        self.command = None
        self.completed = {}
        self.non_motion_commands = set()
        self.hello = None
        self.poll_seq = 0
        self.last_axes_ns = None

    @property
    def running(self):
        return (self.command is not None and self.command.sent and self.command.skill not in ("set_speeds", "set_limits", "set_tool", "path_point", "path_action", "io_set", "vision_result")) or self.motion_outcome_unknown

    @property
    def motion_outcome_unknown(self):
        return any(result["state"] == "unknown" and command_id not in self.non_motion_commands
                   for command_id, result in self.completed.items())

    def _save_sequence(self, sequence):
        if sequence > 999_999_999:
            raise RobotLinkError("ESTUN_COMMAND_SEQUENCE_EXHAUSTED")
        if sequence > self.sequence:
            if self.sequence_store:
                self.sequence_store[1](sequence)
            self.sequence = sequence

    def enqueue(self, command_id, skill, parameters, model_frame=None):
        if skill not in SKILL_CODES:
            raise RobotLinkError("ESTUN_SKILL_NOT_ALLOWED")
        if skill in ("hold", "stop") and self.running:
            raise RobotLinkError("ESTUN_STOP_NOT_DELIVERABLE")
        if self.command:
            raise RobotLinkError("ESTUN_COMMAND_IN_PROGRESS")
        if skill not in ("set_speeds", "set_limits", "set_tool", "io_set", "vision_result") and self.motion_outcome_unknown:
            raise RobotLinkError("ESTUN_COMMAND_OUTCOME_UNKNOWN")
        encoded = (0,) * 8
        if skill == "set_limits":
            if self.hello is None or not self.hello.features & 4096:
                raise RobotLinkError("ESTUN_SKILL_PARAMS_UNSUPPORTED")
            encoded = encode_set_limits_parameters(parameters)
        elif skill in ("io_set", "vision_result") or (skill == "pick" and parameters):
            feature = {"pick": 512, "io_set": 1024, "vision_result": 2048}[skill]
            if self.hello is None or not self.hello.features & feature:
                raise RobotLinkError("ESTUN_SKILL_PARAMS_UNSUPPORTED")
            if skill == "pick":
                encoded = encode_pick_correction_parameters(parameters, model_frame)
            else:
                encoded = (encode_io_set_parameters(parameters) if skill == "io_set"
                           else encode_vision_result_parameters(parameters))
        elif skill == "path_action":
            if self.hello is None or not self.hello.features & 256:
                raise RobotLinkError("ESTUN_SKILL_PARAMS_UNSUPPORTED")
            encoded = encode_path_action_parameters(parameters)
        elif skill in ("path_point", "path_run"):
            if self.hello is None or not self.hello.features & 128:
                raise RobotLinkError("ESTUN_SKILL_PARAMS_UNSUPPORTED")
            encoded = (encode_path_point_parameters(parameters, model_frame) if skill == "path_point"
                       else encode_path_run_parameters(parameters))
        elif skill == "set_tool":
            if self.hello is None or not self.hello.features & 64:
                raise RobotLinkError("ESTUN_SKILL_PARAMS_UNSUPPORTED")
            validate_skill_parameters(skill, parameters)
            encoded = (parameters["number"], 0, 0, 0, 0, 0, 0, 0)
        elif skill == "jog_step":
            if self.hello is None or not self.hello.features & 16:
                raise RobotLinkError("ESTUN_SKILL_PARAMS_UNSUPPORTED")
            encoded = encode_jog_parameters(parameters)
        elif skill == "set_speeds" or (skill == "drop" and parameters):
            feature = 4 if skill == "set_speeds" else 8
            if self.hello is None or not self.hello.features & feature:
                raise RobotLinkError("ESTUN_SKILL_PARAMS_UNSUPPORTED")
            validate_skill_parameters(skill, parameters)
            if skill == "drop" and parameters.get("rotation_deg", 0) != 0 and not self.hello.features & 32:
                raise RobotLinkError("ESTUN_SKILL_PARAMS_UNSUPPORTED")
            encoded = ((parameters["joint_percent"], parameters["linear_mm_s"], parameters["override_percent"], 0, 0, 0, 0, 0)
                       if skill == "set_speeds" else encode_drop_parameters(parameters, model_frame))
        elif parameters or skill == "approach_pick":
            if skill != "approach_pick" or self.hello is None or not self.hello.features & 2:
                raise RobotLinkError("ESTUN_SKILL_PARAMS_UNSUPPORTED")
            encoded = encode_pick_parameters(parameters, model_frame)
        # Validate the bounded frame before reserving a sequence or queueing.
        format_reply(3, 999_999_999, 999_999_999, SKILL_CODES[skill], encoded)
        self._save_sequence(self.sequence + 1)
        self.command = Command(command_id, skill, self.sequence, parameters=encoded)
        return self.command

    def _finish(self, state, detail):
        command = self.command
        result = {
            "schema": "SkillResult.v1", "command_id": command.command_id,
            "sequence": command.sequence, "skill": command.skill, "state": state,
            "controller_state": "not_ready", "detail": str(detail),
        }
        command.result = result
        self.completed[command.command_id] = result
        if command.skill in ("set_speeds", "set_limits", "set_tool", "path_point", "path_action", "io_set", "vision_result"):
            self.non_motion_commands.add(command.command_id)
        if len(self.completed) > 1024:
            oldest = next(iter(self.completed))
            self.completed.pop(oldest)
            self.non_motion_commands.discard(oldest)
        self.command = None
        command.event.set()
        self.on_event("EstunSkillResult", dict(result))

    def receive(self, frame, robot_code=None):
        if isinstance(frame, Hello):
            if frame.protocol != 2:
                raise RobotLinkError("ESTUN_HANDSHAKE_REJECTED")
            if robot_code is not None and frame.robot_code != robot_code:
                raise RobotLinkError("ESTUN_ROBOT_ID_MISMATCH")
            self.hello = frame
            self.poll_seq = 0
            self.last_axes_ns = None
        elif not isinstance(frame, Status) or self.hello is None:
            raise RobotLinkError("ESTUN_HANDSHAKE_REJECTED")
        elif frame.poll_seq != self.poll_seq + 1:
            raise RobotLinkError("ESTUN_TELEMETRY_SEQUENCE_INVALID")
        else:
            self.poll_seq = frame.poll_seq
            if frame.axes is not None:
                self.last_axes_ns = time.time_ns()
        self._save_sequence(frame.last_cmd_seq)
        if frame.last_result in (1, 2):
            for command_id, result in list(self.completed.items()):
                if result["state"] == "unknown" and result["sequence"] == frame.last_cmd_seq:
                    result = {**result, "state": "completed" if frame.last_result == 1 else "failed",
                              "detail": str(frame.last_detail)}
                    self.completed[command_id] = result
                    self.on_event("EstunSkillResult", dict(result))
        command = self.command
        if command and command.sent and command.sequence == frame.last_cmd_seq:
            if frame.last_result in (1, 2, 3):
                self._finish({1: "completed", 2: "failed", 3: "unknown"}[frame.last_result], frame.last_detail)
        if isinstance(frame, Hello):
            return format_reply(1, 2)
        command = self.command
        if command and not command.sent and command.deliverable:
            if command.sequence <= frame.last_cmd_seq:
                self._save_sequence(self.sequence + 1)
                command.sequence = self.sequence
            return format_reply(3, frame.poll_seq, command.sequence, SKILL_CODES[command.skill], command.parameters)
        return format_reply(2, frame.poll_seq)

    def written(self, reply):
        if reply.startswith(b"[3,") and self.command:
            self.command.sent = True

    def disconnected(self):
        self.hello = None
        self.last_axes_ns = None
        if self.command and not self.command.sent:
            self._finish("failed", "ESTUN_COMMAND_NOT_SENT")

    def expire(self, command):
        if self.command is command:
            self._finish("unknown" if command.sent else "failed",
                         "ESTUN_COMMAND_OUTCOME_UNKNOWN" if command.sent else "ESTUN_COMMAND_NOT_SENT")


def telemetry_record(frame, binding, program_rev):
    if not binding or frame.axes is None:
        return None
    joints = binding["joints"]
    record = {
        "schema": "JointState.v1", "source": "controller", "units": "rad_m",
        "names": [joint["name"] for joint in joints],
        "positions": [joint["sign"] * math.radians(frame.axes[joint["index"]])
                      + joint["zero_offset"] for joint in joints],
        "sequence": frame.poll_seq, "source_time_ns": None,
        "program": f"rev{program_rev}",
        "controller_positions_deg": list(frame.axes),
        "controller_state": "ready" if frame.valid & 1 and frame.state == 1 else "not_ready",
        "mode": {1: "manual", 2: "automatic", 3: "remote"}.get(frame.mode, "unknown")
                if frame.valid & 2 else "unknown",
        "alarms": ([f"CONTROLLER_ALARM_{frame.alarm}"] if frame.alarm else [])
                  if frame.valid & 4 else ["CONTROLLER_STATUS_UNMAPPED"],
        "io": {"dout": frame.dout} if frame.valid & 16 else {},
    }
    if frame.valid & 32:
        record["controller_pose_raw"] = {"xyz_mm": list(frame.pose[:3]), "abc_deg": list(frame.pose[3:])}
    if frame.valid & 8:
        record["active_tool_id"] = frame.tool
    return record
