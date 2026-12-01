"""Application-facing contract for bounded robot skill links."""

from __future__ import annotations

from functools import cache
from decimal import Decimal, ROUND_HALF_UP
import math
from typing import Protocol

from .safety_area import SafetyAreaError, active_safety_area, validate_safety_area, z_floor_m


class RobotLinkError(RuntimeError):
    def __init__(self, code: str):
        super().__init__(code)
        self.code = code


SKILLS = {
    "inspect_a",
    "inspect_b",
    "approach_pick",
    "pick",
    "retreat",
    "move_above_b",
    "drop",
    "safe_home",
    "hold",
    "stop",
    "set_speeds",
    "set_tool",
    "jog_step",
    "path_point",
    "path_run",
    "path_action",
    "io_set",
    "vision_result",
    "set_limits",
}


def _number(value, low, high):
    return type(value) in (int, float) and low <= value <= high and math.isfinite(value)


def validate_skill_parameters(skill: str, params: dict, error_class=RobotLinkError) -> None:
    """Reject free-form controller payloads before they reach the wire."""
    if not isinstance(params, dict):
        raise error_class("ESTUN_SKILL_PARAMS_INVALID")
    if skill == "set_limits":
        try:
            validate_safety_area(params)
        except SafetyAreaError as error:
            raise error_class("ESTUN_SKILL_PARAMS_INVALID") from error
        return
    if skill == "io_set":
        if (set(params) != {"port", "value"}
                or type(params["port"]) is not int or not 9 <= params["port"] <= 64
                or params["port"] == 10 or type(params["value"]) is not int
                or params["value"] not in (0, 1)):
            raise error_class("ESTUN_SKILL_PARAMS_INVALID")
        return
    if skill == "vision_result":
        integers = {"sequence": (1, 2_147_483_647), "program": (0, 9999),
                    "ok": (0, 1), "reason": (0, 9999), "count": (0, 999)}
        numbers = {"x_mm": (-20000, 20000), "y_mm": (-20000, 20000),
                   "angle_deg": (-180, 180)}
        if (set(params) != integers.keys() | numbers.keys()
                or any(type(params[key]) is not int or not low <= params[key] <= high
                       for key, (low, high) in integers.items())
                or any(not _number(params[key], low, high)
                       for key, (low, high) in numbers.items())):
            raise error_class("ESTUN_SKILL_PARAMS_INVALID")
        return
    if skill == "pick" and params:
        position = params.get("position_base_m")
        if (set(params) != {"position_base_m"}
                or not isinstance(position, list) or len(position) != 3
                or not all(_number(value, -5.0, 5.0) for value in position)):
            raise error_class("ESTUN_SKILL_PARAMS_INVALID")
        if position[2] < z_floor_m(active_safety_area()):
            raise error_class("ESTUN_PICK_TARGET_OUT_OF_RANGE")
        return
    if skill == "path_action":
        if set(params) != {"index", "point", "type", "port", "value", "ms"}:
            raise error_class("ESTUN_SKILL_PARAMS_INVALID")
        if (params["type"] not in ("set_do", "wait_ms", "wait_di")
                or any(type(params[key]) is not int for key in ("index", "point", "port", "value", "ms"))
                or not 1 <= params["index"] <= 200 or not 1 <= params["point"] <= 200):
            raise error_class("ESTUN_SKILL_PARAMS_INVALID")
        port, value, ms = params["port"], params["value"], params["ms"]
        valid = {
            "set_do": 9 <= port <= 64 and port != 10 and value in (0, 1) and ms == 0,
            "wait_ms": port == 0 and value == 0 and 1 <= ms <= 60000,
            "wait_di": 1 <= port <= 64 and value in (0, 1) and 100 <= ms <= 60000,
        }
        if not valid[params["type"]]:
            raise error_class("ESTUN_SKILL_PARAMS_INVALID")
        return
    if skill == "path_point":
        if set(params) != {"index", "position_base_m", "speed_mm_s", "process"}:
            raise error_class("ESTUN_SKILL_PARAMS_INVALID")
        position = params["position_base_m"]
        if (type(params["index"]) is not int or not 1 <= params["index"] <= 200
                or not isinstance(position, list) or len(position) != 3
                or not all(_number(value, -5.0, 5.0) for value in position)
                or type(params["speed_mm_s"]) is not int or not 5 <= params["speed_mm_s"] <= 400
                or type(params["process"]) is not bool):
            raise error_class("ESTUN_SKILL_PARAMS_INVALID")
        return
    if skill == "path_run":
        if set(params) != {"first", "last", "approach", "retreat", "approach_m"}:
            raise error_class("ESTUN_SKILL_PARAMS_INVALID")
        if (type(params["first"]) is not int or type(params["last"]) is not int
                or not 1 <= params["first"] <= params["last"] <= 200
                or type(params["approach"]) is not bool or type(params["retreat"]) is not bool
                or not _number(params["approach_m"], 0.01, 0.3)):
            raise error_class("ESTUN_SKILL_PARAMS_INVALID")
        return
    if skill == "jog_step":
        if set(params) != {"mode", "axis", "step"}:
            raise error_class("ESTUN_SKILL_PARAMS_INVALID")
        mode, axis, step = params["mode"], params["axis"], params["step"]
        if (mode not in ("joint", "world") or type(axis) is not int
                or not 1 <= axis <= (6 if mode == "joint" else 3)
                or not _number(step, -20 if mode == "joint" else -50, 20 if mode == "joint" else 50)
                or int((Decimal(str(step)) * 100).quantize(Decimal("1"), rounding=ROUND_HALF_UP)) == 0):
            raise error_class("ESTUN_SKILL_PARAMS_INVALID")
        return
    if skill == "set_tool":
        if set(params) != {"number"} or type(params["number"]) is not int or not 1 <= params["number"] <= 255:
            raise error_class("ESTUN_SKILL_PARAMS_INVALID")
        return
    if skill == "set_speeds":
        if set(params) != {"joint_percent", "linear_mm_s", "override_percent"} or any(
            type(value) is not int or not 5 <= value <= (400 if key == "linear_mm_s" else 100)
            for key, value in params.items()
        ):
            raise error_class("ESTUN_SKILL_PARAMS_INVALID")
        return
    if skill == "drop" and params:
        if set(params) not in ({"position_base_m", "approach_m"},
                               {"position_base_m", "approach_m", "rotation_deg"}):
            raise error_class("ESTUN_SKILL_PARAMS_INVALID")
        position = params["position_base_m"]
        if (not isinstance(position, list) or len(position) != 3
                or not all(_number(value, -5.0, 5.0) for value in position)
                or not _number(params["approach_m"], 0.001, 1.0)
                or not _number(params.get("rotation_deg", 0), -90, 90)):
            raise error_class("ESTUN_SKILL_PARAMS_INVALID")
        return
    if skill != "approach_pick":
        if params:
            raise error_class("ESTUN_SKILL_PARAMS_INVALID")
        return
    if set(params) != {
        "position_base_m",
        "orientation_xyzw",
        "approach_m",
        "grasp_offset_m",
        "candidate_id",
    }:
        raise error_class("ESTUN_SKILL_PARAMS_INVALID")
    position = params["position_base_m"]
    orientation = params["orientation_xyzw"]
    offset = params["grasp_offset_m"]
    if (
        not isinstance(position, list)
        or len(position) != 3
        or not all(_number(value, -5.0, 5.0) for value in position)
        or not isinstance(orientation, list)
        or len(orientation) != 4
        or not all(_number(value, -1.0, 1.0) for value in orientation)
        or abs(sum(value * value for value in orientation) - 1.0) > 1e-5
        or not _number(params["approach_m"], 0.001, 1.0)
        or not isinstance(offset, list)
        or len(offset) != 3
        or not all(_number(value, -1.0, 1.0) for value in offset)
        or not isinstance(params["candidate_id"], str)
        or not 1 <= len(params["candidate_id"]) <= 80
    ):
        raise error_class("ESTUN_SKILL_PARAMS_INVALID")



def lower_pick_point(params: dict, depth_m: float) -> dict:
    """Move the pick point down by depth_m and raise the approach by the same.

    The vacuum cup is compliant, so the grasp goes below the measured top of
    the part; the stop above the part stays at the requested height over it.
    """
    x, y, z = params["position_base_m"]
    # Never below the lowest allowed pick height: a part whose measured top is
    # above that floor is picked at the floor at the lowest, and the vacuum cup
    # takes up the rest. A top below the floor is left to be refused.
    floor = z_floor_m(active_safety_area())
    lowered = max(z - depth_m, floor) if z >= floor else z - depth_m
    return {
        **params,
        "position_base_m": [x, y, lowered],
        "approach_m": params["approach_m"] + (z - lowered),
    }


def encode_pick_parameters(params: dict, model_frame: dict | None) -> tuple[int, ...]:
    """Encode the evidenced ER7 model base in controller World, in 0.01 mm.

    Orientation stays with inspect_a on the controller. Nonzero grasp offsets
    have no documented reference frame and cannot be interpreted safely yet.
    """
    validate_skill_parameters("approach_pick", params)
    if any(params["grasp_offset_m"]):
        raise RobotLinkError("ESTUN_SKILL_PARAMS_UNSUPPORTED")
    return _encode_point_parameters(params, model_frame)


def encode_jog_parameters(params: dict) -> tuple[int, ...]:
    """Encode one bounded controller joint or World step in hundredths."""
    validate_skill_parameters("jog_step", params)
    step = int((Decimal(str(params["step"])) * 100).quantize(Decimal("1"), rounding=ROUND_HALF_UP))
    return (1 if params["mode"] == "joint" else 2, params["axis"], step, 0, 0, 0, 0, 0)


def encode_pick_correction_parameters(params: dict, model_frame: dict | None) -> tuple[int, ...]:
    """Encode a corrected pick with the approach pick frame and rounding."""
    validate_skill_parameters("pick", params)
    return (*_encode_world_position(params["position_base_m"], model_frame), 0, 0, 0, 0, 0) if params else (0,) * 8


def encode_io_set_parameters(params: dict) -> tuple[int, ...]:
    """Encode one permitted non-vacuum controller output."""
    validate_skill_parameters("io_set", params)
    return (params["port"], params["value"], 0, 0, 0, 0, 0, 0)


def encode_set_limits_parameters(params: dict) -> tuple[int, ...]:
    """Encode the complete controller World box in hundredths of a millimetre."""
    validate_skill_parameters("set_limits", params)
    area = validate_safety_area(params)
    return (*(round(v * 100) for pair in (area.x_mm, area.y_mm, area.z_mm) for v in pair), 0, 0)


def encode_vision_result_parameters(params: dict) -> tuple[int, ...]:
    """Encode a vision result whose coordinates are already controller World."""
    validate_skill_parameters("vision_result", params)
    return (params["sequence"], params["program"], params["ok"], params["reason"],
            *(round(params[key] * 100) for key in ("x_mm", "y_mm", "angle_deg")), params["count"])


def encode_drop_parameters(params: dict, model_frame: dict | None) -> tuple[int, ...]:
    """Encode a release point using the same frame and limits as a pick."""
    validate_skill_parameters("drop", params)
    return _encode_point_parameters(params, model_frame) if params else (0,) * 8


def encode_path_point_parameters(params: dict, model_frame: dict | None) -> tuple[int, ...]:
    """Encode one stored dry-path point in controller World."""
    validate_skill_parameters("path_point", params)
    world = _encode_world_position(params["position_base_m"], model_frame)
    return (params["index"], *world, params["speed_mm_s"], int(params["process"]), 0, 0)


def encode_path_action_parameters(params: dict) -> tuple[int, ...]:
    """Encode one ordered action for a stored path point."""
    validate_skill_parameters("path_action", params)
    action_type = {"set_do": 1, "wait_ms": 2, "wait_di": 3}[params["type"]]
    return (params["index"], params["point"], action_type, params["port"], params["value"], params["ms"], 0, 0)


def encode_path_run_parameters(params: dict) -> tuple[int, ...]:
    """Encode a bounded range of stored points and vertical approach flags."""
    validate_skill_parameters("path_run", params)
    flags = int(params["approach"]) + 2 * int(params["retreat"])
    approach = int((Decimal(str(params["approach_m"])) * 100000).to_integral_value(rounding=ROUND_HALF_UP))
    return (params["first"], params["last"], flags, approach, 0, 0, 0, 0)


def _encode_world_position(position: list, model_frame: dict | None) -> tuple[int, ...]:
    """Convert model base coordinates to controller World before rounding."""
    if model_frame != {"model_id": "estun.er7-910-mi", "version": "0.1.3"}:
        raise RobotLinkError("ESTUN_PICK_FRAME_UNVERIFIED")
    x, y, z = (Decimal(str(value)) for value in position)
    world = (y, -x, z)
    area = active_safety_area()
    if not all(Decimal(str(low)) <= value * 1000 <= Decimal(str(high))
               for value, (low, high) in zip(world, (area.x_mm, area.y_mm, area.z_mm))):
        raise RobotLinkError("ESTUN_PICK_TARGET_OUT_OF_RANGE")
    return tuple(int((value * 100000).to_integral_value(rounding=ROUND_HALF_UP)) for value in world)


def _encode_point_parameters(params: dict, model_frame: dict | None) -> tuple[int, ...]:
    """Encode a pick or drop with the shared World conversion."""
    world = _encode_world_position(params["position_base_m"], model_frame)
    rotation = int((Decimal(str(params.get("rotation_deg", 0))) * 100).to_integral_value(rounding=ROUND_HALF_UP))
    approach = int((Decimal(str(params["approach_m"])) * 100000).to_integral_value(rounding=ROUND_HALF_UP))
    return (*world, rotation, 0, 0, approach, 0)


class RobotLink(Protocol):
    def configure(self, workstation: dict): ...

    def restart(self): ...

    def close(self): ...

    def status(self) -> dict: ...

    def dispatch(
        self,
        skill: str,
        params: dict | None = None,
        expected_state: str = "ready",
        timeout: float = 30.0,
        command_id: str | None = None,
        commissioning: bool = False,
    ) -> dict: ...

    @staticmethod
    def validate_controller_config(controller: dict) -> dict: ...


@cache
def get_robot_link_registry() -> dict[str, type[RobotLink]]:
    """Load the single registry after both modules can finish importing."""
    from .estun_socket import EstunSocketServer

    return {"estun_socket": EstunSocketServer}
