"""Pure path validation, timing and flange-target reachability calculations."""

import math
from decimal import Decimal

import numpy as np

from .safety_area import active_safety_area, world_mm_inside

MAX_POINTS = 200
CHUNK_POINTS = 10


class PathPlanError(ValueError):
    def __init__(self, code: str):
        super().__init__(code)
        self.code = code


def _number(value, lower, upper, code):
    if type(value) not in (int, float) or not lower <= value <= upper:
        raise PathPlanError(code)
    return float(value)


def run_points(path: dict) -> list[dict]:
    """Validate a profile and return ordered surface, tool and controller points."""
    raw = path.get("points") if isinstance(path, dict) else None
    if not isinstance(raw, list) or not 2 <= len(raw) <= MAX_POINTS:
        raise PathPlanError("PATH_POINTS_COUNT")
    surfaces = []
    actions = []
    for point in raw:
        xyz = point.get("surface_base_m") if isinstance(point, dict) else None
        if not isinstance(xyz, (list, tuple)) or len(xyz) != 3:
            raise PathPlanError("PATH_POINT_INVALID")
        surfaces.append([_number(v, -5, 5, "PATH_POINT_INVALID") for v in xyz])
        if type(point.get("process", False)) is not bool:
            raise PathPlanError("PATH_POINT_INVALID")
        actions.append(_point_actions(point.get("actions", [])))
    if sum(len(sequence) for sequence in actions) > 200:
        raise PathPlanError("PATH_ACTIONS_TOO_MANY")
    mode = path.get("z_mode", "plane")
    if mode not in ("plane", "per_point"):
        raise PathPlanError("PATH_Z_MODE_INVALID")
    height = _number(path.get("height_above_surface_m"), 0, 0.2, "PATH_HEIGHT_INVALID")
    _number(path.get("approach_m"), 0.01, 0.3, "PATH_APPROACH_INVALID")
    speed = path.get("speed_mm_s")
    if type(speed) is not int or not 5 <= speed <= 400:
        raise PathPlanError("PATH_SPEED_INVALID")
    surface = np.asarray(surfaces)
    if mode == "plane":
        # Center XY to make the rank tolerance independent of base translation.
        xy = surface[:, :2] - surface[:, :2].mean(axis=0)
        if len(surface) >= 3 and np.linalg.matrix_rank(xy, tol=1e-9) == 2:
            design = np.column_stack((xy, np.ones(len(surface))))
            surface[:, 2] = design @ np.linalg.lstsq(design, surface[:, 2], rcond=None)[0]
        else:
            surface[:, 2] = np.median(surface[:, 2])
    result = []
    for index, (xyz, source) in enumerate(zip(surface.tolist(), raw), 1):
        x, y, z = xyz
        position = [x, y, z + height]
        if result and math.dist(result[-1]["position_base_m"], position) < 0.001:
            raise PathPlanError("PATH_POINTS_TOO_CLOSE")
        area = active_safety_area()
        world = [float(Decimal(str(v)) * 1000) for v in (y, -x, position[2])]
        if world[2] < area.z_mm[0]:
            raise PathPlanError("PATH_BELOW_FLOOR")
        # Same unrounded controller World bounds as robot_link's point encoder.
        if not world_mm_inside(area, *world):
            raise PathPlanError("PATH_OUT_OF_RANGE")
        result.append(dict(index=index, surface_base_m=xyz, position_base_m=position,
                           controller_mm=world,
                           speed_mm_s=speed, process=source.get("process", False),
                           actions=actions[index - 1]))
    return result


def _point_actions(actions) -> list[dict]:
    """Validate action fields and copy them without changing their order."""
    if not isinstance(actions, list):
        raise PathPlanError("PATH_ACTION_INVALID")
    if len(actions) > 8:
        raise PathPlanError("PATH_ACTIONS_TOO_MANY")
    fields = {
        "set_do": {"port": (9, 64), "value": (0, 1)},  # SetDO8421 accepts DO 9..256 only (Editor table)
        "wait_ms": {"ms": (1, 60000)},
        "wait_di": {"port": (1, 64), "value": (0, 1), "timeout_ms": (100, 60000)},
    }
    result = []
    for action in actions:
        if not isinstance(action, dict) or action.get("type") not in ("set_do", "wait_ms", "wait_di"):
            raise PathPlanError("PATH_ACTION_INVALID")
        bounds = fields[action["type"]]
        if set(action) != {"type", *bounds} or any(
            type(action[key]) is not int or not lower <= action[key] <= upper
            for key, (lower, upper) in bounds.items()
        ):
            raise PathPlanError("PATH_ACTION_INVALID")
        if action["type"] == "set_do" and action["port"] == 10:
            raise PathPlanError("PATH_ACTION_PORT_RESERVED")
        result.append(dict(action))
    return result


def action_params(points: list[dict]) -> list[dict]:
    """Flatten validated point actions into ordered link parameter dictionaries."""
    result = []
    for point in points:
        for action in point.get("actions", []):
            result.append(dict(index=len(result) + 1, point=point["index"], type=action["type"],
                               port=action.get("port", 0), value=action.get("value", 0),
                               ms=action.get("ms", action.get("timeout_ms", 0))))
    return result


def chunks(count: int, size: int = CHUNK_POINTS) -> list[dict]:
    """Split one-based indices, with approach first and retreat last."""
    if type(count) is not int or not 1 <= count <= MAX_POINTS:
        raise PathPlanError("PATH_POINTS_COUNT")
    if type(size) is not int or not 1 <= size <= CHUNK_POINTS:
        raise ValueError("Chunk size must be between 1 and 10")
    return [dict(first=first, last=min(first + size - 1, count),
                 approach=first == 1, retreat=first + size > count)
            for first in range(1, count + 1, size)]


def length_m(points: list[dict]) -> float:
    return sum(math.dist(a["position_base_m"], b["position_base_m"])
               for a, b in zip(points, points[1:]))


def _time(points, approach_m, override_percent, approach, retreat):
    _number(approach_m, 0, 0.3, "PATH_APPROACH_INVALID")
    if type(override_percent) is not int or not 1 <= override_percent <= 100:
        raise ValueError("Override must be an integer between 1 and 100")
    if not points:
        return 0.0
    def speed(point):
        return _number(point["speed_mm_s"], 5, 400, "PATH_SPEED_INVALID") * override_percent / 100000
    seconds = sum(math.dist(a["position_base_m"], b["position_base_m"]) / speed(b)
                  for a, b in zip(points, points[1:]))
    if approach:
        seconds += approach_m / speed(points[0])
    if retreat:
        seconds += approach_m / speed(points[-1])
    return seconds


def estimate_seconds(points: list[dict], approach_m: float, override_percent: int) -> float:
    """Estimate linear travel at override plus programmed delay actions.

    Uses programmed segment speeds; the unprovided inspect_a transit and robot
    acceleration cannot be inferred from these arguments. Timeouts add margin.
    """
    seconds = _time(points, approach_m, override_percent, True, True)
    return seconds + sum(action["ms"] / 1000 for point in points
                         for action in point.get("actions", []) if action["type"] == "wait_ms")


def chunk_timeout_s(points, chunk: dict, approach_m: float, override_percent: int) -> float:
    """Include continuation travel and target-point waits, then add margin."""
    first, last = chunk["first"], chunk["last"]
    if not 1 <= first <= last <= len(points):
        raise PathPlanError("PATH_POINTS_COUNT")
    start = first - 1 if chunk["approach"] else max(0, first - 2)
    estimate = _time(points[start:last], approach_m, override_percent,
                     chunk["approach"], chunk["retreat"])
    estimate += sum(action.get("ms", action.get("timeout_ms", 0)) / 1000
                    for point in points[first - 1:last] for action in point.get("actions", [])
                    if action["type"] in ("wait_ms", "wait_di"))
    return max(30.0, 3 * estimate)


def reachability(robot, points: list[dict], approach_m: float, orientation_xyzw, tcp_offset_m,
                 initial_seed=None) -> list[dict]:
    """Check approach (index 0), run indices, then retreat (last index + 1).

    Joint positions are radians. Failed IK breaks adjacency for jump checking;
    the last solution remains the seed for subsequent diagnostic checks.
    ``initial_seed`` (for example the joints of inspect_a, where every run
    starts) makes the first solution the configuration the robot really has.
    """
    if not points:
        return []
    q = np.asarray(orientation_xyzw, dtype=float)
    offset = np.asarray(tcp_offset_m, dtype=float)
    if q.shape != (4,) or not np.all(np.isfinite(q)) or np.linalg.norm(q) == 0:
        raise ValueError("Invalid orientation quaternion")
    if offset.shape != (3,) or not np.all(np.isfinite(offset)):
        raise ValueError("Invalid TCP offset")
    q = q / np.linalg.norm(q)
    rotated = offset + 2 * np.cross(q[:3], np.cross(q[:3], offset) + q[3] * offset)
    above_first = np.asarray(points[0]["position_base_m"]) + [0, 0, approach_m]
    above_last = np.asarray(points[-1]["position_base_m"]) + [0, 0, approach_m]
    targets = [(0, above_first)] + [(p["index"], p["position_base_m"]) for p in points]
    targets.append((points[-1]["index"] + 1, above_last))
    result, seed, previous = [], (list(initial_seed) if initial_seed is not None else None), None
    for index, target in targets:
        try:
            solution = robot.inverse_kinematics(np.asarray(target) - rotated, q,
                                                seeds=None if seed is None else [seed])
        except ValueError as error:
            if getattr(error, "code", str(error)) != "IK_SOLUTION_NOT_FOUND":
                raise
            result.append(dict(index=index, reachable=False, joint_positions=None, code="PATH_UNREACHABLE"))
            previous = None
            continue
        solution = list(solution)
        jump = previous is not None and any(abs(a - b) > math.radians(30) for a, b in zip(previous, solution))
        code = "PATH_CONFIGURATION_JUMP" if jump else None
        result.append(dict(index=index, reachable=not jump, joint_positions=solution, code=code))
        seed = previous = solution
    return result
