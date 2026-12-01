"""Evidence handling and independent ESTUN kinematic binding validation."""

from __future__ import annotations

import itertools
import math
from pathlib import Path
import time
from uuid import uuid4

import mujoco
import numpy as np

from .mujoco_engine import MuJoCoRobot


class CommissioningError(ValueError):
    def __init__(self, code: str):
        super().__init__(code)
        self.code = code


def _finite_vector(value, length, code):
    if (
        not isinstance(value, list)
        or len(value) != length
        or any(type(item) not in (int, float) or not math.isfinite(item) for item in value)
    ):
        raise CommissioningError(code)
    return [float(item) for item in value]


def pose_observation(payload: dict, robot_id: str) -> dict:
    context = payload.get("capture_context") or {}
    if context.get("tool") != "null_tool" or context.get("coordinate_system") != "World":
        raise CommissioningError("POSE_CAPTURE_CONTEXT_INVALID")
    if _finite_vector(context.get("tool_tcp_mm_deg"), 6, "POSE_CAPTURE_CONTEXT_INVALID") != [0.0] * 6:
        raise CommissioningError("POSE_CAPTURE_CONTEXT_INVALID")
    raw = payload.get("controller_pose_raw") or {}
    positions_deg = _finite_vector(payload.get("positions_deg"), 6, "POSE_JOINTS_INVALID")
    xyz_mm = _finite_vector(raw.get("xyz_mm"), 3, "POSE_TCP_INVALID")
    abc_deg = _finite_vector(raw.get("abc_deg"), 3, "POSE_TCP_INVALID")
    label = str(payload.get("label") or "").strip()
    if not label or len(label) > 80:
        raise CommissioningError("POSE_LABEL_INVALID")
    return {
        "schema": "robot-planner.controller-pose-observation/v1",
        "id": str(payload.get("id") or uuid4()),
        "captured_at_ns": int(payload.get("captured_at_ns") or time.time_ns()),
        "robot_id": robot_id,
        "label": label,
        "source": str(payload.get("source") or "commissioning_ui"),
        "joint_names": [f"controller_a{index}" for index in range(1, 7)],
        "positions_deg": positions_deg,
        "positions_rad": [math.radians(value) for value in positions_deg],
        "controller_pose_raw": {"xyz_mm": xyz_mm, "abc_deg": abc_deg},
        "capture_context": {
            "tool": "null_tool",
            "tool_tcp_mm_deg": [0.0] * 6,
            "coordinate_system": "World",
        },
        "status": "draft_reference",
        "mapping_verified": False,
    }


def _rotation_x(angle):
    c, s = math.cos(angle), math.sin(angle)
    return np.asarray([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]])


def _rotation_y(angle):
    c, s = math.cos(angle), math.sin(angle)
    return np.asarray([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])


def _rotation_z(angle):
    c, s = math.cos(angle), math.sin(angle)
    return np.asarray([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def _transform(position, rotation):
    result = np.eye(4)
    result[:3, :3] = rotation
    result[:3, 3] = position
    return result


def _controller_transform(observation):
    raw = observation["controller_pose_raw"]
    a, b, c = (math.radians(value) for value in raw["abc_deg"])
    return _transform(
        np.asarray(raw["xyz_mm"], dtype=float) / 1000.0,
        _rotation_z(a) @ _rotation_y(b) @ _rotation_x(c),
    )


def _angular_error(first, second):
    relative = first.T @ second
    return math.acos(float(np.clip((np.trace(relative) - 1.0) / 2.0, -1.0, 1.0)))


def _xyzw(rotation):
    quaternion = np.empty(4)
    mujoco.mju_mat2Quat(quaternion, np.asarray(rotation).reshape(-1))
    return [float(quaternion[1]), float(quaternion[2]), float(quaternion[3]), float(quaternion[0])]


def validate_estun_binding(
    model_directory: Path,
    manifest: dict,
    observations: list[dict],
    position_tolerance_m: float = 0.002,
    orientation_tolerance_rad: float = math.radians(0.1),
    expected_signs: list[int] | None = None,
) -> dict:
    if len(observations) < 3:
        raise CommissioningError("THREE_REFERENCE_POSES_REQUIRED")
    zero, calibration, independent = observations[:3]
    for observation in (zero, calibration, independent):
        if observation.get("capture_context") != {
            "tool": "null_tool",
            "tool_tcp_mm_deg": [0.0] * 6,
            "coordinate_system": "World",
        }:
            raise CommissioningError("POSE_CAPTURE_CONTEXT_INVALID")
    robot = MuJoCoRobot(model_directory, manifest)
    body_name = f"link_{len(manifest['joints'])}"
    body_id = mujoco.mj_name2id(robot.model, mujoco.mjtObj.mjOBJ_BODY, body_name)
    if body_id < 0:
        raise CommissioningError("LAST_MOVABLE_LINK_NOT_FOUND")

    def link_transform(positions):
        robot.set_positions(positions)
        return _transform(
            np.asarray(robot.data.xpos[body_id]),
            np.asarray(robot.data.xmat[body_id]).reshape(3, 3),
        )

    zero_positions = np.radians(np.asarray(zero["positions_deg"], dtype=float))
    calibration_positions = np.radians(
        np.asarray(calibration["positions_deg"], dtype=float)
    )
    independent_positions = np.radians(
        np.asarray(independent["positions_deg"], dtype=float)
    )
    world_from_urdf = _transform([0.0, 0.0, 0.0], _rotation_z(-math.pi / 2.0))
    zero_link = link_transform(np.zeros(len(robot.names)))
    flange_in_link = (
        np.linalg.inv(zero_link)
        @ np.linalg.inv(world_from_urdf)
        @ _controller_transform(zero)
    )
    candidates = []
    for signs in itertools.product((-1, 1), repeat=len(robot.names)):
        mapped = np.asarray(signs) * (calibration_positions - zero_positions)
        predicted = world_from_urdf @ link_transform(mapped) @ flange_in_link
        expected = _controller_transform(calibration)
        candidates.append(
            {
                "signs": list(signs),
                "position_error_m": float(np.linalg.norm(predicted[:3, 3] - expected[:3, 3])),
                "orientation_error_rad": _angular_error(predicted[:3, :3], expected[:3, :3]),
            }
        )
    candidates.sort(
        key=lambda value: value["position_error_m"] + 0.2 * value["orientation_error_rad"]
    )
    best = candidates[0]
    signs = np.asarray(best["signs"])
    signs_match = expected_signs is None or list(best["signs"]) == list(expected_signs)
    offsets = -signs * zero_positions
    independent_mapped = signs * independent_positions + offsets
    predicted = world_from_urdf @ link_transform(independent_mapped) @ flange_in_link
    expected = _controller_transform(independent)
    independent_result = {
        "name": independent["label"],
        "position_error_m": float(np.linalg.norm(predicted[:3, 3] - expected[:3, 3])),
        "orientation_error_rad": _angular_error(predicted[:3, :3], expected[:3, :3]),
        "predicted_flange_pose": {
            "position_m": predicted[:3, 3].tolist(),
            "orientation_xyzw": _xyzw(predicted[:3, :3]),
        },
    }
    independent_result["passed"] = (
        independent_result["position_error_m"] <= position_tolerance_m
        and independent_result["orientation_error_rad"] <= orientation_tolerance_rad
    )
    return {
        "schema": "robot-planner.estun-binding-validation/v1",
        "model_id": manifest["model_id"],
        "model_version": manifest["version"],
        "status": (
            "validated" if independent_result["passed"] and signs_match else "failed"
        ),
        "position_tolerance_m": position_tolerance_m,
        "orientation_tolerance_rad": orientation_tolerance_rad,
        "calibration_result": best,
        "expected_signs": expected_signs,
        "signs_match": signs_match,
        "independent_result": independent_result,
        "binding": {
            "schema_version": 1,
            "adapter": "estun_socket",
            "joints": [
                {
                    "name": name,
                    "index": index,
                    "sign": int(signs[index]),
                    "unit": "rad",
                    "zero_offset": float(offsets[index]),
                }
                for index, name in enumerate(robot.names)
            ],
        },
        "flange_in_last_link": {
            "position_m": flange_in_link[:3, 3].tolist(),
            "orientation_xyzw": _xyzw(flange_in_link[:3, :3]),
        },
        "evidence_ids": [observation.get("id") for observation in observations[:3]],
    }
