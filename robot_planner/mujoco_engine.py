"""MuJoCo kinematics, collision queries, IK, and joint-space planning."""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
from typing import Callable
import xml.etree.ElementTree as ET

import mujoco
import numpy as np


class SimulationError(ValueError):
    def __init__(self, code: str, details=None):
        super().__init__(code)
        self.code = code
        self.details = details


@dataclass(frozen=True)
class Pose:
    position_m: tuple[float, float, float]
    orientation_xyzw: tuple[float, float, float, float]


def _angular_distance_xyzw(first, second) -> float:
    a = np.asarray(first, dtype=float)
    b = np.asarray(second, dtype=float)
    a /= np.linalg.norm(a)
    b /= np.linalg.norm(b)
    return float(2.0 * math.acos(np.clip(abs(np.dot(a, b)), 0.0, 1.0)))


def _rpy_rotation_matrix(values) -> np.ndarray:
    roll, pitch, yaw = (float(value) for value in values)
    cr, sr = math.cos(roll), math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)
    return np.asarray(
        [
            [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
            [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
            [-sp, cp * sr, cp * cr],
        ],
        dtype=float,
    )


def _origin_transform(joint: ET.Element) -> tuple[np.ndarray, np.ndarray]:
    origin = joint.find("origin")
    xyz = [0.0, 0.0, 0.0]
    rpy = [0.0, 0.0, 0.0]
    if origin is not None:
        xyz = [float(value) for value in origin.attrib.get("xyz", "0 0 0").split()]
        rpy = [float(value) for value in origin.attrib.get("rpy", "0 0 0").split()]
    if len(xyz) != 3 or len(rpy) != 3:
        raise SimulationError("MUJOCO_FLANGE_FRAME_INVALID")
    return np.asarray(xyz, dtype=float), _rpy_rotation_matrix(rpy)


def _resolve_compiled_frame(
    urdf_path: Path,
    target_link: str,
    base_link: str,
    body_ids: dict[str, int],
) -> tuple[int, np.ndarray, np.ndarray]:
    """Resolve a URDF link after MuJoCo fuses its fixed-joint bodies."""
    if target_link in body_ids:
        return body_ids[target_link], np.zeros(3), np.eye(3)
    joints_by_child = {}
    for joint in ET.parse(urdf_path).getroot().findall("joint"):
        child = joint.find("child")
        if child is not None and child.attrib.get("link"):
            joints_by_child[child.attrib["link"]] = joint
    transforms = []
    current = target_link
    visited = set()
    while current not in body_ids and current != base_link:
        if current in visited:
            raise SimulationError("MUJOCO_FLANGE_FRAME_INVALID", target_link)
        visited.add(current)
        joint = joints_by_child.get(current)
        if joint is None or joint.attrib.get("type") != "fixed":
            raise SimulationError("MUJOCO_FLANGE_BODY_MISSING", target_link)
        parent = joint.find("parent")
        if parent is None or not parent.attrib.get("link"):
            raise SimulationError("MUJOCO_FLANGE_FRAME_INVALID", target_link)
        transforms.append(_origin_transform(joint))
        current = parent.attrib["link"]
    body_id = body_ids.get(current, 0 if current == base_link else -1)
    if body_id < 0:
        raise SimulationError("MUJOCO_FLANGE_BODY_MISSING", target_link)
    position = np.zeros(3)
    rotation = np.eye(3)
    for child_position, child_rotation in reversed(transforms):
        position = position + rotation @ child_position
        rotation = rotation @ child_rotation
    return body_id, position, rotation


class MuJoCoRobot:
    """A fixed-base serial URDF loaded into MuJoCo without dynamics control."""

    def __init__(self, directory: Path, manifest: dict):
        urdf_path = directory / "robot.urdf"
        try:
            self.model = mujoco.MjModel.from_xml_path(str(urdf_path))
        except Exception as error:
            raise SimulationError("MUJOCO_COMPILE_FAILED", str(error)) from error
        self.data = mujoco.MjData(self.model)
        self.manifest = manifest
        self.names = [joint["name"] for joint in manifest["joints"]]
        self.limits = np.asarray(
            [[float(joint["lower"]), float(joint["upper"])] for joint in manifest["joints"]]
        )
        self.qpos_addresses = []
        compiled_names = []
        for joint_index in range(self.model.njnt):
            name = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_JOINT, joint_index)
            if name:
                compiled_names.append(name)
                self.qpos_addresses.append(int(self.model.jnt_qposadr[joint_index]))
        if compiled_names != self.names:
            raise SimulationError(
                "MUJOCO_JOINT_ORDER_MISMATCH",
                {"expected": self.names, "actual": compiled_names},
            )
        body_ids = {
            name: body_index
            for body_index in range(self.model.nbody)
            if (name := mujoco.mj_id2name(
                self.model, mujoco.mjtObj.mjOBJ_BODY, body_index
            ))
        }
        (
            self.flange_body,
            self.flange_position_in_body,
            self.flange_rotation_in_body,
        ) = _resolve_compiled_frame(
            urdf_path,
            manifest["flange_link"],
            manifest["base_link"],
            body_ids,
        )
        self.allowed_contacts = {
            frozenset(pair)
            for pair in manifest.get("allowed_contacts", [])
            if isinstance(pair, list) and len(pair) == 2
        }
        mujoco.mj_forward(self.model, self.data)

    def _flange_world_frame(self) -> tuple[np.ndarray, np.ndarray]:
        body_rotation = np.asarray(self.data.xmat[self.flange_body]).reshape(3, 3)
        position = (
            np.asarray(self.data.xpos[self.flange_body])
            + body_rotation @ self.flange_position_in_body
        )
        rotation = body_rotation @ self.flange_rotation_in_body
        quaternion_wxyz = np.empty(4)
        mujoco.mju_mat2Quat(quaternion_wxyz, rotation.reshape(-1))
        return position, quaternion_wxyz

    def set_positions(self, positions) -> None:
        values = np.asarray(positions, dtype=float)
        if values.shape != (len(self.names),) or not np.all(np.isfinite(values)):
            raise SimulationError("INVALID_JOINT_POSITIONS")
        if np.any(values < self.limits[:, 0]) or np.any(values > self.limits[:, 1]):
            raise SimulationError("JOINT_LIMIT_EXCEEDED")
        self.data.qpos[:] = 0
        for address, value in zip(self.qpos_addresses, values):
            self.data.qpos[address] = value
        mujoco.mj_forward(self.model, self.data)

    def pose(self) -> Pose:
        position, quaternion_wxyz = self._flange_world_frame()
        return Pose(
            tuple(float(value) for value in position),
            (
                float(quaternion_wxyz[1]),
                float(quaternion_wxyz[2]),
                float(quaternion_wxyz[3]),
                float(quaternion_wxyz[0]),
            ),
        )

    def collisions(self) -> list[dict]:
        contacts = []
        for index in range(self.data.ncon):
            contact = self.data.contact[index]
            body_a = int(self.model.geom_bodyid[contact.geom1])
            body_b = int(self.model.geom_bodyid[contact.geom2])
            name_a = (
                self.manifest["base_link"]
                if body_a == 0
                else mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_BODY, body_a)
            )
            name_b = (
                self.manifest["base_link"]
                if body_b == 0
                else mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_BODY, body_b)
            )
            name_a = name_a or "world"
            name_b = name_b or "world"
            if name_a == name_b or frozenset((name_a, name_b)) in self.allowed_contacts:
                continue
            contacts.append(
                {
                    "body_a": name_a,
                    "body_b": name_b,
                    "distance_m": float(contact.dist),
                }
            )
        return contacts

    def collision_free(self, positions) -> bool:
        try:
            self.set_positions(positions)
        except SimulationError:
            return False
        return not self.collisions()

    def validate_reference_poses(self, path: Path) -> dict:
        document = json.loads(path.read_text(encoding="utf-8"))
        position_tolerance = float(document["position_tolerance_m"])
        orientation_tolerance = float(document["orientation_tolerance_rad"])
        if position_tolerance <= 0 or orientation_tolerance <= 0:
            raise SimulationError("INVALID_REFERENCE_TOLERANCE")
        results = []
        for reference in document["poses"]:
            self.set_positions([reference["joint_positions"][name] for name in self.names])
            actual = self.pose()
            expected = reference["flange_pose"]
            position_error = float(
                np.linalg.norm(
                    np.asarray(actual.position_m) - np.asarray(expected["position_m"], dtype=float)
                )
            )
            orientation_error = _angular_distance_xyzw(
                actual.orientation_xyzw, expected["orientation_xyzw"]
            )
            collisions = self.collisions()
            passed = (
                position_error <= position_tolerance
                and orientation_error <= orientation_tolerance
                and not collisions
            )
            results.append(
                {
                    "name": reference["name"],
                    "passed": passed,
                    "position_error_m": position_error,
                    "orientation_error_rad": orientation_error,
                    "unexpected_contacts": collisions,
                    "actual_flange_pose": {
                        "position_m": actual.position_m,
                        "orientation_xyzw": actual.orientation_xyzw,
                    },
                }
            )
        return {
            "reference_validation": "passed" if all(result["passed"] for result in results) else "failed",
            "position_tolerance_m": position_tolerance,
            "orientation_tolerance_rad": orientation_tolerance,
            "reference_results": results,
        }

    def inverse_kinematics(
        self,
        target_position_m,
        target_orientation_xyzw=None,
        attempts: int = 12,
        iterations: int = 250,
        damping: float = 0.03,
        tolerance_m: float = 0.001,
        seeds=None,
    ) -> list[float]:
        """Solve collision-free IK with deterministic multi-start damped least squares."""
        target_position = np.asarray(target_position_m, dtype=float)
        if target_position.shape != (3,) or not np.all(np.isfinite(target_position)):
            raise SimulationError("INVALID_IK_TARGET")
        target_quaternion = None
        if target_orientation_xyzw is not None:
            target_quaternion = np.asarray(target_orientation_xyzw, dtype=float)
            if target_quaternion.shape != (4,) or not np.all(np.isfinite(target_quaternion)):
                raise SimulationError("INVALID_IK_TARGET")
            target_quaternion /= np.linalg.norm(target_quaternion)
        rng = np.random.default_rng(0)
        initial_seeds = []
        if seeds is not None:
            for seed in seeds:
                values = np.asarray(seed, dtype=float)
                if values.shape != (len(self.names),) or not np.all(np.isfinite(values)):
                    raise SimulationError("INVALID_JOINT_POSITIONS")
                if np.any(values < self.limits[:, 0]) or np.any(values > self.limits[:, 1]):
                    raise SimulationError("JOINT_LIMIT_EXCEEDED")
                initial_seeds.append(values.copy())
        initial_seeds.append(np.clip(np.zeros(len(self.names)), self.limits[:, 0], self.limits[:, 1]))
        initial_seeds.extend(rng.uniform(self.limits[:, 0], self.limits[:, 1]) for _ in range(max(0, attempts - 1)))
        jacobian_position = np.zeros((3, self.model.nv))
        jacobian_rotation = np.zeros((3, self.model.nv))
        for seed in initial_seeds:
            positions = np.asarray(seed, dtype=float)
            for _ in range(iterations):
                self.set_positions(positions)
                pose = self.pose()
                position_error = target_position - np.asarray(pose.position_m)
                if target_quaternion is None:
                    error = position_error
                else:
                    _, current_wxyz = self._flange_world_frame()
                    target_wxyz = np.asarray(
                        [target_quaternion[3], target_quaternion[0], target_quaternion[1], target_quaternion[2]]
                    )
                    conjugate = np.asarray([current_wxyz[0], -current_wxyz[1], -current_wxyz[2], -current_wxyz[3]])
                    rotation_error = np.empty(3)
                    relative = np.empty(4)
                    mujoco.mju_mulQuat(relative, target_wxyz, conjugate)
                    mujoco.mju_quat2Vel(rotation_error, relative, 1.0)
                    error = np.concatenate((position_error, rotation_error))
                if np.linalg.norm(position_error) <= tolerance_m and (
                    target_quaternion is None
                    or _angular_distance_xyzw(pose.orientation_xyzw, target_quaternion) <= 0.01
                ):
                    if not self.collisions():
                        return [float(value) for value in positions]
                    break
                mujoco.mj_jac(
                    self.model,
                    self.data,
                    jacobian_position,
                    jacobian_rotation,
                    np.asarray(pose.position_m),
                    self.flange_body,
                )
                jacobian_full = jacobian_position if target_quaternion is None else np.vstack((jacobian_position, jacobian_rotation))
                jacobian = jacobian_full[:, : len(self.names)]
                delta = jacobian.T @ np.linalg.solve(
                    jacobian @ jacobian.T + damping * damping * np.eye(len(error)), error
                )
                positions = np.clip(positions + np.clip(delta, -0.15, 0.15), self.limits[:, 0], self.limits[:, 1])
        raise SimulationError("IK_SOLUTION_NOT_FOUND")


def rrt_connect(
    start,
    goal,
    limits,
    collision_free: Callable[[np.ndarray], bool],
    *,
    step: float = 0.12,
    segment_step: float = 0.04,
    iterations: int = 4000,
) -> list[list[float]]:
    """Plan a deterministic RRT-Connect path in joint space."""
    start = np.asarray(start, dtype=float)
    goal = np.asarray(goal, dtype=float)
    limits = np.asarray(limits, dtype=float)
    if start.shape != goal.shape or limits.shape != (len(start), 2):
        raise SimulationError("INVALID_PLANNING_INPUT")

    def segment_free(first, second):
        count = max(1, int(math.ceil(np.linalg.norm(second - first) / segment_step)))
        return all(collision_free(first + (second - first) * index / count) for index in range(count + 1))

    if not collision_free(start) or not collision_free(goal):
        raise SimulationError("PLANNING_ENDPOINT_IN_COLLISION")
    if segment_free(start, goal):
        return [start.tolist(), goal.tolist()]
    rng = np.random.default_rng(0)
    trees = [([start], [-1]), ([goal], [-1])]

    def extend(tree, target):
        nodes, parents = tree
        nearest_index = int(np.argmin([np.linalg.norm(node - target) for node in nodes]))
        nearest = nodes[nearest_index]
        distance = np.linalg.norm(target - nearest)
        candidate = target if distance <= step else nearest + (target - nearest) * (step / distance)
        if not segment_free(nearest, candidate):
            return None
        nodes.append(candidate)
        parents.append(nearest_index)
        return len(nodes) - 1

    def path(tree, index):
        nodes, parents = tree
        result = []
        while index >= 0:
            result.append(nodes[index])
            index = parents[index]
        return result[::-1]

    for iteration in range(iterations):
        first, second = trees[iteration % 2], trees[(iteration + 1) % 2]
        sample = goal if iteration % 10 == 0 else rng.uniform(limits[:, 0], limits[:, 1])
        first_index = extend(first, sample)
        if first_index is None:
            continue
        target = first[0][first_index]
        while True:
            second_index = extend(second, target)
            if second_index is None:
                break
            reached = np.linalg.norm(second[0][second_index] - target) <= 1e-9
            if reached:
                first_path = path(first, first_index)
                second_path = path(second, second_index)
                combined = first_path + second_path[::-1]
                if iteration % 2:
                    combined = combined[::-1]
                return [[float(value) for value in node] for node in combined]
    raise SimulationError("PLANNING_PATH_NOT_FOUND")
