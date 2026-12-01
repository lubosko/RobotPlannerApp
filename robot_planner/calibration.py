"""Eye-in-hand calibration helpers with explicit residual validation."""

from __future__ import annotations

import math
import numpy as np

from .rgbd import RgbdError, validate_transform


def _inverse(transform):
    rotation = transform[:3, :3]
    translation = transform[:3, 3]
    result = np.eye(4)
    result[:3, :3] = rotation.T
    result[:3, 3] = -(rotation.T @ translation)
    return result


def _rotation_vector(rotation):
    cosine = max(-1.0, min(1.0, (np.trace(rotation) - 1.0) / 2.0))
    angle = math.acos(cosine)
    skew = np.array(
        [
            rotation[2, 1] - rotation[1, 2],
            rotation[0, 2] - rotation[2, 0],
            rotation[1, 0] - rotation[0, 1],
        ]
    )
    if angle < 1e-8:
        return skew / 2.0
    if math.pi - angle < 1e-5:
        eigenvalues, eigenvectors = np.linalg.eig(rotation)
        axis = np.real(eigenvectors[:, np.argmin(abs(eigenvalues - 1.0))])
        axis /= np.linalg.norm(axis)
        return axis * angle
    return skew * (angle / (2.0 * math.sin(angle)))


def _rotation_matrix(vector):
    angle = float(np.linalg.norm(vector))
    x, y, z = vector
    skew = np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]])
    if angle < 1e-8:
        return np.eye(3) + skew + 0.5 * skew @ skew
    return (
        np.eye(3)
        + (math.sin(angle) / angle) * skew
        + ((1.0 - math.cos(angle)) / angle**2) * skew @ skew
    )


def _transform(rotation, translation):
    result = np.eye(4)
    result[:3, :3] = rotation
    result[:3, 3] = translation
    return result


def solve_eye_in_hand(observations: list[dict]) -> dict:
    """Solve flange-to-camera from paired robot and ChArUco target poses."""

    if not 5 <= len(observations) <= 100:
        raise RgbdError("HAND_EYE_OBSERVATIONS_REQUIRED")
    pairs = []
    for value in observations:
        base_to_flange = validate_transform(value["base_to_flange"])
        camera_to_target = validate_transform(value["camera_to_target"])
        pairs.append((base_to_flange, camera_to_target))
    relative = []
    for first_index in range(len(pairs)):
        first_flange, first_target = pairs[first_index]
        for second_index in range(first_index + 1, len(pairs)):
            second_flange, second_target = pairs[second_index]
            a = _inverse(second_flange) @ first_flange
            b = second_target @ _inverse(first_target)
            flange_rotation = _rotation_vector(a[:3, :3])
            target_rotation = _rotation_vector(b[:3, :3])
            if max(np.linalg.norm(flange_rotation), np.linalg.norm(target_rotation)) > math.radians(2):
                relative.append((a, b, flange_rotation, target_rotation))
    if len(relative) < 3:
        raise RgbdError("HAND_EYE_POSE_DIVERSITY_LOW")

    rotation_pairs = np.array([value[3] for value in relative])
    if np.linalg.svd(rotation_pairs, compute_uv=False)[1] < math.radians(1):
        raise RgbdError("HAND_EYE_POSE_DIVERSITY_LOW")
    covariance = sum(np.outer(value[2], value[3]) for value in relative)
    u, _, vt = np.linalg.svd(covariance)
    rotation = u @ np.diag([1.0, 1.0, np.linalg.det(u @ vt)]) @ vt
    left = np.vstack([a[:3, :3] - np.eye(3) for a, _, _, _ in relative])
    right = np.hstack([rotation @ b[:3, 3] - a[:3, 3] for a, b, _, _ in relative])
    if np.linalg.matrix_rank(left) < 3:
        raise RgbdError("HAND_EYE_POSE_DIVERSITY_LOW")
    translation = np.linalg.lstsq(left, right, rcond=None)[0]
    initial_camera = _transform(rotation, translation)
    initial_target = pairs[0][0] @ initial_camera @ pairs[0][1]

    def evaluate(parameters):
        camera = _transform(
            _rotation_matrix(parameters[:3]) @ initial_camera[:3, :3],
            initial_camera[:3, 3] + parameters[3:6],
        )
        target = _transform(
            _rotation_matrix(parameters[6:9]) @ initial_target[:3, :3],
            initial_target[:3, 3] + parameters[9:12],
        )
        projections = [flange @ camera @ observation for flange, observation in pairs]
        # Scale each residual by the default position and angle acceptance limits.
        residual = np.concatenate(
            [
                np.r_[
                    (projection[:3, 3] - target[:3, 3]) / 0.002,
                    _rotation_vector(target[:3, :3].T @ projection[:3, :3])
                    / math.radians(0.5),
                ]
                for projection in projections
            ]
        )
        return residual, camera, target, projections

    parameters = np.zeros(12)
    for _ in range(20):
        residual, _, _, _ = evaluate(parameters)
        jacobian = np.empty((len(residual), len(parameters)))
        for index in range(len(parameters)):
            displaced = parameters.copy()
            displaced[index] += 1e-6
            jacobian[:, index] = (evaluate(displaced)[0] - residual) / 1e-6
        step = np.linalg.lstsq(jacobian, -residual, rcond=None)[0]
        if np.linalg.norm(step) < 1e-9:
            break
        current_cost = float(residual @ residual)
        for scale in (1.0, 0.5, 0.25, 0.125, 0.0625, 0.03125):
            candidate = parameters + scale * step
            candidate_residual = evaluate(candidate)[0]
            if float(candidate_residual @ candidate_residual) < current_cost:
                parameters = candidate
                break
        else:
            break

    _, flange_to_camera, target, projections = evaluate(parameters)
    position_errors = [
        float(np.linalg.norm(projection[:3, 3] - target[:3, 3]))
        for projection in projections
    ]
    angle_errors = [
        math.degrees(
            float(np.linalg.norm(_rotation_vector(target[:3, :3].T @ projection[:3, :3])))
        )
        for projection in projections
    ]
    return {
        "schema": "HandEyeCalibration.v1",
        "flange_to_camera": flange_to_camera.round(10).tolist(),
        "observations": len(pairs),
        "translation_rms_m": round(float(np.sqrt(np.mean(np.square(position_errors)))), 7),
        "rotation_rms_deg": round(float(np.sqrt(np.mean(np.square(angle_errors)))), 5),
        "verified": False,
    }


def camera_to_base(base_to_flange, flange_to_camera):
    return (validate_transform(base_to_flange) @ validate_transform(flange_to_camera)).tolist()


def transform_from_pose(position_m, orientation_xyzw):
    """Build a homogeneous transform from a normalized xyzw pose."""

    position = np.asarray(position_m, dtype=float)
    quaternion = np.asarray(orientation_xyzw, dtype=float)
    if position.shape != (3,) or quaternion.shape != (4,) or not (
        np.isfinite(position).all() and np.isfinite(quaternion).all()
    ):
        raise RgbdError("CALIBRATION_POSE_INVALID")
    norm = float(np.linalg.norm(quaternion))
    if not math.isclose(norm, 1.0, abs_tol=1e-5):
        raise RgbdError("CALIBRATION_POSE_INVALID")
    x, y, z, w = quaternion / norm
    rotation = np.asarray(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )
    transform = np.eye(4)
    transform[:3, :3] = rotation
    transform[:3, 3] = position
    return transform.tolist()
