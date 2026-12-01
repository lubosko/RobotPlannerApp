"""Regression tests for eye-in-hand calibration conditioning and residuals."""

from __future__ import annotations

import math
import unittest

import numpy as np

from robot_planner.calibration import _inverse, _rotation_matrix, solve_eye_in_hand
from robot_planner.rgbd import RgbdError


def transform(rotation, translation):
    value = np.eye(4)
    value[:3, :3] = rotation
    value[:3, 3] = translation
    return value


def example_observations(*, diverse=True):
    camera = transform(
        _rotation_matrix(np.radians([12.0, -7.0, 87.0])),
        np.array([0.11, -0.04, 0.035]),
    )
    target = transform(
        _rotation_matrix(np.radians([2.0, 3.0, 25.0])),
        np.array([0.31, 0.42, 0.025]),
    )
    observations = []
    for index, yaw in enumerate((0.0, 15.0, 25.0, -22.0, -8.0, 20.0)):
        roll = (0.0, 0.0, 0.0, 5.0, -4.0, 3.0)[index] if diverse else 0.0
        pitch = (0.0, 0.0, 0.0, 2.0, 7.0, 18.0)[index] if diverse else 0.0
        flange = transform(
            _rotation_matrix(np.radians([roll, pitch, yaw])),
            np.array([0.42 + index * 0.012, 0.18 - index * 0.009, 0.52]),
        )
        camera_to_target = _inverse(camera) @ _inverse(flange) @ target
        if diverse:
            camera_to_target[:3, :3] = (
                _rotation_matrix(
                    np.radians([0.03 * index, -0.02 * index, 0.01 * index])
                )
                @ camera_to_target[:3, :3]
            )
            camera_to_target[:3, 3] += np.array(
                [0.0001 * math.sin(index), 0.0001 * math.cos(index), 0.0]
            )
        observations.append(
            {
                "base_to_flange": flange.tolist(),
                "camera_to_target": camera_to_target.tolist(),
            }
        )
    return observations, camera


class HandEyeSolverTests(unittest.TestCase):
    def test_diverse_noisy_poses_recover_a_consistent_camera_transform(self):
        observations, expected_camera = example_observations()

        result = solve_eye_in_hand(observations)
        actual_camera = np.array(result["flange_to_camera"])

        self.assertEqual(result["observations"], 6)
        self.assertLess(result["translation_rms_m"], 0.002)
        self.assertLess(result["rotation_rms_deg"], 0.5)
        self.assertLess(
            np.linalg.norm(actual_camera[:3, 3] - expected_camera[:3, 3]),
            0.005,
        )
        self.assertAlmostEqual(np.linalg.det(actual_camera[:3, :3]), 1.0, places=6)

    def test_same_axis_rotations_are_rejected_as_underdetermined(self):
        observations, _ = example_observations(diverse=False)

        with self.assertRaises(RgbdError) as rejected:
            solve_eye_in_hand(observations)

        self.assertEqual(rejected.exception.code, "HAND_EYE_POSE_DIVERSITY_LOW")


if __name__ == "__main__":
    unittest.main()
