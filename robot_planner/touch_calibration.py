"""Camera mounting from reference touches (2026-10-19).

A reference measurement pairs the camera's point of a marked part with the
robot's tool position when it touches the mark. Given several of them, taken
from different camera heights, the camera's pose on the flange is corrected so
that the camera's points land on the touched ones. The ChArUco calibration is
the starting guess; on this cell its result varied by 5 to 16 mm between runs
while every run reported a sub-millimetre fit.

Frames: the controller's world is the model base turned -90 degrees about Z,
(X, Y, Z) = (y, -x, z). Touches are positions of the controller's tool
(``TOOLplan1``). A touch made with a pin instead of the vacuum cup is moved by
the pin's offset, measured once by touching the same mark with both.
"""

from __future__ import annotations

import math

import numpy as np


class TouchCalibrationError(RuntimeError):
    def __init__(self, code: str):
        super().__init__(code)
        self.code = code


MINIMUM_MEASUREMENTS = 6


def controller_to_model(point_mm):
    x, y, z = (float(value) for value in point_mm)
    return np.array([-y, x, z]) / 1000.0


def model_to_controller(point_m):
    x, y, z = (float(value) for value in point_m)
    return [round(1000.0 * y, 2), round(-1000.0 * x, 2), round(1000.0 * z, 2)]


def _rotation(vector):
    angle = float(np.linalg.norm(vector))
    if angle < 1e-12:
        return np.eye(3)
    axis = vector / angle
    k = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    return np.eye(3) + math.sin(angle) * k + (1 - math.cos(angle)) * k @ k


def _correction(parameters):
    transform = np.eye(4)
    transform[:3, :3] = _rotation(parameters[:3])
    transform[:3, 3] = parameters[3:]
    return transform


def prepare(measurements, cells, calibrations, pin_offset_mm=None):
    """Rows of (base_to_flange, point in camera frame, touch in model base).

    ``cells`` maps (cell id, revision) to the cell profile the measurement was
    taken with, ``calibrations`` maps calibration id to its flange_to_camera.
    """

    rows = []
    for measurement in measurements:
        cell = cells[(measurement["cell_profile_id"], measurement["cell_profile_revision"])]
        camera_to_base = np.asarray(cell["inspect_a"]["camera_to_base"], dtype=float)
        flange_to_camera = np.asarray(calibrations[cell["calibration_profile_id"]], dtype=float)
        base_to_flange = camera_to_base @ np.linalg.inv(flange_to_camera)
        base_point = controller_to_model(measurement["camera_mm"])
        camera_point = (np.linalg.inv(camera_to_base) @ np.r_[base_point, 1.0])[:3]
        touch = list(measurement["touch_mm"])
        if pin_offset_mm is not None:
            touch = [touch[axis] + pin_offset_mm[axis] for axis in range(3)]
        rows.append((base_to_flange, camera_point, controller_to_model(touch)))
    return rows


def solve(rows, flange_to_camera):
    """The corrected flange_to_camera and the residuals in controller mm."""

    if len(rows) < MINIMUM_MEASUREMENTS:
        raise TouchCalibrationError("TOUCH_CALIBRATION_TOO_FEW")
    start = np.asarray(flange_to_camera, dtype=float)

    def residuals(parameters):
        corrected = start @ _correction(parameters)
        return np.concatenate([
            (base_to_flange @ corrected @ np.r_[camera_point, 1.0])[:3] - touch
            for base_to_flange, camera_point, touch in rows
        ])

    parameters = np.zeros(6)
    for _ in range(50):
        current = residuals(parameters)
        jacobian = np.zeros((current.size, 6))
        for column in range(6):
            step = np.zeros(6)
            step[column] = 1e-6
            jacobian[:, column] = (residuals(parameters + step) - current) / 1e-6
        update = np.linalg.lstsq(jacobian, current, rcond=None)[0]
        parameters = parameters - update
        if float(np.linalg.norm(update)) < 1e-10:
            break
    before = residuals(np.zeros(6)).reshape(-1, 3)
    after = residuals(parameters).reshape(-1, 3)
    if not np.all(np.isfinite(after)):
        raise TouchCalibrationError("TOUCH_CALIBRATION_DIVERGED")
    corrected = start @ _correction(parameters)

    def controller_rows(values):
        # Residual vectors turned into the controller's axes, in mm.
        return [[round(1000.0 * float(row[1]), 2), round(-1000.0 * float(row[0]), 2), round(1000.0 * float(row[2]), 2)] for row in values]

    def rms(values):
        return [round(float(math.sqrt(np.mean(np.square(column)))), 2) for column in np.asarray(values).T]

    before_mm, after_mm = controller_rows(before), controller_rows(after)
    return {
        "flange_to_camera": corrected.round(10).tolist(),
        "correction": {
            "rotation_deg": [round(math.degrees(float(value)), 3) for value in parameters[:3]],
            "translation_mm": [round(1000.0 * float(value), 2) for value in parameters[3:]],
        },
        "before_mm": before_mm,
        "after_mm": after_mm,
        "rms_before_mm": rms(before_mm),
        "rms_after_mm": rms(after_mm),
        "max_after_mm": round(max(math.sqrt(sum(value * value for value in row)) for row in after_mm), 2),
    }
