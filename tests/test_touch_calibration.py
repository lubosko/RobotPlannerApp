"""Camera mounting corrected from reference touches."""

import math
import unittest

import numpy as np

from robot_planner.touch_calibration import (
    TouchCalibrationError,
    _correction,
    model_to_controller,
    prepare,
    solve,
)


def flange_pose(height):
    pose = np.eye(4)
    pose[:3, :3] = np.diag([1.0, -1.0, -1.0])  # tool pointing down
    pose[:3, 3] = [0.22, 0.45, height]
    return pose


TRUE = np.eye(4)
TRUE[:3, 3] = [0.105, -0.033, 0.03]
USED = TRUE @ _correction(np.array([0.03, -0.01, 0.05, 0.004, -0.008, 0.002]))
FLANGE_TO_CAMERA_INVERSE = None


def measurements(pin_offset_mm=(0.0, 0.0, 0.0)):
    cells, rows = {}, []
    for revision, height in ((1, 0.55), (2, 0.65), (3, 0.75)):
        base_to_flange = flange_pose(height)
        cells[("cell", revision)] = {
            "calibration_profile_id": "used",
            "inspect_a": {"camera_to_base": (base_to_flange @ USED).tolist()},
        }
        for x, y in ((0.19, 0.40), (0.25, 0.50), (0.30, 0.43)):
            touch = np.array([x, y, 0.07])
            camera_point = np.linalg.inv(base_to_flange @ TRUE) @ np.r_[touch, 1.0]
            seen = (base_to_flange @ USED @ camera_point)[:3]
            rows.append({
                "cell_profile_id": "cell",
                "cell_profile_revision": revision,
                "camera_mm": model_to_controller(seen),
                "touch_mm": [value - offset for value, offset in zip(model_to_controller(touch), pin_offset_mm)],
            })
    return rows, cells


class TouchCalibrationTests(unittest.TestCase):
    def test_the_true_mounting_is_recovered(self):
        rows, cells = measurements()
        prepared = prepare(rows, cells, {"used": USED})
        result = solve(prepared, USED)
        self.assertGreater(max(result["rms_before_mm"]), 3.0)
        self.assertLess(max(result["rms_after_mm"]), 0.05)
        corrected = np.array(result["flange_to_camera"])
        self.assertLess(float(np.abs(corrected[:3, 3] - TRUE[:3, 3]).max()) * 1000, 0.5)

    def test_a_pin_offset_is_taken_back_out(self):
        offset = (3.0, -11.0, 1.5)
        rows, cells = measurements(pin_offset_mm=offset)
        prepared = prepare(rows, cells, {"used": USED}, pin_offset_mm=list(offset))
        self.assertLess(max(solve(prepared, USED)["rms_after_mm"]), 0.05)

    def test_too_few_measurements_are_refused(self):
        rows, cells = measurements()
        with self.assertRaises(TouchCalibrationError):
            solve(prepare(rows[:5], cells, {"used": USED}), USED)


if __name__ == "__main__":
    unittest.main()
