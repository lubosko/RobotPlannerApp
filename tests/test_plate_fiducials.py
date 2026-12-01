"""Server side of the reference markers (plan point 6): teaching, check, correction."""

import math
import time
import unittest
from unittest import mock

from robot_planner.core import Rejected
from tests import test_operator_run as base

# Where the markers really are (model base, m) and a camera that sees them
# shifted by (10, -5) mm and turned by 2 degrees about their centroid.
TAUGHT = {0: [0.10, 0.50, 0.02], 1: [0.35, 0.50, 0.02], 2: [0.35, 0.40, 0.02], 3: [0.10, 0.40, 0.02]}


def seen_by_camera(point, shift=(0.010, -0.005), turn_deg=2.0):
    cx = sum(p[0] for p in TAUGHT.values()) / 4
    cy = sum(p[1] for p in TAUGHT.values()) / 4
    a = math.radians(turn_deg)
    x, y = point[0] - cx, point[1] - cy
    return [cx + x * math.cos(a) - y * math.sin(a) + shift[0], cy + x * math.sin(a) + y * math.cos(a) + shift[1], point[2] + 0.001]


CELL = {"id": "cell", "revision": 1, "status": "verified",
        "inspect_a": {"joint_positions": [0.0] * 6, "camera_to_base": [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]],
                      "detection_region": [0.1, 0.1, 0.8, 0.8]}}


class PlateFiducialTests(unittest.TestCase):
    setUp = base.OperatorStartTests.setUp
    command = base.OperatorStartTests.command

    def prepare(self, seen=None):
        core = self.app.state.planner
        seen = seen or {i: seen_by_camera(p) for i, p in TAUGHT.items()}
        markers = [{"id": i, "centre_px": [100 * i, 100], "side_px": 85.0} for i in seen]
        core._ai_at_inspect_a = lambda p: CELL
        core._capture_physical = lambda location: {"asset_id": "a" * 32, "bundle": "x", "capture": {"aligned": True}}
        core.camera.detect_markers = lambda bundle, spec: {"passed": True, "markers": markers}
        patch = mock.patch("robot_planner.fiducials.marker_base_points", lambda bundle, found, camera_to_base: dict(seen))
        patch.start()
        self.addCleanup(patch.stop)
        return core

    def touch(self, core, marker_id, base_m):
        x, y, z = base_m
        # The controller world is the model base turned -90 degrees about Z.
        core.controller_joint_state = {
            "received_time_ns": time.time_ns(),
            "positions": [0.0] * 6,
            "controller_pose_raw": {"xyz_mm": [y * 1000.0, -x * 1000.0, z * 1000.0]},
        }
        return self.command("fiducials.touch", {"id": marker_id})

    def teach(self, core):
        self.command("fiducials.capture", {"cell_profile_id": "cell"})
        for marker_id, point in TAUGHT.items():
            self.touch(core, marker_id, point)
        return self.command("fiducials.save", {})

    def test_teaching_stores_the_touched_points_and_reports_the_correction(self):
        core = self.prepare()
        saved = self.teach(core)
        self.assertTrue(saved["fiducials"]["enabled"])
        for marker_id, point in TAUGHT.items():
            for got, want in zip(saved["fiducials"]["markers"][str(marker_id)]["base_m"], point):
                self.assertAlmostEqual(got, want, places=6)
        self.assertAlmostEqual(saved["correction"]["rotation_deg"], -2.0, places=3)
        self.assertLess(saved["correction"]["max_residual_m"], 1e-6)
        self.assertEqual(self.client.get("/api/v1/state").json()["plate_fiducials"]["enabled"], True)

    def test_a_capture_is_corrected_onto_the_taught_plate(self):
        core = self.prepare()
        self.teach(core)
        truth = [0.22, 0.46, 0.03]
        result = core._apply_plate_correction(
            {"asset_id": "b" * 32, "bundle": "x"}, CELL["inspect_a"],
            {"candidates": [{"position_base_m": seen_by_camera(truth)}]},
        )
        for got, want in zip(result["candidates"][0]["position_base_m"], truth):
            self.assertAlmostEqual(got, want, places=5)
        self.assertIn("plate_correction", result)

    def test_a_moved_marker_stops_the_run(self):
        core = self.prepare()
        self.teach(core)
        moved = {i: seen_by_camera(p) for i, p in TAUGHT.items()}
        moved[2] = [moved[2][0] + 0.008, moved[2][1], moved[2][2]]
        self.prepare(moved)
        with self.assertRaises(Rejected) as refused:
            core._apply_plate_correction({"asset_id": "b" * 32, "bundle": "x"}, CELL["inspect_a"], {"candidates": []})
        self.assertEqual(refused.exception.code, "FIDUCIALS_INCONSISTENT")

    def test_too_few_markers_stop_the_run(self):
        core = self.prepare()
        self.teach(core)
        self.prepare({i: seen_by_camera(TAUGHT[i]) for i in (0, 1)})
        with self.assertRaises(Rejected) as refused:
            core._apply_plate_correction({"asset_id": "b" * 32, "bundle": "x"}, CELL["inspect_a"], {"candidates": []})
        self.assertEqual(refused.exception.code, "FIDUCIALS_NOT_FOUND")

    def test_without_taught_markers_nothing_changes(self):
        core = self.prepare()
        result = {"candidates": [{"position_base_m": [0.2, 0.4, 0.02]}]}
        self.assertIs(core._apply_plate_correction({"bundle": "x"}, CELL["inspect_a"], result), result)
        self.assertEqual(result["candidates"][0]["position_base_m"], [0.2, 0.4, 0.02])

    def test_switched_off_markers_are_not_used(self):
        core = self.prepare()
        self.teach(core)
        self.command("fiducials.enable", {"enabled": False})
        result = {"candidates": [{"position_base_m": [0.2, 0.4, 0.02]}]}
        core._apply_plate_correction({"bundle": "x"}, CELL["inspect_a"], result)
        self.assertEqual(result["candidates"][0]["position_base_m"], [0.2, 0.4, 0.02])

    def test_saving_needs_three_touched_markers(self):
        core = self.prepare()
        self.command("fiducials.capture", {"cell_profile_id": "cell"})
        self.touch(core, 0, TAUGHT[0])
        self.touch(core, 1, TAUGHT[1])
        self.assertEqual(self.command("fiducials.save", {}, 409)["detail"], "FIDUCIALS_TOO_FEW")


if __name__ == "__main__":
    unittest.main()


class CornerReferenceTests(unittest.TestCase):
    setUp = base.OperatorStartTests.setUp
    command = base.OperatorStartTests.command

    def test_the_reference_point_of_a_marker_is_its_corner_0(self):
        core = self.app.state.planner
        corners = [[100.0, 200.0], [185.0, 201.0], [184.0, 286.0], [99.0, 285.0]]
        core.camera.detect_markers = lambda bundle, spec: {
            "passed": True, "markers": [{"id": 0, "corners_px": corners, "centre_px": [142.0, 243.0], "side_px": 85.0}],
        }
        asked = []

        def points(bundle, markers, camera_to_base):
            asked.extend(markers)
            return {0: [0.1, 0.5, 0.02]}

        with mock.patch("robot_planner.fiducials.marker_base_points", points):
            markers, found = core._fiducial_points("x", CELL["inspect_a"]["camera_to_base"])
        self.assertEqual(asked[0]["centre_px"], corners[0])
        self.assertEqual(markers[0]["reference_px"], corners[0])
        self.assertEqual(found, {0: [0.1, 0.5, 0.02]})
