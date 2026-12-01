"""A remembered plate correction lets the cell pick without markers (plan of 2026-10-30)."""

import copy
import itertools
import unittest
from unittest import mock

from robot_planner.core import Rejected
from tests import test_plate_fiducials as base

TRUTH = [0.22, 0.46, 0.03]


class PlateCorrectionFixedTests(unittest.TestCase):
    setUp = base.PlateFiducialTests.setUp
    command = base.PlateFiducialTests.command
    prepare = base.PlateFiducialTests.prepare
    touch = base.PlateFiducialTests.touch
    teach = base.PlateFiducialTests.teach

    def correct(self, core, inspect=None):
        return core._apply_plate_correction(
            {"asset_id": "b" * 32, "bundle": "x"}, inspect or base.CELL["inspect_a"],
            {"candidates": [{"position_base_m": base.seen_by_camera(TRUTH)}]},
        )["candidates"][0]["position_base_m"]

    def frozen(self):
        core = self.prepare()
        self.teach(core)
        value = self.command("fiducials.freeze", {})
        return core, value

    def test_freeze_then_pick_without_markers(self):
        core, value = self.frozen()
        self.assertEqual(value["captures"], 5)
        self.assertLess(value["spread_m"], 1e-9)
        self.assertEqual(self.client.get("/api/v1/state").json()["plate_correction_fixed"]["captures"], 5)
        self.command("fiducials.mode", {"mode": "fixed"})
        # No marker is seen any more: the remembered correction is used.
        core.camera.detect_markers = mock.Mock(side_effect=AssertionError("markers must not be read"))
        for got, want in zip(self.correct(core), TRUTH):
            self.assertAlmostEqual(got, want, places=5)
        # Deleting the markers keeps the remembered correction in use.
        self.command("fiducials.clear", {})
        for got, want in zip(self.correct(core), TRUTH):
            self.assertAlmostEqual(got, want, places=5)

    def test_another_inspect_pose_stops_the_run(self):
        core, _ = self.frozen()
        self.command("fiducials.mode", {"mode": "fixed"})
        moved = copy.deepcopy(base.CELL["inspect_a"])
        moved["joint_positions"][1] = 0.01
        with self.assertRaises(Rejected) as refused:
            self.correct(core, moved)
        self.assertEqual(refused.exception.code, "PLATE_CORRECTION_STALE")
        recalibrated = copy.deepcopy(base.CELL["inspect_a"])
        recalibrated["camera_to_base"][0][3] = 0.002
        with self.assertRaises(Rejected) as refused:
            self.correct(core, recalibrated)
        self.assertEqual(refused.exception.code, "PLATE_CORRECTION_STALE")

    def test_unstable_captures_are_not_remembered(self):
        core = self.prepare()
        self.teach(core)
        shifts = itertools.cycle([0.0, 0.003])

        def wobbling(bundle, found, camera_to_base):
            dx = next(shifts)
            return {i: [p[0] + dx, p[1], p[2]] for i, p in
                    ((i, base.seen_by_camera(t)) for i, t in base.TAUGHT.items())}

        with mock.patch("robot_planner.fiducials.marker_base_points", wobbling):
            refused = self.command("fiducials.freeze", {}, 409)
        self.assertEqual(refused["detail"], "PLATE_CORRECTION_UNSTABLE")
        self.assertIsNone(core.database.setting("plate_correction_fixed"))

    def test_fixed_mode_needs_a_remembered_correction(self):
        core = self.prepare()
        self.teach(core)
        self.assertEqual(self.command("fiducials.mode", {"mode": "fixed"}, 409)["detail"],
                         "PLATE_CORRECTION_NOT_FROZEN")
        self.assertEqual(self.command("fiducials.mode", {"mode": "other"}, 422)["detail"], "INVALID_PLATE_MODE")

    def test_check_reports_the_gap_to_the_remembered_correction(self):
        core, _ = self.frozen()
        answer = self.command("fiducials.check", {"cell_profile_id": "cell"})
        self.assertLess(answer["fixed_difference"]["max_m"], 1e-9)
        self.assertTrue(answer["fixed_difference"]["pose_matches"])

    def test_off_mode_leaves_points(self):
        core, _ = self.frozen()
        self.command("fiducials.mode", {"mode": "off"})
        self.assertEqual(self.correct(core), base.seen_by_camera(TRUTH))


if __name__ == "__main__":
    unittest.main()
