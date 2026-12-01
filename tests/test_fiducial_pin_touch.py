"""Marker touches are pin measurements at the tool TCP; no old offset is added (2026-10-27)."""

import unittest

from tests import test_plate_fiducials as base


class PinTouchTests(unittest.TestCase):
    setUp = base.PlateFiducialTests.setUp
    command = base.PlateFiducialTests.command
    prepare = base.PlateFiducialTests.prepare
    touch = base.PlateFiducialTests.touch

    def test_the_tcp_is_the_touched_point_even_with_an_old_pair(self):
        core = self.prepare()
        # A pin-ref / cup-ref pair from an earlier tool must not move the touch.
        core.database.set_setting("reference_measurements", [
            {"note": "pin-ref", "cell_profile_id": "c", "cell_profile_revision": 1,
             "touch_mm": [0, 0, 0], "camera_mm": [0, 0, 0]},
            {"note": "cup-ref", "cell_profile_id": "c", "cell_profile_revision": 1,
             "touch_mm": [4, 3, -3], "camera_mm": [0, 0, 0]},
        ])
        self.command("fiducials.capture", {"cell_profile_id": "cell"})
        point = list(base.TAUGHT.values())[0]
        record = self.touch(core, list(base.TAUGHT)[0], point)
        self.assertTrue(record["pin"])
        self.assertEqual(record["method"], "tool_tip")
        for got, want in zip(record["touch_m"], point):
            self.assertAlmostEqual(got, want, places=6)


if __name__ == "__main__":
    unittest.main()
