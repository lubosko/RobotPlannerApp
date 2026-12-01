"""Marker touches in progress survive restarts and new captures; save adds to taught markers (2026-10-28)."""

import unittest

from tests import test_plate_fiducials as base

IDS = list(base.TAUGHT)


class FiducialPendingTests(unittest.TestCase):
    setUp = base.PlateFiducialTests.setUp
    command = base.PlateFiducialTests.command
    prepare = base.PlateFiducialTests.prepare
    touch = base.PlateFiducialTests.touch

    def capture(self):
        return self.command("fiducials.capture", {"cell_profile_id": "cell"})

    def test_touches_are_stored_and_kept_by_a_new_capture(self):
        core = self.prepare()
        self.capture()
        self.touch(core, IDS[0], base.TAUGHT[IDS[0]])
        self.touch(core, IDS[1], base.TAUGHT[IDS[1]])
        # Nothing is held in memory: a restarted server reads the same setting.
        stored = core.database.setting("plate_fiducials_pending")
        self.assertEqual(sorted(stored["touches"]), sorted(str(i) for i in IDS[:2]))
        answer = self.capture()
        self.assertEqual(sorted(answer["touches"]), sorted(str(i) for i in IDS[:2]))
        state = self.client.get("/api/v1/state").json()["plate_fiducials_pending"]
        self.assertEqual(sorted(state["touches"]), sorted(str(i) for i in IDS[:2]))
        self.assertTrue(state["url"].endswith(answer["asset_id"]))
        for marker_id in IDS[2:]:
            self.touch(core, marker_id, base.TAUGHT[marker_id])
        saved = self.command("fiducials.save", {})
        self.assertEqual(sorted(saved["fiducials"]["markers"]), sorted(str(i) for i in IDS))
        self.assertIsNone(core.database.setting("plate_fiducials_pending"))
        self.assertIsNone(self.client.get("/api/v1/state").json()["plate_fiducials_pending"])

    def test_save_adds_a_marker_to_the_taught_ones(self):
        core = self.prepare()
        self.capture()
        for marker_id in IDS[:3]:
            self.touch(core, marker_id, base.TAUGHT[marker_id])
        first = self.command("fiducials.save", {})["fiducials"]["markers"]
        self.capture()
        self.touch(core, IDS[3], base.TAUGHT[IDS[3]])
        saved = self.command("fiducials.save", {})["fiducials"]["markers"]
        self.assertEqual(sorted(saved), sorted(str(i) for i in IDS))
        for key, value in first.items():
            self.assertEqual(saved[key], value)

    def test_save_needs_a_new_touch_and_discard_drops_them(self):
        core = self.prepare()
        self.capture()
        self.assertIn("FIDUCIAL_TOUCH_REQUIRED", str(self.command("fiducials.save", {}, expected=409)))
        self.touch(core, IDS[0], base.TAUGHT[IDS[0]])
        self.command("fiducials.discard", {})
        self.assertIsNone(core.database.setting("plate_fiducials_pending"))
        refused = self.command("fiducials.touch", {"id": IDS[0]}, expected=409)
        self.assertIn("FIDUCIAL_CAPTURE_REQUIRED", str(refused))


if __name__ == "__main__":
    unittest.main()
