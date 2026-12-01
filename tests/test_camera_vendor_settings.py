"""The vendor channel of camera settings (docs/CAMERA_CONTRACT.md, section 5.1)."""

import unittest

from robot_planner.core import Rejected, camera_settings


class VendorSettingsTests(unittest.TestCase):
    def test_vendor_scalars_pass_through(self):
        value = {"color": {"exposure": 120},
                 "vendor": {"depth_preset": "high_accuracy", "laser_power": 80, "filter": True, "gamma": 1.5}}
        self.assertEqual(camera_settings(value), value)

    def test_bad_vendor_entries_are_refused(self):
        for bad in ({"Bad-Key": 1}, {"a": None}, {"a": [1]}, {"a": {"b": 1}},
                    {"a": float("nan")}, {"a": "x" * 201}):
            with self.subTest(bad=bad), self.assertRaises(Rejected) as caught:
                camera_settings({"vendor": bad})
            self.assertEqual(caught.exception.code, "CAMERA_SETTINGS_INVALID")

    def test_unknown_channel_is_still_refused(self):
        with self.assertRaises(Rejected):
            camera_settings({"ir": {"exposure": 1}})


if __name__ == "__main__":
    unittest.main()
