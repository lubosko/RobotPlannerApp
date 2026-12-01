# SPDX-License-Identifier: Apache-2.0
import unittest

from rp_driver_kit import DriverError, validate_settings


class SettingsTests(unittest.TestCase):
    def test_types_enum_ranges_and_device_precedence(self):
        schema = {"vendor": {"power": {"type": "integer", "minimum": 0, "maximum": 20, "step": 2},
                             "mode": {"type": "string", "enum": ["normal", "accurate"]},
                             "enabled": {"type": "boolean"}, "ratio": {"type": "number"}}}
        ranges = {"vendor": {"power": {"min": 2, "max": 10, "step": 2}}}
        validate_settings({"vendor": {"power": 4, "mode": "accurate", "enabled": True, "ratio": 0.5}}, schema, ranges)
        for settings in ({"unknown": {}}, {"vendor": {"missing": 1}}, {"vendor": {"power": True}},
                         {"vendor": {"power": 12}}, {"vendor": {"power": 3}}, {"vendor": {"mode": "bad"}},
                         {"vendor": {"enabled": 1}}, {"vendor": {"ratio": float("nan")}}):
            with self.subTest(settings=settings), self.assertRaises(DriverError) as error:
                validate_settings(settings, schema, ranges)
            self.assertEqual(error.exception.code, "SETTINGS_INVALID")
