"""Stage 2 on the server: millimetres and the OK/NG judgment (docs/VISION_TOOLS.md)."""

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from robot_planner.vision_judgment import DepthScale, add_measurements, depth_scale, judge

EDGE = {"type": "edge_pair", "name": "Width"}
COLOR = {"type": "color_sort", "name": "Colour", "colors": [{"id": 1}, {"id": 2}]}


def part(length_px=100.0, found=True, color_id=1, invalidated=False, e1=(600.0, 360.0), e2=(700.0, 360.0)):
    return {
        "center_px": [650.0, 360.0],
        "invalidated": invalidated,
        "children": [
            {"type": "edge_pair", "name": "Width", "found": found, "length_px": length_px if found else None,
             "edge1_px": list(e1), "edge2_px": list(e2)},
            {"type": "color_sort", "name": "Colour", "found": color_id is not None, "color_id": color_id},
        ],
    }


def bundle(folder, depth_mm=500.0, fx=600.0):
    raw = np.full((720, 1280), int(depth_mm), dtype=np.uint16)
    np.save(folder / "depth_raw.npy", raw)
    (folder / "report.json").write_text(json.dumps({
        "depth": {"scale_mm": 1.0},
        "projection_intrinsic": {"fx": fx, "fy": fx, "cx": 640.0, "cy": 360.0},
    }), encoding="utf-8")
    return folder


class MeasurementTests(unittest.TestCase):
    def test_depth_turns_pixels_into_millimetres(self):
        with tempfile.TemporaryDirectory() as temporary:
            scale = DepthScale(bundle(Path(temporary)))
            # 100 px at 500 mm with f = 600 px: 100 * 500 / 600 mm.
            self.assertAlmostEqual(scale.length_mm([650, 360], [600, 360], [700, 360]), 83.3333, places=3)
            result = add_measurements({}, {"parts": [part()]}, scale)
        self.assertEqual(result["parts"][0]["measurements"]["Width"], {"length_px": 100.0, "length_mm": 83.333})

    def test_missing_depth_falls_back_to_the_process_scale(self):
        with tempfile.TemporaryDirectory() as temporary:
            folder = bundle(Path(temporary))
            raw = np.zeros((720, 1280), dtype=np.uint16)
            raw[0, 0] = 500
            np.save(folder / "depth_raw.npy", raw)
            scale = DepthScale(folder)
            self.assertIsNone(scale.depth_mm([650, 360]))
            result = add_measurements({"scale_mm_per_px": 0.2}, {"parts": [part()]}, scale)
        self.assertEqual(result["parts"][0]["measurements"]["Width"]["length_mm"], 20.0)
        none = add_measurements({}, {"parts": [part()]}, None)
        self.assertIsNone(none["parts"][0]["measurements"]["Width"]["length_mm"])
        missing = add_measurements({"scale_mm_per_px": 0.2}, {"parts": [part(found=False)]}, None)
        self.assertEqual(missing["parts"][0]["measurements"]["Width"], {"length_px": None, "length_mm": None})

    def test_an_image_without_a_bundle_has_no_depth_scale(self):
        self.assertIsNone(depth_scale(None))
        self.assertIsNone(depth_scale(Path("C:/does-not-exist.rgbd")))
        with tempfile.TemporaryDirectory() as temporary:
            self.assertIsNone(depth_scale(Path(temporary)))


class JudgmentTests(unittest.TestCase):
    def judged(self, parts, rules=None, scale=0.2):
        process = {"child_tools": [EDGE, COLOR], "judgment": rules, "scale_mm_per_px": scale}
        return judge(process, add_measurements(process, {"parts": parts}, None))

    def test_without_rules_every_part_is_ok_and_one_part_is_needed(self):
        result = self.judged([part()])
        self.assertEqual(result["judgment"], {"ok": True, "reasons": [], "count": 1})
        self.assertEqual(self.judged([])["judgment"]["reasons"], ["NO_PART"])

    def test_size_tolerance_and_missing_measurement(self):
        rules = {"count": None, "measurements": [{"tool": "Width", "nominal_mm": 20.0, "minus_mm": 0.5, "plus_mm": 0.5}],
                 "colors": None}
        result = self.judged([part(100.0), part(110.0), part(found=False)], rules)
        self.assertEqual([p["judgment"] for p in result["parts"]], [
            {"ok": True, "reasons": []},
            {"ok": False, "reasons": ["SIZE_OUT_OF_TOLERANCE"]},
            {"ok": False, "reasons": ["MEASUREMENT_NOT_FOUND"]},
        ])
        self.assertEqual(result["judgment"], {"ok": False, "reasons": ["PART_NG"], "count": 3})

    def test_allowed_colors(self):
        rules = {"count": None, "measurements": [], "colors": [2]}
        result = self.judged([part(color_id=2), part(color_id=1), part(color_id=None)], rules)
        self.assertEqual([p["judgment"]["ok"] for p in result["parts"]], [True, False, False])
        self.assertEqual(result["parts"][1]["judgment"]["reasons"], ["WRONG_COLOR"])

    def test_count_and_invalidated_parts(self):
        rules = {"count": [2, 2], "measurements": [], "colors": None}
        result = self.judged([part(), part(invalidated=True)], rules)
        self.assertEqual(result["parts"][1]["judgment"], {"ok": False, "reasons": ["INVALIDATED"]})
        self.assertEqual(result["judgment"], {"ok": False, "reasons": ["COUNT_LOW"], "count": 1})
        result = self.judged([part(), part(), part()], rules)
        self.assertEqual(result["judgment"]["reasons"], ["COUNT_HIGH"])
        self.assertTrue(self.judged([part(), part()], rules)["judgment"]["ok"])


if __name__ == "__main__":
    unittest.main()
