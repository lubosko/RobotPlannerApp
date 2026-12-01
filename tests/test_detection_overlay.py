"""The detection result says where the outside objects and leftovers are (T-047).

The trial detection of the region picker said "Parts outside the region: 1" and
"Scene uncertain: ... largest blob ... px" without saying which object was
outside or where the blob was, so the operator could not remove the cause or
shrink the region around it.  ``detect_parts`` now also returns
``outside_objects`` and ``unassigned_blobs``, in image pixels, and the test
pins those entries on synthetic scenes built with the helpers of
``tests/test_region_by_centre.py``: the plate at 400 mm, the intrinsics of the
real aligned colour stream and a 15 mm tall part on it.
"""

from __future__ import annotations

import json
import shutil
import unittest

import numpy as np

from robot_planner.rgbd import detect_parts
from tests.test_region_by_centre import (
    CALIBRATION,
    FX,
    FY,
    HEIGHT,
    PIXEL_MM,
    PLANE_MM,
    REGION,
    ROOT,
    WIDTH,
    block,
    rectangle,
    write_bundle,
)

SCRATCH = ROOT / "tmp" / "test_detection_overlay"
# A pixel spans this much at the 400 mm plate, exactly as
# ``_blob_limit_pixels`` converts a pixel count to square millimetres.
PIXEL_AREA_MM2 = (PLANE_MM / FX) * (PLANE_MM / FY)


class DetectionOverlayTests(unittest.TestCase):
    """The two overlay lists on scenes drawn into a depth frame."""

    def setUp(self):
        SCRATCH.mkdir(parents=True, exist_ok=True)
        self.addCleanup(shutil.rmtree, SCRATCH, ignore_errors=True)

    def detect(self, name, draw, region=REGION):
        folder = SCRATCH / name
        depth = np.full((HEIGHT, WIDTH), PLANE_MM, dtype=np.uint16)
        draw(depth)
        write_bundle(folder, depth)
        return detect_parts(folder, CALIBRATION, region)

    def test_an_object_outside_the_region_is_reported_with_its_box(self):
        # An object centred at x = 180 lies left of the region's x = 224, so it
        # is skipped; the count alone does not say which object it is, the entry
        # does.  The rectangle is 60 x 40 mm at 15 mm above the plate.
        detection = self.detect(
            "outside",
            lambda depth: rectangle(depth, (180.0, 180.0), 60.0, 40.0, 0.0),
        )
        self.assertEqual(detection["candidates"], [])
        self.assertEqual(detection["outside_region_count"], 1)
        self.assertEqual(len(detection["outside_objects"]), 1)
        entry = detection["outside_objects"][0]
        self.assertAlmostEqual(entry["centroid_px"][0], 180.0, delta=1.5)
        self.assertAlmostEqual(entry["centroid_px"][1], 180.0, delta=1.5)
        self.assertAlmostEqual(
            entry["footprint_m"][0] * 1000.0, 60.0, delta=2 * PIXEL_MM * 1000.0
        )
        self.assertAlmostEqual(
            entry["footprint_m"][1] * 1000.0, 40.0, delta=2 * PIXEL_MM * 1000.0
        )
        # The box is in image pixels and encloses the pick point; its size is
        # the visible extent of the part.
        left, top, width, height = entry["bbox_px"]
        self.assertAlmostEqual(left, 127.0, delta=3.0)
        self.assertAlmostEqual(top, 145.0, delta=3.0)
        self.assertAlmostEqual(width, 60.0 / PIXEL_MM, delta=3.0)
        self.assertAlmostEqual(height, 40.0 / PIXEL_MM, delta=3.0)
        self.assertLessEqual(left, entry["centroid_px"][0])
        self.assertGreaterEqual(left + width, entry["centroid_px"][0])
        self.assertLessEqual(top, entry["centroid_px"][1])
        self.assertGreaterEqual(top + height, entry["centroid_px"][1])
        # It is still a skipped object, not a leftover: nothing is uncertain.
        self.assertEqual(detection["unassigned_blobs"], [])
        self.assertFalse(detection["uncertain"])
        self.assertTrue(detection["empty_confirmed"])

    def test_a_leftover_blob_inside_the_region_is_reported_with_area_and_height(self):
        # A 12 x 12 px raised block is below the 180 px part floor, so it is
        # residue; it is inside the region and above the 6 mm blob limit, so the
        # scene is uncertain.  The entry says where it is, how many pixels and
        # square millimetres it covers and how tall it stands.
        detection = self.detect(
            "blob-over-limit", lambda depth: block(depth, 150, 300, 12, 12)
        )
        self.assertEqual(detection["candidates"], [])
        self.assertEqual(detection["outside_objects"], [])
        self.assertEqual(len(detection["unassigned_blobs"]), 1)
        blob = detection["unassigned_blobs"][0]
        self.assertEqual(blob["bbox_px"], [300, 150, 12, 12])
        self.assertGreater(blob["pixels"], 0)
        self.assertLessEqual(blob["pixels"], 144)
        self.assertAlmostEqual(
            blob["area_mm2"], blob["pixels"] * PIXEL_AREA_MM2, delta=0.01
        )
        self.assertAlmostEqual(blob["max_height_mm"], 15.0, delta=1.0)
        # The uncertain decision and ``over_limit`` are the same comparison.
        self.assertGreaterEqual(
            blob["pixels"], detection["unassigned_blob_limit_pixels"]
        )
        self.assertTrue(blob["over_limit"])
        self.assertTrue(detection["uncertain"])
        self.assertEqual(blob["over_limit"], detection["uncertain"])

    def test_a_blob_below_the_limit_is_not_over_limit(self):
        # The same block at 6 x 6 px is below the 6 mm blob limit and the whole
        # region's area limit, so it is drawn but neither over the limit nor
        # uncertain.
        detection = self.detect(
            "blob-under-limit", lambda depth: block(depth, 150, 300, 6, 6)
        )
        self.assertEqual(len(detection["unassigned_blobs"]), 1)
        blob = detection["unassigned_blobs"][0]
        self.assertEqual(blob["pixels"], 36)
        self.assertLess(blob["pixels"], detection["unassigned_blob_limit_pixels"])
        self.assertFalse(blob["over_limit"])
        self.assertFalse(detection["uncertain"])
        self.assertEqual(blob["over_limit"], detection["uncertain"])

    def test_the_result_with_overlays_is_plain_json(self):
        # One candidate, one skipped object and one leftover blob in the same
        # frame: every value of the new lists has to be a plain Python type,
        # because the endpoint returns the result unchanged (T-046 regression).
        def draw(depth):
            rectangle(depth, (320.0, 180.0), 40.0, 40.0, 0.0)
            rectangle(depth, (180.0, 180.0), 60.0, 40.0, 0.0)
            block(depth, 90, 240, 12, 12)

        detection = self.detect("json", draw)
        self.assertEqual(len(detection["candidates"]), 1)
        self.assertEqual(len(detection["outside_objects"]), 1)
        self.assertEqual(len(detection["unassigned_blobs"]), 1)
        json.dumps(detection, allow_nan=False)
        outside = detection["outside_objects"][0]
        blob = detection["unassigned_blobs"][0]
        for value in outside["bbox_px"]:
            self.assertIs(type(value), int)
        for value in outside["centroid_px"]:
            self.assertIs(type(value), float)
        for value in outside["footprint_m"]:
            self.assertIs(type(value), float)
        for value in blob["bbox_px"]:
            self.assertIs(type(value), int)
        self.assertIs(type(blob["pixels"]), int)
        self.assertIs(type(blob["area_mm2"]), float)
        self.assertIs(type(blob["max_height_mm"]), float)
        self.assertIs(type(blob["over_limit"]), bool)


if __name__ == "__main__":
    unittest.main()
