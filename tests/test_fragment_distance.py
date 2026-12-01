"""A leftover blob within 5 mm of an object is a piece of that object (T-048).

On 2026-10-20 the region picker trial on the cell showed three matte cardboard
boxes on a clean felt plate (confirmed by the user with a phone photo) and many
small depth blobs 7 to 18.5 mm high, almost all on or right next to the boxes:
mixed pixels at a box edge and the crumpled top of one box broke into small
pieces.  The largest was 45 mm2 at 18.5 mm and made the scene uncertain.  Until
T-048 only a blob touching an object was excused; the user decided that a blob
within 5 mm of a detected object belongs to that object.

The scenes are synthetic and use the helpers of ``tests/test_region_by_centre``:
the plate at 400 mm, the intrinsics of the real aligned colour stream and a
15 mm tall part on it.  At that depth one plate pixel is about 0.58 mm, so the
5 mm growth is 9 px.
"""

from __future__ import annotations

import json
import shutil
import unittest

import numpy as np

from robot_planner.rgbd import _fragment_radius_pixels, detect_parts
from tests.test_region_by_centre import (
    CALIBRATION,
    FX,
    HEIGHT,
    PLANE_MM,
    REGION,
    ROOT,
    WIDTH,
    block,
    rectangle,
    write_bundle,
)

SCRATCH = ROOT / "tmp" / "test_fragment_distance"

PART_X, PART_Y = 320.0, 180.0
PART_SIZE_MM = 40.0
# The 40 mm part starts at column 285 in the synthetic frame (its left edge is
# 20 mm from the centre, 20 / 0.558 mm per pixel = 35.8 px).  A blob ending at
# column 279 leaves 5 px = 2.9 mm between the nearest pixels; ending at column
# 267 leaves 18 px = 10.0 mm, outside the 5 mm distance.
BLOB_HEIGHT_PX = 10
BLOB_WIDTH_PX = 10
BLOB_TOP_PX = 175
NEAR_LEFT_PX = 270
FAR_LEFT_PX = 258
# 10 mm above the plate: above the 4 mm detector floor and below the part's top.
BLOB_DEPTH_MM = PLANE_MM - 10
# The blob is drawn at a different depth from the part, so it is a separate
# blob of residue; 10 x 10 px = 100 px is over the 6 mm blob limit (84 px at
# this depth) and below the 180 px part floor.
BLOB_PIXELS = BLOB_HEIGHT_PX * BLOB_WIDTH_PX


class FragmentDistanceTests(unittest.TestCase):
    """The 5 mm growth on scenes drawn into a depth frame."""

    def setUp(self):
        SCRATCH.mkdir(parents=True, exist_ok=True)
        self.addCleanup(shutil.rmtree, SCRATCH, ignore_errors=True)

    def detect(self, name, draw, region=REGION):
        folder = SCRATCH / name
        depth = np.full((HEIGHT, WIDTH), PLANE_MM, dtype=np.uint16)
        draw(depth)
        write_bundle(folder, depth)
        return detect_parts(folder, CALIBRATION, region)

    @staticmethod
    def draw_part():
        return lambda depth: rectangle(
            depth, (PART_X, PART_Y), PART_SIZE_MM, PART_SIZE_MM, 0.0
        )

    @staticmethod
    def draw_part_with_blob(left_px):
        def draw(depth):
            rectangle(depth, (PART_X, PART_Y), PART_SIZE_MM, PART_SIZE_MM, 0.0)
            block(depth, BLOB_TOP_PX, left_px, BLOB_HEIGHT_PX, BLOB_WIDTH_PX, BLOB_DEPTH_MM)

        return draw

    def test_the_growth_rounds_up_to_nine_pixels_at_the_plate(self):
        # 5 mm / 0.5797 mm per pixel = 8.62, so the growth has to be 9 px to
        # cover the whole 5 mm; an unmeasured depth still grows by one pixel so
        # a diagonally touching fragment stays a fragment.
        self.assertEqual(_fragment_radius_pixels(PLANE_MM / 1000.0, FX, FX), 9)
        self.assertEqual(_fragment_radius_pixels(0.0, FX, FX), 1)

    def test_a_blob_three_millimetres_from_a_part_is_a_fragment(self):
        plain = self.detect("plain", self.draw_part())
        near = self.detect("near", self.draw_part_with_blob(NEAR_LEFT_PX))
        self.assertEqual(len(near["candidates"]), 1)
        # The blob alone would have made the scene uncertain: it is over the
        # 6 mm blob limit, and it is excused only by the distance rule.
        self.assertGreaterEqual(
            near["fragment_pixels"], near["unassigned_blob_limit_pixels"]
        )
        self.assertEqual(near["fragment_count"], 1)
        self.assertEqual(near["fragment_pixels"], BLOB_PIXELS)
        self.assertEqual(near["largest_unassigned_blob_pixels"], 0)
        self.assertEqual(near["unassigned_blobs"], [])
        self.assertFalse(near["uncertain"])
        # Measuring the part stays exactly as it was without the blob: the
        # fragment adds neither size nor position.
        self.assertEqual(
            near["candidates"][0]["bbox_px"], plain["candidates"][0]["bbox_px"]
        )
        self.assertEqual(
            near["candidates"][0]["centroid_px"], plain["candidates"][0]["centroid_px"]
        )
        self.assertEqual(
            near["candidates"][0]["footprint_m"], plain["candidates"][0]["footprint_m"]
        )
        self.assertEqual(
            near["candidates"][0]["point_count"],
            plain["candidates"][0]["point_count"],
        )
        self.assertEqual(
            near["candidates"][0]["filled_area_px"],
            plain["candidates"][0]["filled_area_px"],
        )

    def test_a_blob_ten_millimetres_from_a_part_is_still_uncertain(self):
        far = self.detect("far", self.draw_part_with_blob(FAR_LEFT_PX))
        self.assertEqual(len(far["candidates"]), 1)
        self.assertEqual(far["fragment_count"], 0)
        self.assertEqual(far["fragment_pixels"], 0)
        self.assertEqual(far["largest_unassigned_blob_pixels"], BLOB_PIXELS)
        self.assertTrue(far["uncertain"])

    def test_a_blob_next_to_an_object_outside_the_region_is_a_fragment_too(self):
        # The 60 x 40 mm object is centred at x = 180, left of the region's
        # x = 224, so it is not a candidate; its ragged edge is still not a
        # leftover (T-047).  The blob at column 238 lies 5 px = 2.9 mm right of
        # the object's right edge and inside the region, so without the distance
        # rule it would make the scene uncertain.
        def draw(depth):
            rectangle(depth, (180.0, 180.0), 60.0, 40.0, 0.0)
            block(depth, BLOB_TOP_PX, 238, BLOB_HEIGHT_PX, BLOB_WIDTH_PX, BLOB_DEPTH_MM)

        detection = self.detect("outside-object", draw)
        self.assertEqual(detection["candidates"], [])
        self.assertEqual(detection["outside_region_count"], 1)
        self.assertEqual(detection["fragment_count"], 1)
        self.assertEqual(detection["fragment_pixels"], BLOB_PIXELS)
        self.assertEqual(detection["largest_unassigned_blob_pixels"], 0)
        self.assertEqual(detection["unassigned_scene_pixels"], 0)
        self.assertFalse(detection["uncertain"])
        self.assertTrue(detection["empty_confirmed"])

    def test_the_result_with_a_fragment_is_plain_json(self):
        detection = self.detect("json", self.draw_part_with_blob(NEAR_LEFT_PX))
        json.dumps(detection, allow_nan=False)
        self.assertIs(type(detection["fragment_count"]), int)
        self.assertIs(type(detection["fragment_pixels"]), int)


if __name__ == "__main__":
    unittest.main()
