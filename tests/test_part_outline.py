"""The part's fitted outline, drawn and used as a fragment rule (T-049).

The user made two decisions on 2026-10-20, both about the outline of a detected
part:

1. The region picker drew every part as an axis-aligned box, which is much
   larger than a part lying at an angle.  The picker now draws the rotated
   minimum-area rectangle the detector already fits, so ``detect_parts``
   returns its four pixel corners as ``outline_px`` for candidates and for
   objects centred outside the region.
2. After T-048 one trial was still uncertain: the remaining red blobs lay on
   top of the boxes, e.g. 59 mm2 in the middle of a crumpled box with a dent,
   farther than 5 mm from the box's measured pixels because the dent leaves a
   wide ring without usable depth.  A leftover blob with at least half of its
   pixels inside an object's outline is now a piece of that object, whatever
   its distance; next to the object the 5 mm rule stays.

The scenes reuse the helpers of ``tests/test_region_by_centre``: the plate at
400 mm, the intrinsics of the real aligned colour stream and a 15 mm tall part
on it.
"""

from __future__ import annotations

import json
import math
import shutil
import unittest

import numpy as np

from robot_planner.rgbd import detect_parts
from tests.test_region_by_centre import (
    CALIBRATION,
    HEIGHT,
    OBJECT_MM,
    PIXEL_MM,
    PLANE_MM,
    REGION,
    ROOT,
    WIDTH,
    rectangle,
    write_bundle,
)

SCRATCH = ROOT / "tmp" / "test_part_outline"

# A part lying at an angle: its axis-aligned box is 160 x 134 px while the part
# itself is 143 x 72 px, so the difference the user saw is clear.
ROTATED_CENTRE = (320.0, 180.0)
ROTATED_LONG_MM = 80.0
ROTATED_SHORT_MM = 40.0
ROTATED_DEGREES = 30.0

# The dent scene: a 60 x 60 mm part with a 24 mm square hole without usable
# depth in its middle and a 6.5 mm raised island inside the hole.  The ring
# between the island and the part is (24 - 6.5) / 2 = 8.75 mm wide, wider than
# the 5 mm growth, so only the outline rule can excuse the island.  The island
# covers about 121 px: over the 84 px 6 mm blob limit and below the 180 px part
# floor, so it stays a leftover blob.
DENT_PART_MM = 60.0
DENT_MM = 24.0
ISLAND_MM = 6.5
ISLAND_DEPTH_MM = OBJECT_MM - 5
DENT_CENTRE = (320.0, 180.0)

# A 10 x 10 px blob about 10 mm left of a 40 x 40 mm part: over the 6 mm blob
# limit, outside the part's outline and farther than the 5 mm growth.
SMALL_PART_MM = 40.0
SMALL_PART_CENTRE = (320.0, 180.0)
FAR_BLOB_TOP = 175
FAR_BLOB_LEFT = 256
BLOB_HEIGHT_PX = 10
BLOB_WIDTH_PX = 10
BLOB_DEPTH_MM = PLANE_MM - 10


def drawn_corners(centre, long_mm, short_mm, degrees=0.0):
    """The four corners of a rectangle as ``rectangle`` paints it, in pixels."""

    angle = math.radians(degrees)
    half_long = long_mm / 2.0 / PIXEL_MM
    half_short = short_mm / 2.0 / PIXEL_MM
    along = np.array([math.cos(angle), math.sin(angle)])
    across = np.array([-math.sin(angle), math.cos(angle)])
    middle = np.array(centre, dtype=float)
    return [
        middle + along * half_long + across * half_short,
        middle + along * half_long - across * half_short,
        middle - along * half_long - across * half_short,
        middle - along * half_long + across * half_short,
    ]


def polygon_area(corners):
    """Shoelace area of a polygon given in order around it, in px2."""

    total = 0.0
    for index, (x, y) in enumerate(corners):
        next_x, next_y = corners[(index + 1) % len(corners)]
        total += x * next_y - next_x * y
    return abs(total) / 2.0


class PartOutlineTests(unittest.TestCase):
    """The drawn outline and the blob rule that reads it."""

    def setUp(self):
        SCRATCH.mkdir(parents=True, exist_ok=True)
        self.addCleanup(shutil.rmtree, SCRATCH, ignore_errors=True)

    def detect(self, name, draw, region=REGION):
        folder = SCRATCH / name
        depth = np.full((HEIGHT, WIDTH), PLANE_MM, dtype=np.uint16)
        draw(depth)
        write_bundle(folder, depth)
        return detect_parts(folder, CALIBRATION, region)

    def assert_corners_match(self, outline, expected, delta=1.5):
        self.assertEqual(len(outline), 4)
        for corner in expected:
            nearest = min(
                math.hypot(corner[0] - u, corner[1] - v) for u, v in outline
            )
            self.assertLess(
                nearest,
                delta,
                f"expected corner {corner} is {nearest:.2f} px from the outline",
            )

    def test_the_outline_follows_a_rotated_part_and_keeps_bbox_px(self):
        detection = self.detect(
            "rotated",
            lambda depth: rectangle(
                depth,
                ROTATED_CENTRE,
                ROTATED_LONG_MM,
                ROTATED_SHORT_MM,
                ROTATED_DEGREES,
            ),
        )
        self.assertEqual(len(detection["candidates"]), 1)
        candidate = detection["candidates"][0]
        outline = candidate["outline_px"]
        self.assertEqual(len(outline), 4)
        for corner in outline:
            self.assertEqual(len(corner), 2)
            for value in corner:
                self.assertIs(type(value), float)
        self.assert_corners_match(
            outline,
            drawn_corners(
                ROTATED_CENTRE,
                ROTATED_LONG_MM,
                ROTATED_SHORT_MM,
                ROTATED_DEGREES,
            ),
        )
        # The drawn rectangle follows the part, so it is much smaller than the
        # axis-aligned box it replaces, which stays unchanged in the result.
        _, _, box_width, box_height = candidate["bbox_px"]
        box_area = box_width * box_height
        self.assertLess(polygon_area(outline), 0.75 * box_area)
        self.assertGreater(polygon_area(outline), 0.4 * box_area)

    def draw_dent_scene(self, with_island):
        def draw(depth):
            rectangle(depth, DENT_CENTRE, DENT_PART_MM, DENT_PART_MM, 0.0)
            # The dent: the middle of the part returns no depth at all, so the
            # surface below the hole is the plate and the hole is a wide ring
            # the 5 mm growth cannot cross.
            rectangle(depth, DENT_CENTRE, DENT_MM, DENT_MM, 0.0, value=0)
            if with_island:
                rectangle(
                    depth,
                    DENT_CENTRE,
                    ISLAND_MM,
                    ISLAND_MM,
                    0.0,
                    value=ISLAND_DEPTH_MM,
                )

        return draw

    def test_a_blob_inside_the_outline_is_a_piece_of_the_part(self):
        plain = self.detect("dent-plain", self.draw_dent_scene(False))
        islanded = self.detect("dent-island", self.draw_dent_scene(True))
        self.assertEqual(len(plain["candidates"]), 1)
        self.assertEqual(len(islanded["candidates"]), 1)
        candidate = plain["candidates"][0]
        same = islanded["candidates"][0]
        # The island is over the blob limit, so only the outline rule keeps the
        # scene certain; the trial also says which rule excused it.
        self.assertGreaterEqual(
            islanded["fragment_pixels"], islanded["unassigned_blob_limit_pixels"]
        )
        self.assertEqual(islanded["fragment_inside_outline_count"], 1)
        self.assertEqual(islanded["fragment_count"], 1)
        self.assertEqual(islanded["largest_unassigned_blob_pixels"], 0)
        self.assertEqual(islanded["unassigned_blobs"], [])
        self.assertFalse(islanded["uncertain"])
        self.assertIs(type(islanded["fragment_inside_outline_count"]), int)
        # The island is a piece of the part, not part of its measured pixels:
        # nothing about the candidate changes.
        for key in ("bbox_px", "centroid_px", "footprint_m", "filled_area_px"):
            self.assertEqual(islanded["candidates"][0][key], candidate[key], key)
        self.assertEqual(same["point_count"], candidate["point_count"])
        self.assertEqual(same["depth_ratio"], candidate["depth_ratio"])

    def test_a_blob_over_the_limit_ten_millimetres_outside_is_still_uncertain(self):
        def draw(depth):
            rectangle(depth, SMALL_PART_CENTRE, SMALL_PART_MM, SMALL_PART_MM, 0.0)
            depth[
                FAR_BLOB_TOP : FAR_BLOB_TOP + BLOB_HEIGHT_PX,
                FAR_BLOB_LEFT : FAR_BLOB_LEFT + BLOB_WIDTH_PX,
            ] = BLOB_DEPTH_MM

        detection = self.detect("far-blob", draw)
        self.assertEqual(len(detection["candidates"]), 1)
        self.assertEqual(detection["fragment_inside_outline_count"], 0)
        self.assertEqual(detection["fragment_count"], 0)
        self.assertEqual(
            detection["largest_unassigned_blob_pixels"], BLOB_HEIGHT_PX * BLOB_WIDTH_PX
        )
        self.assertTrue(detection["uncertain"])

    def test_an_object_outside_the_region_gets_its_outline_too(self):
        detection = self.detect(
            "outside-outline",
            lambda depth: rectangle(depth, (180.0, 180.0), 60.0, 40.0, 0.0),
        )
        self.assertEqual(detection["candidates"], [])
        self.assertEqual(detection["outside_region_count"], 1)
        self.assertEqual(len(detection["outside_objects"]), 1)
        entry = detection["outside_objects"][0]
        self.assert_corners_match(
            entry["outline_px"], drawn_corners((180.0, 180.0), 60.0, 40.0, 0.0)
        )
        # The box this outline replaces is still there for older consumers.
        left, top, width, height = entry["bbox_px"]
        self.assertAlmostEqual(left, 127.0, delta=3.0)
        self.assertAlmostEqual(top, 145.0, delta=3.0)
        self.assertAlmostEqual(width, 60.0 / PIXEL_MM, delta=3.0)
        self.assertAlmostEqual(height, 40.0 / PIXEL_MM, delta=3.0)

    def test_the_result_with_outlines_is_plain_json(self):
        def draw(depth):
            rectangle(depth, (320.0, 180.0), 40.0, 40.0, 30.0)
            rectangle(depth, (180.0, 180.0), 60.0, 40.0, 0.0)
            depth[
                FAR_BLOB_TOP : FAR_BLOB_TOP + BLOB_HEIGHT_PX,
                FAR_BLOB_LEFT : FAR_BLOB_LEFT + BLOB_WIDTH_PX,
            ] = BLOB_DEPTH_MM

        detection = self.detect("json", draw)
        self.assertEqual(len(detection["candidates"]), 1)
        self.assertEqual(len(detection["outside_objects"]), 1)
        json.dumps(detection, allow_nan=False)
        for corner in detection["candidates"][0]["outline_px"]:
            for value in corner:
                self.assertIs(type(value), float)
        for corner in detection["outside_objects"][0]["outline_px"]:
            for value in corner:
                self.assertIs(type(value), float)
        self.assertIs(type(detection["fragment_inside_outline_count"]), int)


if __name__ == "__main__":
    unittest.main()
