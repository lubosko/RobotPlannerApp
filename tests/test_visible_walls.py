"""A tall part's visible side walls belong to the part (T-050).

On 2026-10-20 a MoveAll on the cell moved one of three cardboard boxes and then
stopped with ``PHYSICAL_DETECTION_UNCERTAIN`` on two captures in a row.  The
export ``recordings/preview_debug/577062ff27294535ba6594cf36fff71f`` stayed
uncertain with the T-048 and T-049 rules: the largest leftover was 85 px against
the 67 px limit, and every leftover over the limit lay in the strip where the
camera sees the side wall of a box.  The box's top is 60 mm above the plate and
off the image centre, so its base projects toward the principal point and the
camera looks at the wall between top and base.  The user's rule is that a
leftover inside the outline of a part belongs to the part, and the outline of a
box as the camera sees it includes its visible walls.

The detector now reports ``silhouette_px``: the convex hull of the top outline
and that outline projected to the plate.  The outline rule of T-049 reads that
larger polygon; everything else is unchanged.  The synthetic scenes reuse the
helpers of ``tests/test_region_by_centre``: the plate at 400 mm, the intrinsics
of the real aligned colour stream and parts above the plate.
"""

from __future__ import annotations

import json
import shutil
import unittest

import numpy as np

from robot_planner.rgbd import detect_parts
from tests.test_region_by_centre import (
    CALIBRATION,
    HEIGHT,
    PLANE_MM,
    ROOT,
    WIDTH,
    block,
    rectangle,
    write_bundle,
)

SCRATCH = ROOT / "tmp" / "test_visible_walls"
RECORDINGS = ROOT / "recordings" / "preview_debug"

# The part is 60 mm tall and 200 px right of the principal point, so its base
# shifts by about 30 px toward the centre and the camera sees a wide left wall.
# The region reaches the image border so the part's centre is inside it.
TALL_TOP_MM = PLANE_MM - 60
FLAT_TOP_MM = PLANE_MM - 15
REGION = [0.4, 0.2, 0.6, 0.6]
PART_CENTRE = (520.0, 180.0)
PART_LONG_MM = 60.0
PART_SHORT_MM = 50.0

# A raised strip 15 mm above the plate, 7 x 23 px = 161 px: over the 84 px 6 mm
# blob limit and below the 180 px floor for a part, so it stays residue and
# would make the scene uncertain on its own.  The top face starts at column
# 467, so the strip's right edge at column 451 leaves 15 px = 8.7 mm, a gap
# wider than the 5 mm growth.
STRIP_TOP = 150
STRIP_HEIGHT = 23
STRIP_WIDTH = 7
STRIP_DEPTH_MM = PLANE_MM - 15
# Between the top outline and the base projected to the plate: the silhouette
# spans columns 445 to 573 and the visible wall is the left side of it.
VISIBLE_WALL_LEFT = 445
# Beyond the top outline on the far side, away from the principal point, where
# no wall can be seen.  A 11 px = 6.4 mm gap keeps the 5 mm rule out of it.
FAR_SIDE_LEFT = 585


def polygon_area(polygon):
    """Shoelace area of a polygon given in order around it, in px2."""

    total = 0.0
    for index, (x, y) in enumerate(polygon):
        next_x, next_y = polygon[(index + 1) % len(polygon)]
        total += x * next_y - next_x * y
    return abs(total) / 2.0


def inside_convex(polygon, point):
    """True when ``point`` lies inside or on the convex ``polygon``."""

    sides = []
    for index, (ax, ay) in enumerate(polygon):
        bx, by = polygon[(index + 1) % len(polygon)]
        sides.append((bx - ax) * (point[1] - ay) - (by - ay) * (point[0] - ax))
    return all(side >= -1e-6 for side in sides) or all(
        side <= 1e-6 for side in sides
    )


class VisibleWallTests(unittest.TestCase):
    """The silhouette rule on scenes drawn into a depth frame."""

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
    def part(depth, value=TALL_TOP_MM):
        rectangle(
            depth, PART_CENTRE, PART_LONG_MM, PART_SHORT_MM, 0.0, value=value
        )

    def draw_part(self, depth):
        self.part(depth)

    def draw_strip(self, left):
        def draw(depth):
            self.part(depth)
            block(depth, STRIP_TOP, left, STRIP_HEIGHT, STRIP_WIDTH, STRIP_DEPTH_MM)

        return draw

    def test_a_wall_strip_between_the_top_and_the_plate_is_a_fragment(self):
        plain = self.detect("plain", self.draw_part)
        walled = self.detect("wall", self.draw_strip(VISIBLE_WALL_LEFT))
        self.assertEqual(len(walled["candidates"]), 1)
        # The strip alone is over the blob limit, so only the silhouette rule
        # can keep the scene certain.
        self.assertGreaterEqual(
            walled["fragment_pixels"], walled["unassigned_blob_limit_pixels"]
        )
        self.assertEqual(walled["fragment_inside_outline_count"], 1)
        self.assertEqual(walled["fragment_count"], 1)
        self.assertEqual(walled["largest_unassigned_blob_pixels"], 0)
        self.assertEqual(walled["unassigned_blobs"], [])
        self.assertFalse(walled["uncertain"])
        # The strip is a piece of the part, not measured pixels of it.
        for key in ("bbox_px", "centroid_px", "footprint_m", "filled_area_px"):
            self.assertEqual(
                walled["candidates"][0][key], plain["candidates"][0][key], key
            )

    def test_the_same_strip_on_the_far_side_stays_uncertain(self):
        far = self.detect("far-wall", self.draw_strip(FAR_SIDE_LEFT))
        self.assertEqual(len(far["candidates"]), 1)
        self.assertEqual(far["fragment_inside_outline_count"], 0)
        self.assertEqual(far["fragment_count"], 0)
        self.assertEqual(
            far["largest_unassigned_blob_pixels"], STRIP_HEIGHT * STRIP_WIDTH
        )
        self.assertGreaterEqual(
            far["largest_unassigned_blob_pixels"],
            far["unassigned_blob_limit_pixels"],
        )
        self.assertTrue(far["uncertain"])

    def test_the_silhouette_contains_the_outline_and_grows_with_height(self):
        tall = self.detect("tall", self.draw_part)["candidates"][0]
        flat = self.detect(
            "flat", lambda depth: self.part(depth, value=FLAT_TOP_MM)
        )["candidates"][0]
        for candidate in (tall, flat):
            silhouette = candidate["silhouette_px"]
            outline = candidate["outline_px"]
            self.assertEqual(len(outline), 4)
            self.assertGreaterEqual(len(silhouette), 4)
            for corner in outline:
                self.assertTrue(
                    inside_convex(silhouette, corner),
                    f"outline corner {corner} is outside {silhouette}",
                )
            for corner in silhouette:
                self.assertEqual(len(corner), 2)
                for value in corner:
                    self.assertIs(type(value), float)
        # The taller part shows a wider wall, so the same top outline gives a
        # larger silhouette.
        self.assertGreater(
            polygon_area(tall["silhouette_px"]),
            polygon_area(flat["silhouette_px"]),
        )

    def test_the_result_with_silhouettes_is_plain_json(self):
        def draw(depth):
            self.part(depth)
            block(
                depth, STRIP_TOP, VISIBLE_WALL_LEFT, STRIP_HEIGHT, STRIP_WIDTH,
                STRIP_DEPTH_MM,
            )
            # An object left of the region: it is not a candidate, but its entry
            # carries a silhouette too.
            rectangle(depth, (220.0, 180.0), 60.0, 40.0, 0.0, value=FLAT_TOP_MM)

        detection = self.detect("json", draw)
        self.assertEqual(len(detection["candidates"]), 1)
        self.assertEqual(detection["outside_region_count"], 1)
        json.dumps(detection, allow_nan=False)
        for corner in detection["candidates"][0]["silhouette_px"]:
            for value in corner:
                self.assertIs(type(value), float)
        for corner in detection["outside_objects"][0]["silhouette_px"]:
            for value in corner:
                self.assertIs(type(value), float)


class RecordedVisibleWallTests(unittest.TestCase):
    """The export that started T-050, skipped when it is absent."""

    NAME = "577062ff27294535ba6594cf36fff71f"
    REGION = [0.3639, 0.3535, 0.4761, 0.5284]

    def test_the_export_is_certain_with_the_same_two_candidates(self):
        folder = RECORDINGS / self.NAME
        bundle = folder / f"{self.NAME}.rgbd"
        if not bundle.is_dir():
            self.skipTest(f"recorded capture {self.NAME} is absent")
        cell = json.loads((folder / "cell_inspect_a.json").read_text(encoding="utf-8"))
        detection = detect_parts(
            bundle, {"camera_to_base": cell["camera_to_base"]}, self.REGION
        )
        self.assertFalse(detection["uncertain"])
        self.assertEqual(len(detection["candidates"]), 2)
        self.assertLess(
            detection["largest_unassigned_blob_pixels"],
            detection["unassigned_blob_limit_pixels"],
        )
        json.dumps(detection, allow_nan=False)


if __name__ == "__main__":
    unittest.main()
