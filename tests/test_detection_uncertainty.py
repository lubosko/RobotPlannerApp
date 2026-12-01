"""Detection uncertainty by blob, and depth from several frames (T-018).

The old rule summed every unassigned foreground pixel over the whole detection
region and refused the scene from 60 px on, so a few stray depth pixels decided
the result.  These tests fix the new rule: one blob has to be big enough to be
an object, or the leftovers together have to cover a cluttered share of the
region.  They run on synthetic scenes and, when the exported captures are
present, on the two captures of the same plate from 2026-10-08.

The synthetic scenes put the plate at 400 mm with the intrinsics of the real
aligned colour stream, so one pixel is about 0.58 mm and the pixel limits are
the same kind of number as on the cell.
"""

from __future__ import annotations

import json
import shutil
import unittest
from pathlib import Path

import numpy as np

from robot_planner.rgbd import (
    UNCERTAIN_BLOB_DIAMETER_MM,
    UNCERTAIN_UNASSIGNED_AREA_FRACTION,
    _blob_limit_pixels,
    _dilated,
    detect_parts,
)

ROOT = Path(__file__).resolve().parents[1]
RECORDINGS = ROOT / "recordings" / "preview_debug"
SCRATCH = ROOT / "tmp" / "test_detection_uncertainty"

WIDTH, HEIGHT = 640, 360
FX = FY = 690.0
CX, CY = WIDTH / 2.0, HEIGHT / 2.0
PLANE_MM = 400
OBJECT_MM = PLANE_MM - 20
PIXEL_MM = PLANE_MM / FX
BLOB_LIMIT = _blob_limit_pixels(PLANE_MM / 1000.0, FX, FY)
AREA_LIMIT = max(1, int(round(UNCERTAIN_UNASSIGNED_AREA_FRACTION * WIDTH * HEIGHT)))


def disc(depth, centre, diameter_mm, value=OBJECT_MM):
    """A round object on the plate; returns the pixels it covers."""

    radius = diameter_mm / 2.0 / PIXEL_MM
    y, x = np.indices(depth.shape)
    mask = (x - centre[0]) ** 2 + (y - centre[1]) ** 2 <= radius * radius
    depth[mask] = value
    return int(mask.sum())


def block(depth, top, left, height, width, value=OBJECT_MM):
    depth[top : top + height, left : left + width] = value
    return height * width


class SyntheticSceneTests(unittest.TestCase):
    """The rule over scenes drawn into a depth frame."""

    def setUp(self):
        SCRATCH.mkdir(parents=True, exist_ok=True)
        self.addCleanup(shutil.rmtree, SCRATCH, ignore_errors=True)

    def detect(self, name, draw):
        folder = SCRATCH / name
        folder.mkdir(parents=True, exist_ok=True)
        depth = np.full((HEIGHT, WIDTH), PLANE_MM, dtype=np.uint16)
        drawn = draw(depth)
        np.save(folder / "depth_raw.npy", depth)
        (folder / "report.json").write_text(
            json.dumps(
                {
                    "depth": {"scale_mm": 1.0},
                    "projection_intrinsic": {"fx": FX, "fy": FY, "cx": CX, "cy": CY},
                }
            ),
            encoding="utf-8",
        )
        detection = detect_parts(
            folder, {"camera_to_base": np.eye(4).tolist()}, [0.0, 0.0, 1.0, 1.0]
        )
        return detection, drawn

    def test_a_single_thing_makes_the_scene_uncertain(self):
        def draw(depth):
            # Clearly above the 6 mm the rule chose: a fragment this size could
            # not be picked by the 30 mm cup and is not depth noise either.
            return disc(depth, (120, 120), 8.0)

        detection, pixels = self.detect("thing", draw)
        self.assertEqual(detection["candidates"], [])
        self.assertEqual(detection["largest_unassigned_blob_pixels"], pixels)
        self.assertGreaterEqual(detection["largest_unassigned_blob_pixels"], BLOB_LIMIT)
        self.assertTrue(detection["uncertain"])
        self.assertFalse(detection["empty_confirmed"])

    def test_a_thing_beside_a_part_makes_the_scene_uncertain(self):
        def draw(depth):
            part = disc(depth, (200, 180), 40.0)
            return part + disc(depth, (400, 180), 8.0)

        detection, _ = self.detect("part_and_thing", draw)
        self.assertEqual(len(detection["candidates"]), 1)
        self.assertGreaterEqual(detection["largest_unassigned_blob_pixels"], BLOB_LIMIT)
        self.assertTrue(detection["uncertain"])

    def test_scattered_specks_of_the_same_total_area_do_not(self):
        def thing(depth):
            return disc(depth, (120, 80), 8.0)

        alone, thing_pixels = self.detect("speck_thing", thing)

        def specks(depth):
            total = 0
            index = 0
            # Blocks of 5 x 6 px, far apart, until they cover the area of the
            # single thing above.  No block is near the blob limit.
            while total < thing_pixels:
                total += block(depth, 30 + 70 * (index // 8), 20 + 70 * (index % 8), 6, 5)
                index += 1
            return total

        scattered, speck_pixels = self.detect("specks", specks)
        self.assertTrue(alone["uncertain"])
        self.assertGreaterEqual(speck_pixels, thing_pixels)
        self.assertGreaterEqual(
            scattered["unassigned_scene_pixels"], alone["largest_unassigned_blob_pixels"]
        )
        self.assertLess(
            scattered["largest_unassigned_blob_pixels"],
            scattered["unassigned_blob_limit_pixels"],
        )
        self.assertLess(
            scattered["unassigned_scene_pixels"], scattered["unassigned_area_limit_pixels"]
        )
        self.assertFalse(scattered["uncertain"])
        self.assertTrue(scattered["empty_confirmed"])

    def test_an_empty_plate_with_specks_is_confirmed_empty(self):
        def draw(depth):
            block(depth, 100, 100, 6, 6)
            block(depth, 200, 300, 5, 5)

        detection, _ = self.detect("empty_with_specks", draw)
        self.assertEqual(detection["candidates"], [])
        self.assertLess(
            detection["largest_unassigned_blob_pixels"], detection["unassigned_blob_limit_pixels"]
        )
        self.assertFalse(detection["uncertain"])
        self.assertTrue(detection["empty_confirmed"])

    def test_a_cluttered_region_is_uncertain_even_without_a_big_blob(self):
        def draw(depth):
            total = 0
            for index in range(32):
                total += block(depth, 20 + 80 * (index // 8), 20 + 70 * (index % 8), 25, 3)
            return total

        detection, pixels = self.detect("clutter", draw)
        self.assertEqual(AREA_LIMIT, detection["unassigned_area_limit_pixels"])
        self.assertGreaterEqual(pixels, AREA_LIMIT)
        self.assertLess(
            detection["largest_unassigned_blob_pixels"], detection["unassigned_blob_limit_pixels"]
        )
        self.assertGreaterEqual(
            detection["unassigned_scene_pixels"], detection["unassigned_area_limit_pixels"]
        )
        self.assertTrue(detection["uncertain"])
        self.assertFalse(detection["empty_confirmed"])

    def test_a_fragment_touching_a_part_does_not_count_against_the_scene(self):
        # A 10 x 10 fragment whose corner just touches the part: it is the
        # ragged edge of that part, not an object on the plate.
        def draw(depth):
            block(depth, 50, 50, 20, 20)
            block(depth, 70, 70, 10, 10)

        detection, _ = self.detect("fragment_touching", draw)
        self.assertEqual(len(detection["candidates"]), 1)
        self.assertEqual(detection["unassigned_scene_pixels"], 0)
        self.assertEqual(detection["largest_unassigned_blob_pixels"], 0)
        self.assertFalse(detection["uncertain"])

    def test_the_same_fragment_away_from_the_part_is_uncertain(self):
        def draw(depth):
            block(depth, 50, 50, 20, 20)
            # About 13 mm from the part: farther than the 5 mm within which a
            # blob is a piece of the part (T-048).
            block(depth, 85, 85, 10, 10)

        detection, _ = self.detect("fragment_away", draw)
        self.assertEqual(len(detection["candidates"]), 1)
        self.assertEqual(detection["largest_unassigned_blob_pixels"], 100)
        self.assertGreaterEqual(detection["largest_unassigned_blob_pixels"], BLOB_LIMIT)
        self.assertTrue(detection["uncertain"])

    def test_the_ragged_edge_rule_grows_the_candidate_by_one_pixel(self):
        mask = np.zeros((5, 5), dtype=bool)
        mask[1, 1] = True
        grown = _dilated(mask)
        self.assertEqual(int(grown.sum()), 9)
        self.assertTrue(grown[0, 0])
        self.assertTrue(grown[2, 2])
        self.assertFalse(grown[3, 3])

    def test_the_blob_limit_follows_depth_and_intrinsics(self):
        near = _blob_limit_pixels(PLANE_MM / 1000.0, FX, FY)
        self.assertEqual(near, BLOB_LIMIT)
        self.assertEqual(near, 84)
        # Twice the distance, a quarter of the pixels; the number is derived,
        # not the fixed 60 px of the old rule.
        self.assertEqual(_blob_limit_pixels(2.0 * PLANE_MM / 1000.0, FX, FY), 21)
        self.assertEqual(_blob_limit_pixels(0.0, FX, FY), 1)
        self.assertGreaterEqual(BLOB_LIMIT, 1)
        self.assertLess(BLOB_LIMIT, 180)
        self.assertEqual(UNCERTAIN_BLOB_DIAMETER_MM, 6.0)


class ExportedCaptureTests(unittest.TestCase):
    """The two captures of the same scene, skipped when they are absent."""

    NAMES = ("be897deac0d94ffe9c451af989d08deb", "15280a9d5f464174a84f8a518ee6f66b")

    def detection(self, name):
        folder = RECORDINGS / name
        bundle = folder / f"{name}.rgbd"
        if not bundle.is_dir():
            self.skipTest(f"recorded capture {name} is absent")
        cell = json.loads((folder / "cell_inspect_a.json").read_text(encoding="utf-8"))
        return detect_parts(
            bundle, {"camera_to_base": cell["camera_to_base"]}, cell["detection_region"]
        )

    def test_both_captures_are_certain_with_the_same_candidates(self):
        first = self.detection(self.NAMES[0])
        second = self.detection(self.NAMES[1])
        for detection in (first, second):
            self.assertFalse(detection["uncertain"])
            self.assertEqual(len(detection["candidates"]), 5)
            self.assertLess(
                detection["largest_unassigned_blob_pixels"],
                detection["unassigned_blob_limit_pixels"],
            )
            self.assertLess(
                detection["unassigned_scene_pixels"], detection["unassigned_area_limit_pixels"]
            )
        # The evidence of T-018: 40 px and 23 px were the largest leftovers,
        # against the old summed limit of 60 px that refused the first scene.
        # Since T-048 the 23 px blob lies within 5 mm of a part and is a piece
        # of it, so the second scene's largest leftover is 13 px.
        self.assertEqual(first["largest_unassigned_blob_pixels"], 40)
        self.assertEqual(second["largest_unassigned_blob_pixels"], 13)
        left = sorted(tuple(candidate["bbox_px"]) for candidate in first["candidates"])
        right = sorted(tuple(candidate["bbox_px"]) for candidate in second["candidates"])
        self.assertEqual(len(left), len(right))
        for box_left, box_right in zip(left, right):
            for value_left, value_right in zip(box_left, box_right):
                self.assertLessEqual(abs(value_left - value_right), 2)


if __name__ == "__main__":
    unittest.main()
