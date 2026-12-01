"""A tall part's footprint is its top face, not its visible side wall (T-052).

On 2026-10-21 the classic measurement of T-051 over six captures of the
cardboard boxes ("Boxy", about 64 mm tall) reported 47.6 to 58.8 mm on the
short side.  One box, ``candidate-4`` of capture
``2f5fb2e3b7da4511b957d1ed086039a3`` (bbox ``[791, 445, 166, 202]``, the box
farthest right of the image centre), measured 65.9 x 107.1 mm.  The detector
fitted its rectangle to every foreground pixel of the object, and a tall part
away from the principal point shows the camera one side wall between its top
and its base.  Those wall pixels widened the rectangle and pulled its centre,
which is the pick point, toward the wall.

``detect_parts`` now measures a tall part on its top face only: the pixels
within a narrow band below the object's 95th height percentile
(``TALL_PART_MIN_MM``, ``TOP_BAND_FLOOR_MM``, ``TOP_BAND_SHARE``).  A part below
25 mm keeps every pixel and reports exactly what it reported before.  The same
helper measures a located sample, so the classic method compares a sample with
a candidate of the same part through one rule.

The synthetic scenes reuse the helpers of ``tests/test_region_by_centre``: the
plate at 400 mm with the intrinsics of the real aligned colour stream.  The
wall is painted as the strip between the top edge's base on the plate and the
top edge itself, with the heights the camera would see there (4 to 55 mm below
a 60 mm top).
"""

from __future__ import annotations

import json
import math
import shutil
import unittest

import numpy as np

from robot_planner.rgbd import (
    TALL_PART_MIN_MM,
    _top_face_pixels,
    detect_parts,
    locate_part,
)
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

SCRATCH = ROOT / "tmp" / "test_top_face_footprint"
RECORDINGS = ROOT / "recordings" / "preview_debug"

FX = 690.0
CX = WIDTH / 2.0
# The region reaches the image border so the part's top-face centre is inside it.
REGION = [0.4, 0.2, 0.6, 0.6]
# 200 px right of the principal point, so the base of the top face projects
# about 20 px toward the centre and the camera sees a wide left wall.
TOWER_CENTRE = (520.0, 180.0)
TOWER_LONG_MM = 60.0
TOWER_SHORT_MM = 50.0
TOWER_HEIGHT_MM = 60.0
WALL_MIN_MM = 4.0
WALL_MAX_MM = 55.0
# One pixel at the depth of a 60 mm tall part's top face, in millimetres.
TOP_PIXEL_MM = (PLANE_MM - TOWER_HEIGHT_MM) / FX


def paint_tall_box(
    depth, centre, long_mm, short_mm, height_mm=TOWER_HEIGHT_MM, wall=True
):
    """Paint a tall box's top face and, when asked, the wall the camera sees.

    The top is painted at ``PLANE_MM - height_mm``, so ``rectangle``'s 15 mm
    scale would measure it wrong and the pixels are laid out at the top's own
    depth.  The visible wall lies on the side toward the principal point: its
    base is the top edge projected to the plate, exactly as
    ``_project_outline_to_plate`` computes it.  Every wall column carries one
    depth whose signed height is between ``WALL_MIN_MM`` and ``WALL_MAX_MM``, so
    the wall runs from near the plate to just below the top and is part of the
    same foreground object.  A box left of the principal point would show its
    right wall; the tests only need the right-hand case, so the helper leaves
    a centred or left box without a wall.

    Returns the inclusive pixel bounds of the painted top face.
    """

    z_top_mm = float(PLANE_MM - height_mm)
    pixel_mm = z_top_mm / FX
    half_long = long_mm / 2.0 / pixel_mm
    half_short = short_mm / 2.0 / pixel_mm
    top = int(round(centre[1] - half_short))
    bottom = int(round(centre[1] + half_short))
    left = int(round(centre[0] - half_long))
    right = int(round(centre[0] + half_long))
    depth[top:bottom, left:right] = int(round(z_top_mm))
    bounds = {"top": top, "bottom": bottom - 1, "left": left, "right": right - 1}
    if not wall or centre[0] <= CX:
        return bounds
    base = CX + (left - CX) * z_top_mm / PLANE_MM
    start = int(math.ceil(base))
    columns = int(left) - start
    for index, column in enumerate(range(start, int(left))):
        share = (index + 1) / columns
        wall_height = WALL_MIN_MM + (WALL_MAX_MM - WALL_MIN_MM) * share
        depth[top:bottom, column] = int(round(PLANE_MM - wall_height))
    return bounds


def painted_heights(minimum=WALL_MIN_MM, maximum=WALL_MAX_MM, count=100):
    """Heights of a wall: every value from ``minimum`` to ``maximum``, in mm."""

    return np.linspace(minimum / 1000.0, maximum / 1000.0, count)


# The candidate ``detect_parts`` returned for this scene before T-052, recorded
# from the working tree at HEAD.  Only the new ``top_face_only`` key is added by
# the change; every value below has to stay identical for a part under 25 mm.
GOLDEN_SHORT_CANDIDATE = {
    "candidate_id": "candidate-1",
    "centroid_px": [300.0, 180.0],
    "bbox_px": [213, 101, 175, 159],
    "position_camera_m": [-0.011159, 0.0, 0.385],
    "position_base_m": [-0.011159, 0.0, 0.385],
    "orientation_xyzw": [0.0, 0.0, 0.17350299, 0.98483334],
    "dimensions_m": [0.097645, 0.088717, 0.015],
    "point_count": 16297,
    "confidence": 0.99,
    "clipped": False,
    "footprint_diameter_m": 0.081783,
    "footprint_m": [0.080373, 0.065309],
    "footprint_angle_rad": 0.348771,
    "orientation_meaningful": True,
    "filled_area_px": 16873,
    "depth_ratio": 0.965863,
    "outline_px": [[347.7, 259.6], [387.7, 149.6], [252.3, 100.4], [212.3, 210.4]],
    "silhouette_px": [[212.3, 210.4], [252.3, 100.4], [387.7, 149.6], [347.7, 259.6]],
    "top_face_only": False,
}


class TopFaceFootprintTests(unittest.TestCase):
    """The top-face rule on scenes drawn into a depth frame."""

    def setUp(self):
        SCRATCH.mkdir(parents=True, exist_ok=True)
        self.addCleanup(shutil.rmtree, SCRATCH, ignore_errors=True)

    def detect(self, name, draw, region=REGION):
        folder = SCRATCH / name
        depth = np.full((HEIGHT, WIDTH), PLANE_MM, dtype=np.uint16)
        bounds = draw(depth)
        write_bundle(folder, depth)
        return detect_parts(folder, CALIBRATION, region), bounds

    def test_a_tall_boxs_footprint_is_its_top_face(self):
        detection, bounds = self.detect(
            "tall-offset",
            lambda depth: paint_tall_box(
                depth, TOWER_CENTRE, TOWER_LONG_MM, TOWER_SHORT_MM
            ),
        )
        self.assertEqual(len(detection["candidates"]), 1)
        self.assertEqual(detection["outside_region_count"], 0)
        self.assertFalse(detection["uncertain"])
        json.dumps(detection, allow_nan=False)
        candidate = detection["candidates"][0]
        self.assertTrue(candidate["top_face_only"])
        # The wall is 20 px wide on the left of this top face and would make the
        # footprint about 10 mm longer on the short side if it were measured.
        self.assertGreater(candidate["bbox_px"][2], 130)
        self.assertAlmostEqual(
            candidate["footprint_m"][0] * 1000.0, TOWER_LONG_MM, delta=1.0
        )
        self.assertAlmostEqual(
            candidate["footprint_m"][1] * 1000.0, TOWER_SHORT_MM, delta=1.0
        )
        # The centre is the centre of the painted top face, within 1 mm.  The
        # wall adds at most its topmost pixel column, so the centre may move by
        # half a pixel from the wall's side.
        top_centre_u = 0.5 * (bounds["left"] + bounds["right"])
        top_centre_v = 0.5 * (bounds["top"] + bounds["bottom"])
        self.assertAlmostEqual(
            candidate["centroid_px"][0], top_centre_u, delta=1.0 / TOP_PIXEL_MM
        )
        self.assertAlmostEqual(
            candidate["centroid_px"][1], top_centre_v, delta=1.0 / TOP_PIXEL_MM
        )
        self.assertAlmostEqual(
            candidate["dimensions_m"][2] * 1000.0, TOWER_HEIGHT_MM, delta=1.0
        )

    def test_the_same_box_at_the_image_centre_gives_the_same_footprint(self):
        offset, _ = self.detect(
            "same-offset",
            lambda depth: paint_tall_box(
                depth, TOWER_CENTRE, TOWER_LONG_MM, TOWER_SHORT_MM
            ),
        )
        centred, bounds = self.detect(
            "same-centre",
            lambda depth: paint_tall_box(
                depth, (CX, 180.0), TOWER_LONG_MM, TOWER_SHORT_MM, wall=False
            ),
        )
        offset_candidate = offset["candidates"][0]
        centre_candidate = centred["candidates"][0]
        self.assertTrue(offset_candidate["top_face_only"])
        self.assertTrue(centre_candidate["top_face_only"])
        for observed, expected in zip(
            offset_candidate["footprint_m"], centre_candidate["footprint_m"]
        ):
            self.assertLess(abs(observed - expected) * 1000.0, 1.0)
        # At the centre no wall is visible: the centre is the top face's own.
        self.assertAlmostEqual(centre_candidate["centroid_px"][0], CX, delta=1.0)
        self.assertAlmostEqual(centre_candidate["centroid_px"][1], 180.0, delta=1.0)

    def test_a_short_part_keeps_every_previously_reported_value(self):
        # A 15 mm part at a 20 degree angle with a depth hole inside it: the
        # hole is filled by the footprint, so the rectangle and the diameter
        # have to stay exactly as they were under the old code.
        def draw(depth):
            rectangle(depth, (300.0, 180.0), 80.0, 65.0, 20.0)
            block(depth, 165, 285, 24, 24, value=0)

        detection, _ = self.detect("short", draw, region=[0.2, 0.2, 0.6, 0.6])
        self.assertEqual(len(detection["candidates"]), 1)
        candidate = detection["candidates"][0]
        self.assertFalse(candidate["top_face_only"])
        self.assertEqual(candidate, GOLDEN_SHORT_CANDIDATE)

    def test_a_band_with_too_few_pixels_uses_every_pixel(self):
        # A narrow 60 mm tall post: its 5 x 5 mm top holds 100 pixels, but the
        # wall adds 35 columns of 10, so the band is only about 22 % of the
        # object and falls back.  The footprint then covers the wall, exactly as
        # before.
        detection, _ = self.detect(
            "fallback",
            lambda depth: paint_tall_box(depth, (560.0, 180.0), 5.0, 5.0),
        )
        self.assertEqual(len(detection["candidates"]), 1)
        candidate = detection["candidates"][0]
        self.assertFalse(candidate["top_face_only"])
        self.assertGreater(candidate["footprint_m"][0] * 1000.0, 10.0)

    def test_the_helper_falls_back_on_either_condition(self):
        # 60 top pixels are fewer than half the 180 px object floor, even with
        # a wide wall to measure instead.  The wall stops at 53 mm, below the
        # band, so it does not add pixels to the selection.
        pixels = np.column_stack(
            (np.zeros(160, dtype=int), np.arange(160, dtype=int))
        )
        heights = np.concatenate(
            (
                np.full(60, TOWER_HEIGHT_MM / 1000.0),
                painted_heights(maximum=53.0, count=100),
            )
        )
        selected, top_face_only = _top_face_pixels(pixels, heights, 180)
        self.assertFalse(top_face_only)
        self.assertEqual(len(selected), len(pixels))

        # 95 top pixels clear the 90 px floor, but 95 is less than 30 % of the
        # object because the wall holds 250 pixels.
        pixels = np.column_stack(
            (np.zeros(345, dtype=int), np.arange(345, dtype=int))
        )
        heights = np.concatenate(
            (
                np.full(95, TOWER_HEIGHT_MM / 1000.0),
                painted_heights(maximum=53.0, count=250),
            )
        )
        selected, top_face_only = _top_face_pixels(pixels, heights, 180)
        self.assertFalse(top_face_only)
        self.assertEqual(len(selected), len(pixels))

        # A wide top and a narrow wall keep the band, and only the top pixels.
        pixels = np.column_stack(
            (np.zeros(300, dtype=int), np.arange(300, dtype=int))
        )
        heights = np.concatenate(
            (
                np.full(200, TOWER_HEIGHT_MM / 1000.0),
                painted_heights(maximum=53.0, count=100),
            )
        )
        selected, top_face_only = _top_face_pixels(pixels, heights, 180)
        self.assertTrue(top_face_only)
        self.assertEqual(len(selected), 200)

        # A part under TALL_PART_MIN_MM keeps every pixel whatever its shape.
        pixels = np.column_stack(
            (np.zeros(300, dtype=int), np.arange(300, dtype=int))
        )
        heights = np.concatenate(
            (np.full(150, 0.024), np.linspace(0.005, 0.023, 150))
        )
        selected, top_face_only = _top_face_pixels(pixels, heights, 180)
        self.assertFalse(top_face_only)
        self.assertEqual(len(selected), len(pixels))

    def test_locate_part_measures_the_same_top_face(self):
        folder = SCRATCH / "locate"
        depth = np.full((HEIGHT, WIDTH), PLANE_MM, dtype=np.uint16)
        paint_tall_box(depth, TOWER_CENTRE, TOWER_LONG_MM, TOWER_SHORT_MM)
        write_bundle(folder, depth)
        detection = detect_parts(folder, CALIBRATION, REGION)
        self.assertEqual(len(detection["candidates"]), 1)
        # The ROI holds the whole object: its top face and the visible wall.
        located = locate_part(folder, [0.60, 0.28, 0.33, 0.44])
        self.assertIsNotNone(located)
        self.assertTrue(located["top_face_only"])
        self.assertEqual(located["footprint_m"], detection["candidates"][0]["footprint_m"])
        self.assertAlmostEqual(located["height_m"], 0.060, delta=0.001)
        # ``mask`` is a numpy array, so the JSON check covers the plain values.
        json.dumps(
            {key: value for key, value in located.items() if key != "mask"},
            allow_nan=False,
        )


class RecordedTopFaceTests(unittest.TestCase):
    """The exported captures that show the wall, skipped when they are absent."""

    @staticmethod
    def load(name):
        folder = RECORDINGS / name
        bundle = folder / f"{name}.rgbd"
        if not bundle.is_dir():
            return None
        cell = json.loads((folder / "cell_inspect_a.json").read_text(encoding="utf-8"))
        detection = detect_parts(
            bundle,
            {"camera_to_base": cell["camera_to_base"]},
            cell["detection_region"],
        )
        return detection

    def test_the_boxes_export_stays_certain_with_two_candidates(self):
        detection = self.load("577062ff27294535ba6594cf36fff71f")
        if detection is None:
            self.skipTest("recorded capture 577062ff is absent")
        self.assertFalse(detection["uncertain"])
        self.assertEqual(len(detection["candidates"]), 2)
        self.assertTrue(all(c["top_face_only"] for c in detection["candidates"]))
        self.assertLess(
            detection["largest_unassigned_blob_pixels"],
            detection["unassigned_blob_limit_pixels"],
        )
        json.dumps(detection, allow_nan=False)

    def test_the_right_box_is_as_narrow_as_the_other_two(self):
        detection = self.load("2f5fb2e3b7da4511b957d1ed086039a3")
        if detection is None:
            self.skipTest("recorded capture 2f5fb2e3 is absent")
        self.assertFalse(detection["uncertain"])
        self.assertEqual(len(detection["candidates"]), 3)
        right = max(
            detection["candidates"], key=lambda candidate: candidate["centroid_px"][0]
        )
        self.assertTrue(right["top_face_only"])
        # Before T-052 the right box measured 65.9 mm on its short side against
        # 52.2 and 52.1 mm for the other two: the wall it showed the camera.
        for other in detection["candidates"]:
            if other is right:
                continue
            self.assertTrue(other["top_face_only"])
            self.assertLessEqual(
                abs(right["footprint_m"][1] - other["footprint_m"][1]) * 1000.0,
                4.0,
            )
        self.assertLess(right["footprint_m"][1] * 1000.0, 55.0)
        self.assertAlmostEqual(
            right["footprint_m"][0] * 1000.0, 104.9, delta=4.0
        )
        json.dumps(detection, allow_nan=False)

    def test_a_short_recorded_part_keeps_its_candidates(self):
        # The relay holders and the caps are below 25 mm, so the rule must not
        # engage: the measured pixels stay the whole object and every value is
        # the one the old code produced (the golden short-part scene above pins
        # that arithmetic).  A height above the top means the scene changed.
        expected_counts = {
            "ed4807e278c441078bdf05adb9b52273": 3,
            "be897deac0d94ffe9c451af989d08deb": 5,
            "15280a9d5f464174a84f8a518ee6f66b": 5,
        }
        seen = 0
        for name, count in expected_counts.items():
            detection = self.load(name)
            if detection is None:
                continue
            seen += 1
            self.assertEqual(len(detection["candidates"]), count, name)
            for candidate in detection["candidates"]:
                self.assertFalse(candidate["top_face_only"], name)
                self.assertLess(candidate["dimensions_m"][2], TALL_PART_MIN_MM / 1000.0, name)
        if not seen:
            self.skipTest("the relay and cap exports are absent")


if __name__ == "__main__":
    unittest.main()
