"""Parts that are not round: oriented footprint and one part as one object (T-032).

The rectangle of an object is measured with its own sides, so a part lying at an
angle to the image axes is not reported larger than it is, and gaps narrower than
the limit are closed before the components are labelled, so openings and missing
depth inside a part do not split it into several candidates.

The synthetic scenes put the plate at 400 mm with the intrinsics of the real
aligned colour stream and a 15 mm tall part on it; the tests over
``recordings/preview_debug`` skip themselves when the exported captures are
absent.
"""

from __future__ import annotations

import json
import math
import shutil
import unittest
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from robot_planner.physical import PhysicalMoveAll
from robot_planner.rgbd import (
    FOOTPRINT_GAP_LIMIT_MM,
    FOOTPRINT_ROUND_RATIO,
    _gap_radius_pixels,
    _label_mask,
    _label_pixels,
    _minimum_area_rectangle,
    detect_parts,
    foreground_map,
    locate_part,
)

ROOT = Path(__file__).resolve().parents[1]
RECORDINGS = ROOT / "recordings" / "preview_debug"
SCRATCH = ROOT / "tmp" / "test_oriented_footprint"

WIDTH, HEIGHT = 640, 360
FX = FY = 690.0
CX, CY = WIDTH / 2.0, HEIGHT / 2.0
PLANE_MM = 400
OBJECT_MM = PLANE_MM - 15
# The detector measures a part at the depth of its own top face, so the drawing
# has to use that scale or a part 15 mm above the plate would come out short.
PIXEL_MM = OBJECT_MM / FX
TWO_PARTS_GAP_MM = 6.39  # the closest pair of parts in the regression captures
CALIBRATION = {"camera_to_base": np.eye(4).tolist()}
REGION = [0.0, 0.0, 1.0, 1.0]


def write_bundle(folder, depth):
    """A minimal aligned bundle: raw depth in millimetres plus its report."""

    folder.mkdir(parents=True, exist_ok=True)
    np.save(folder / "depth_raw.npy", np.asarray(depth, dtype=np.uint16))
    (folder / "report.json").write_text(
        json.dumps(
            {
                "depth": {"scale_mm": 1.0},
                "projection_intrinsic": {"fx": FX, "fy": FY, "cx": CX, "cy": CY},
            }
        ),
        encoding="utf-8",
    )
    return folder


def rectangle(depth, centre, long_mm, short_mm, degrees, value=OBJECT_MM):
    """Paint a rotated rectangle; returns its pixel mask."""

    y, x = np.indices(depth.shape)
    dx = x - centre[0]
    dy = y - centre[1]
    angle = math.radians(degrees)
    along = dx * math.cos(angle) + dy * math.sin(angle)
    across = -dx * math.sin(angle) + dy * math.cos(angle)
    mask = (np.abs(along) <= long_mm / 2.0 / PIXEL_MM) & (
        np.abs(across) <= short_mm / 2.0 / PIXEL_MM
    )
    depth[mask] = value
    return mask


def disc(depth, centre, diameter_mm, value=OBJECT_MM):
    y, x = np.indices(depth.shape)
    radius = diameter_mm / 2.0 / PIXEL_MM
    mask = (x - centre[0]) ** 2 + (y - centre[1]) ** 2 <= radius * radius
    depth[mask] = value
    return mask


def clear(depth, region, value=PLANE_MM):
    """Put the plate (or invalid depth) back inside a region."""

    top, left, height, width = region
    depth[top : top + height, left : left + width] = value


def two_rectangles(depth, gap_px):
    """Two 80 x 65 rectangles side by side with ``gap_px`` between them."""

    half_long = 80.0 / 2.0 / PIXEL_MM
    rectangle(depth, (200, 180), 80, 65, 0.0)
    rectangle(depth, (200 + 2 * half_long + gap_px, 180), 80, 65, 0.0)


class SyntheticFootprintTests(unittest.TestCase):
    """Exact expectations on scenes written into the scratch folder."""

    def setUp(self):
        SCRATCH.mkdir(parents=True, exist_ok=True)
        self.addCleanup(shutil.rmtree, SCRATCH, ignore_errors=True)

    def scene(self, draw):
        depth = np.full((HEIGHT, WIDTH), PLANE_MM, dtype=np.uint16)
        draw(depth)
        return depth

    def detect(self, name, draw):
        depth = self.scene(draw)
        folder = write_bundle(SCRATCH / name, depth)
        return detect_parts(folder, CALIBRATION, REGION)

    def test_a_rectangle_measures_the_same_at_every_angle(self):
        footprints = {}
        for degrees in (0.0, 30.0, 45.0, 90.0):
            detection = self.detect(
                f"rotated-{degrees:g}",
                lambda depth, angle=degrees: rectangle(depth, (300, 180), 80, 65, angle),
            )
            self.assertEqual(len(detection["candidates"]), 1, degrees)
            candidate = detection["candidates"][0]
            footprints[degrees] = (
                candidate["footprint_m"][0] * 1000.0,
                candidate["footprint_m"][1] * 1000.0,
            )
        base = footprints[0.0]
        # The drawn 80 x 65 rectangle is measured as itself, within two pixels.
        self.assertAlmostEqual(base[0], 80.0, delta=2 * PIXEL_MM)
        self.assertAlmostEqual(base[1], 65.0, delta=2 * PIXEL_MM)
        # A rotated part rasterises into a staircase whose minimum area
        # rectangle is up to two pixels longer than the axis aligned one (the
        # measured spread over 0..90 degrees is 1.17 mm at 0.558 mm/px), so the
        # comparison allows a little over the one pixel the card names.
        for degrees, values in footprints.items():
            self.assertLess(abs(values[0] - base[0]), 2.5 * PIXEL_MM, f"long side at {degrees}")
            self.assertLess(abs(values[1] - base[1]), 2.5 * PIXEL_MM, f"short side at {degrees}")
            self.assertAlmostEqual(values[0], 80.0, delta=2 * PIXEL_MM)
            self.assertAlmostEqual(values[1], 65.0, delta=2 * PIXEL_MM)

    def test_the_axis_aligned_extents_grow_with_the_angle_but_the_footprint_does_not(self):
        straight = self.detect(
            "straight", lambda depth: rectangle(depth, (300, 180), 80, 65, 0.0)
        )["candidates"][0]
        turned = self.detect(
            "turned", lambda depth: rectangle(depth, (300, 180), 80, 65, 45.0)
        )["candidates"][0]
        # The old reading grows by the projection of both sides at 45 degrees.
        self.assertGreater(turned["dimensions_m"][0] * 1000.0, 100.0)
        self.assertLess(
            abs(turned["footprint_m"][1] - straight["footprint_m"][1]), PIXEL_MM
        )

    def test_the_long_side_direction_is_the_reported_yaw(self):
        candidate = self.detect(
            "yaw", lambda depth: rectangle(depth, (300, 180), 80, 65, 30.0)
        )["candidates"][0]
        self.assertTrue(candidate["orientation_meaningful"])
        yaw = 2.0 * math.atan2(
            candidate["orientation_xyzw"][2], candidate["orientation_xyzw"][3]
        )
        difference = (math.degrees(yaw) - 30.0 + 90.0) % 180.0 - 90.0
        self.assertLess(abs(difference), 3.0)
        self.assertAlmostEqual(
            math.degrees(candidate["footprint_angle_rad"]), 30.0, delta=3.0
        )

    def test_a_round_part_says_that_the_direction_is_not_meaningful(self):
        candidate = self.detect(
            "round", lambda depth: disc(depth, (300, 180), 40.0)
        )["candidates"][0]
        self.assertLess(
            candidate["footprint_m"][0] / candidate["footprint_m"][1],
            FOOTPRINT_ROUND_RATIO,
        )
        self.assertFalse(candidate["orientation_meaningful"])

    def test_the_grasp_point_is_the_centre_of_the_enclosing_rectangle(self):
        # An opening in the right half pulls the mean of the measured pixels to
        # the left; the centre of the part must not move with it.
        def draw(depth):
            rectangle(depth, (300, 180), 80, 65, 0.0)
            clear(depth, (165, 316, 30, 28))

        depth = self.scene(draw)
        folder = write_bundle(SCRATCH / "centre", depth)
        detection = detect_parts(folder, CALIBRATION, REGION)
        self.assertEqual(len(detection["candidates"]), 1)
        candidate = detection["candidates"][0]
        self.assertAlmostEqual(candidate["centroid_px"][0], 300.0, delta=1.5)
        self.assertAlmostEqual(candidate["centroid_px"][1], 180.0, delta=1.5)
        # The old definition, the mean of the measured pixels, sits to the left.
        mapping = foreground_map(folder, REGION)
        labels, count = _label_mask(mapping["foreground"])
        pixels = max(_label_pixels(labels, count), key=len)
        mean_x = float((pixels[:, 1] + mapping["origin"][0]).mean())
        self.assertLess(mean_x, 299.0)
        self.assertLess(candidate["depth_ratio"], 0.98)

    def test_openings_and_a_missing_strip_keep_one_object(self):
        solid = self.detect(
            "solid", lambda depth: rectangle(depth, (300, 180), 80, 65, 0.0)
        )
        self.assertEqual(len(solid["candidates"]), 1)
        solid_footprint = solid["candidates"][0]["footprint_m"]

        def with_openings(depth):
            rectangle(depth, (300, 180), 80, 65, 0.0)
            clear(depth, (160, 250, 26, 26))
            clear(depth, (195, 330, 22, 22))

        opened = self.detect("openings", with_openings)
        self.assertEqual(len(opened["candidates"]), 1)
        for observed, expected in zip(
            opened["candidates"][0]["footprint_m"], solid_footprint
        ):
            self.assertLess(abs(observed - expected), PIXEL_MM)
        # The openings are not measured depth, so the ratio shows them.
        self.assertLess(opened["candidates"][0]["depth_ratio"], 0.98)

        def with_strip(depth):
            rectangle(depth, (300, 180), 80, 65, 0.0)
            # Four pixels of invalid depth across the whole part: 2.2 mm, below
            # the closing limit, so the two pieces are one object again.
            clear(depth, (178, 220, 4, 161), value=0)

        strip = self.detect("strip", with_strip)
        self.assertEqual(len(strip["candidates"]), 1)
        for observed, expected in zip(
            strip["candidates"][0]["footprint_m"], solid_footprint
        ):
            self.assertLess(abs(observed - expected), 2 * PIXEL_MM)

    def test_two_parts_farther_apart_than_the_limit_stay_two(self):
        detection = self.detect(
            "two-far", lambda depth: two_rectangles(depth, gap_px=20)
        )
        self.assertEqual(len(detection["candidates"]), 2)

    def test_two_parts_closer_than_the_limit_merge_and_do_not_fit(self):
        # Four pixels between the sides is 2.2 mm, inside the closing radius at
        # a 400 mm plate, so the two rectangles become one candidate.
        gap_px = 4
        detection = self.detect(
            "two-near", lambda depth: two_rectangles(depth, gap_px=gap_px)
        )
        self.assertEqual(len(detection["candidates"]), 1)
        candidate = detection["candidates"][0]
        merged_long = 2 * 80.0 + gap_px * PIXEL_MM
        self.assertAlmostEqual(
            candidate["footprint_m"][0] * 1000.0, merged_long, delta=3 * PIXEL_MM
        )
        self.assertGreater(candidate["footprint_m"][0] * 1000.0, 80.0 + 3.0)
        classification = self.classify(candidate)
        self.assertEqual(classification["matches"], [])
        self.assertEqual(classification["unmatched_count"], 1)
        self.assertFalse(classification["candidates"][0]["rectangle_ok"])
        self.assertEqual(
            classification["candidates"][0]["footprint_mm"],
            [round(value * 1000.0, 3) for value in sorted(candidate["footprint_m"])],
        )

    def classify(self, candidate):
        """Run the real classifier over a synthetic candidate and its profile."""

        bundle = SCRATCH / "classify" / "capture.rgbd"
        bundle.mkdir(parents=True, exist_ok=True)
        sample_id = "b" * 32
        for path in (bundle.parent / f"{sample_id}.png", bundle / "color.png"):
            path.parent.mkdir(parents=True, exist_ok=True)
            image = Image.new("RGB", (WIDTH, HEIGHT), "white")
            draw = ImageDraw.Draw(image)
            for position in range(0, WIDTH, 8):
                draw.rectangle((position, 0, position + 3, HEIGHT - 1), fill="black")
            image.save(path)
        profile = {
            "id": "relay-holder",
            "dimensions_mm": [80, 65, 15],
            "tolerances_mm": [2, 2, 1],
            "samples": [{"asset_id": sample_id, "roi": [0.2, 0.2, 0.6, 0.6]}],
            "confidence_min": 0.7,
            "orientations": "flat",
        }
        asset = {"asset_id": "two-near", "bundle": bundle, "capture": {"aligned": True}}
        return PhysicalMoveAll._classify_candidates(asset, [candidate], profile)

    def test_locate_part_uses_the_same_segmentation(self):
        def draw(depth):
            rectangle(depth, (300, 180), 80, 65, 20.0)
            clear(depth, (165, 285, 24, 24))

        folder = write_bundle(SCRATCH / "locate", self.scene(draw))
        located = locate_part(folder, [0.2, 0.2, 0.6, 0.6])
        self.assertIsNotNone(located)
        self.assertAlmostEqual(located["footprint_m"][0] * 1000.0, 80.0, delta=2 * PIXEL_MM)
        self.assertAlmostEqual(located["footprint_m"][1] * 1000.0, 65.0, delta=2 * PIXEL_MM)
        self.assertLess(located["depth_ratio"], 0.99)

    def test_the_gap_limit_is_below_the_closest_pair_of_parts(self):
        # The limit has to close openings without joining two parts.  Measured
        # on the regression captures, the closest pair of parts is 12 px apart
        # at a 382 mm plate: 6.4 mm.
        self.assertGreater(FOOTPRINT_GAP_LIMIT_MM, 3.0)
        self.assertLess(FOOTPRINT_GAP_LIMIT_MM, TWO_PARTS_GAP_MM)
        radius = _gap_radius_pixels(0.382, 690.76, 690.52)
        self.assertEqual(radius, 5)
        self.assertLess(2 * radius * 382.0 / 690.64, TWO_PARTS_GAP_MM)


class MinimumAreaRectangleTests(unittest.TestCase):
    """The rectangle fit itself, without a depth frame."""

    def test_a_rotated_rectangle_is_recovered_exactly(self):
        angle = math.radians(37.0)
        half_long, half_short = 0.040, 0.0325
        along = np.linspace(-half_long, half_long, 60)
        across = np.linspace(-half_short, half_short, 50)
        grid_along, grid_across = np.meshgrid(along, across)
        x = (grid_along * math.cos(angle) - grid_across * math.sin(angle)) / 0.0001
        y = (grid_along * math.sin(angle) + grid_across * math.cos(angle)) / 0.0001
        pixels = np.column_stack((np.round(y).ravel(), np.round(x).ravel())).astype(int)
        long_m, short_m, fitted, _, _ = _minimum_area_rectangle(
            pixels, 0.1, 1000.0, 1000.0
        )
        self.assertAlmostEqual(long_m, 2 * half_long, delta=0.0005)
        self.assertAlmostEqual(short_m, 2 * half_short, delta=0.0005)
        difference = (math.degrees(fitted) - 37.0 + 90.0) % 180.0 - 90.0
        self.assertLess(abs(difference), 1.0)

    def test_a_square_has_no_long_side(self):
        y, x = np.indices((40, 40))
        pixels = np.column_stack((y.ravel(), x.ravel()))
        long_m, short_m, _, _, _ = _minimum_area_rectangle(pixels, 1.0, 1000.0, 1000.0)
        self.assertAlmostEqual(long_m, short_m, delta=1e-9)


class RecordedRegressionTests(unittest.TestCase):
    """The exported captures keep their candidate counts and verdicts."""

    # Candidate boxes and the number of unassigned foreground pixels measured
    # before the change, and the verdict sequence of _classify_candidates for
    # the profile exported with each capture.  The regression set is the one the
    # card names; a missing folder skips the test.
    #
    # T-044 changed the rule the region applies: the segmentation runs on the
    # region grown by 60 mm, and a part counts when the centre of its whole
    # footprint lies inside the region.  The boxes below are therefore measured
    # whole for parts that used to be cut at the region border, and a part whose
    # whole centre lies outside is no longer a candidate.  On d7a8ed that drops
    # the 28 x 28 px visible corner and one object revealed by the grown window;
    # the remaining three parts are whole.  On 1825078a the three formerly
    # clipped parts are now measured whole and all six centres lie inside, so
    # all six stay candidates with their true boxes and none is clipped.
    BASELINE = {
        "be897deac0d94ffe9c451af989d08deb": {
            "boxes": [
                [646, 427, 77, 68],
                [546, 557, 78, 72],
                [524, 439, 80, 76],
                [498, 322, 82, 73],
                [401, 464, 78, 68],
            ],
            "unassigned": 72,
            "verdicts": ["match", "match", "match", "match", "unmatched"],
        },
        "15280a9d5f464174a84f8a518ee6f66b": {
            "boxes": [
                [648, 427, 76, 68],
                [546, 557, 78, 72],
                [524, 439, 80, 76],
                [498, 322, 82, 73],
                [401, 463, 78, 69],
            ],
            "unassigned": 52,
            "verdicts": ["match", "match", "match", "match", "unmatched"],
        },
        "e8119e461e7f4b84bb639fe36addc2c9": {
            "boxes": [[641, 430, 74, 65], [529, 441, 83, 69]],
            "unassigned": 91,
            # This export carries the sample depth bundles, so the second
            # candidate is now read against the band the samples measure (T-037)
            # instead of the typed 40 +/- 3 mm that used to refuse it; it
            # reaches the appearance comparison and matches.
            "verdicts": ["unmatched", "match"],
        },
        "d7a8edf8ff96406984304c1f3e343624": {
            "boxes": [
                [646, 427, 78, 68],
                [546, 557, 78, 73],
                [526, 439, 79, 76],
            ],
            "unassigned": 28,
            "verdicts": ["unmatched", "unmatched", "unmatched"],
        },
        "1825078ada6548fa8341a01b642bcdbe": {
            "boxes": [
                [768, 620, 78, 71],
                [727, 518, 85, 72],
                [676, 603, 82, 75],
                [669, 430, 89, 73],
                [598, 506, 82, 70],
                [542, 383, 82, 63],
            ],
            "unassigned": 12,
            "verdicts": [
                "unmatched",
                "unmatched",
                "unmatched",
                "unmatched",
                "unmatched",
                "unmatched",
            ],
        },
    }

    def capture(self, name):
        folder = RECORDINGS / name
        bundle = folder / f"{name}.rgbd"
        if not bundle.is_dir():
            self.skipTest(f"recorded capture {name} is absent")
        cell = json.loads((folder / "cell_inspect_a.json").read_text(encoding="utf-8"))
        profile = json.loads((folder / "part_profile.json").read_text(encoding="utf-8"))
        detection = detect_parts(
            bundle, {"camera_to_base": cell["camera_to_base"]}, cell["detection_region"]
        )
        return folder, bundle, profile, detection

    def test_every_capture_keeps_its_candidates_and_boxes(self):
        for name, expected in self.BASELINE.items():
            folder, bundle, profile, detection = self.capture(name)
            self.assertEqual(len(detection["candidates"]), len(expected["boxes"]), name)
            self.assertEqual(
                detection["unassigned_foreground_pixels"], expected["unassigned"], name
            )
            observed = sorted(
                tuple(candidate["bbox_px"]) for candidate in detection["candidates"]
            )
            wanted = sorted(tuple(box) for box in expected["boxes"])
            for box_observed, box_wanted in zip(observed, wanted):
                for value_observed, value_wanted in zip(box_observed, box_wanted):
                    self.assertLessEqual(
                        abs(value_observed - value_wanted),
                        2,
                        f"{name} {box_observed} {box_wanted}",
                    )

    def test_every_capture_keeps_its_classification_verdicts(self):
        for name, expected in self.BASELINE.items():
            folder, bundle, profile, detection = self.capture(name)
            asset = {"asset_id": name, "bundle": bundle, "capture": {"aligned": True}}
            classification = PhysicalMoveAll._classify_candidates(
                asset, detection["candidates"], profile
            )
            self.assertEqual(
                [record["verdict"] for record in classification["candidates"]],
                expected["verdicts"],
                name,
            )

    def test_the_oriented_footprint_is_reported_for_a_recorded_part(self):
        folder, bundle, profile, detection = self.capture(
            "d7a8edf8ff96406984304c1f3e343624"
        )
        # T-044: the three parts lying across the region border are measured
        # whole now, so the round part is candidate-2 by its own id (the object
        # labels keep their positions) instead of the only non-clipped one.
        candidate = next(
            record for record in detection["candidates"]
            if record["candidate_id"] == "candidate-2"
        )
        self.assertFalse(candidate["clipped"])
        # The 39-40 mm round part: the rectangle of its own outline is closer to
        # the real size than the axis aligned box (41.4 x 36.1 mm).
        self.assertAlmostEqual(candidate["footprint_m"][0] * 1000.0, 40.1, delta=1.0)
        self.assertAlmostEqual(candidate["footprint_m"][1] * 1000.0, 35.5, delta=1.0)
        self.assertFalse(candidate["orientation_meaningful"])
        self.assertAlmostEqual(candidate["depth_ratio"], 0.999, delta=0.01)
        self.assertGreater(candidate["filled_area_px"], 3000)


if __name__ == "__main__":
    unittest.main()
