"""Part recognition must survive cropping, background and rotation (T-017).

The synthetic images here fix the behaviour of the new polar comparison and of
the classification rules; the tests over ``recordings/preview_debug`` skip
themselves when the exported captures are absent.
"""

from __future__ import annotations

import json
import math
import os
import shutil
import unittest
from pathlib import Path

from PIL import Image, ImageDraw

from robot_planner.physical import PhysicalMoveAll
from robot_planner.rgbd import detect_parts, locate_part
from robot_planner.vision import compare, compare_signatures, descriptor, polar_signature

ROOT = Path(__file__).resolve().parents[1]
RECORDINGS = ROOT / "recordings" / "preview_debug"
SCRATCH = ROOT / "tmp" / "test_recognition_matching"
ANGLES = 48
SIDE = 200
CENTRE = (SIDE / 2.0, SIDE / 2.0)
RADIUS = 70.0


def _bar(draw, degrees, radius=RADIUS - 12.0, width=9, fill="black"):
    end = (
        CENTRE[0] + radius * math.cos(math.radians(degrees)),
        CENTRE[1] + radius * math.sin(math.radians(degrees)),
    )
    draw.line((CENTRE[0], CENTRE[1], end[0], end[1]), fill=fill, width=width)


def part_image(path: Path, degrees=(0.0,), rotation=0.0, striped=False):
    """A disc with bars at the given angles, optionally turned as a whole."""

    background = "#7d7d7d"
    image = Image.new("RGB", (SIDE, SIDE), background)
    draw = ImageDraw.Draw(image)
    if striped:
        for position in range(0, SIDE, 14):
            draw.rectangle((position, 0, position + 6, SIDE), fill="#202020")
    draw.ellipse(
        (CENTRE[0] - RADIUS, CENTRE[1] - RADIUS, CENTRE[0] + RADIUS, CENTRE[1] + RADIUS),
        fill="#efefef",
    )
    for angle in degrees:
        _bar(draw, angle)
    if rotation:
        image = image.rotate(rotation, resample=Image.BILINEAR, center=CENTRE, fillcolor=background)
    path.parent.mkdir(parents=True, exist_ok=True)
    image.save(path)
    return path


def disc_mask(radius=RADIUS, size=SIDE):
    """Foreground mask of the disc, indexed as mask[y][x]."""

    return [
        [((x - CENTRE[0]) ** 2 + (y - CENTRE[1]) ** 2) <= radius * radius for x in range(size)]
        for y in range(size)
    ]


class PolarSignatureTests(unittest.TestCase):
    def setUp(self):
        SCRATCH.mkdir(parents=True, exist_ok=True)
        self.addCleanup(shutil.rmtree, SCRATCH, ignore_errors=True)

    def test_turning_the_part_does_not_change_the_comparison(self):
        base = part_image(SCRATCH / "base.png")
        reference = polar_signature(base, [0, 0, 1, 1])
        for rotation in (7.5, 15.0, 45.0, 90.0, 180.0, 270.0):
            turned = part_image(SCRATCH / f"turned-{rotation}.png", rotation=rotation)
            score = compare_signatures(reference, polar_signature(turned, [0, 0, 1, 1]))
            self.assertGreater(score, 0.95, f"rotation {rotation} scored {score:.4f}")
        # Any angle works: 37 degrees is not a whole number of 7.5 degree bins
        # and still scores at the aligned level.
        off_bin = part_image(SCRATCH / "turned-37.png", rotation=37.0)
        self.assertGreater(compare_signatures(reference, polar_signature(off_bin, [0, 0, 1, 1])), 0.95)
        # Half a bin apart is the worst case: the ring samples no longer line up.
        half_bin = part_image(SCRATCH / "turned-3-75.png", rotation=3.75)
        half_score = compare_signatures(reference, polar_signature(half_bin, [0, 0, 1, 1]))
        self.assertGreater(half_score, 0.8, f"rotation 3.75 scored {half_score:.4f}")
        self.assertLess(half_score, 0.95)

    def test_a_different_arrangement_scores_lower_than_a_turn(self):
        base = part_image(SCRATCH / "one-bar.png", degrees=(0.0,))
        other = part_image(SCRATCH / "two-bars.png", degrees=(0.0, 180.0))
        turned = part_image(SCRATCH / "one-bar-turned.png", degrees=(0.0,), rotation=90.0)
        reference = polar_signature(base, [0, 0, 1, 1])
        turned_score = compare_signatures(reference, polar_signature(turned, [0, 0, 1, 1]))
        other_score = compare_signatures(reference, polar_signature(other, [0, 0, 1, 1]))
        self.assertGreater(turned_score, 0.95)
        self.assertLess(other_score, 0.8, f"two bars scored {other_score:.4f}")
        self.assertLess(other_score, turned_score)

    def test_the_mask_ignores_a_structured_background(self):
        clean = part_image(SCRATCH / "clean.png")
        noisy = part_image(SCRATCH / "noisy.png", striped=True)
        reference = polar_signature(clean, [0, 0, 1, 1])
        mask = disc_mask()
        masked_both = compare_signatures(
            polar_signature(clean, [0, 0, 1, 1], mask),
            polar_signature(noisy, [0, 0, 1, 1], mask),
        )
        masked_candidate = compare_signatures(reference, polar_signature(noisy, [0, 0, 1, 1], mask))
        unmasked = compare_signatures(reference, polar_signature(noisy, [0, 0, 1, 1]))
        self.assertGreater(masked_both, 0.99, f"masked score {masked_both:.4f}")
        # The exposure is normalised on the inner rings, so a mask on one side
        # alone does not change the scale of the other side.
        self.assertGreater(masked_candidate, 0.95, f"one-sided mask {masked_candidate:.4f}")
        self.assertLess(unmasked, 0.8, f"unmasked score {unmasked:.4f}")

    def test_compare_signatures_is_zero_for_an_unusable_pair(self):
        self.assertEqual(compare_signatures([], []), 0.0)
        self.assertEqual(compare_signatures([1.0], [1.0]), 0.0)
        self.assertEqual(compare_signatures([None] * ANGLES * 2, [None] * ANGLES * 2), 0.0)


class ClassificationRuleTests(unittest.TestCase):
    """Rules that do not need a recorded capture."""

    def setUp(self):
        SCRATCH.mkdir(parents=True, exist_ok=True)
        self.addCleanup(shutil.rmtree, SCRATCH, ignore_errors=True)
        self.assets = SCRATCH / "assets"
        self.bundle = self.assets / "capture.rgbd"
        self.bundle.mkdir(parents=True)
        self.sample_id = "a" * 32
        self._bars(self.assets / f"{self.sample_id}.png", self.bundle / "color.png")
        self.profile = {
            "id": "taught-part",
            "dimensions_mm": [40, 40, 15],
            "tolerances_mm": [3, 3, 3],
            "samples": [{"asset_id": self.sample_id, "roi": [0.26, 0.26, 0.48, 0.48]}],
            "confidence_min": 0.7,
            "orientations": "flat",
        }
        self.asset = {"asset_id": "capture", "bundle": self.bundle, "capture": {"aligned": True}}
        self.candidate = {
            "candidate_id": "candidate-1",
            "dimensions_m": [0.04144, 0.03614, 0.01323],
            "bbox_px": [30, 30, 40, 40],
            "position_base_m": [0.4, 0.1, 0.2],
            "confidence": 0.99,
            "clipped": False,
            "footprint_diameter_m": 0.0,
        }

    @staticmethod
    def _bars(sample_path, capture_path):
        """The same vertical bar pattern in the learned sample and the capture."""

        for path in (sample_path, capture_path):
            path.parent.mkdir(parents=True, exist_ok=True)
            image = Image.new("RGB", (100, 100), "white")
            draw = ImageDraw.Draw(image)
            for position in range(30, 70, 8):
                draw.rectangle((position, 30, position + 3, 69), fill="black")
            image.save(path)

    def test_clipped_candidate_never_matches_and_is_counted(self):
        self.candidate["clipped"] = True
        self.candidate["dimensions_m"] = [0.04, 0.04, 0.015]
        classification = PhysicalMoveAll._classify_candidates(self.asset, [self.candidate], self.profile)
        self.assertEqual(classification["matches"], [])
        self.assertEqual(classification["clipped_count"], 1)
        self.assertEqual(classification["unmatched_count"], 0)

    def test_oval_part_matches_through_its_filled_disc(self):
        self.candidate["dimensions_m"] = [0.04144, 0.03614, 0.01323]
        # 41.4 x 36.1 mm alone is outside 40 +/- 3 mm on the short side.
        without = PhysicalMoveAll._classify_candidates(self.asset, [self.candidate], self.profile)
        self.assertEqual(without["matches"], [])
        self.assertEqual(without["unmatched_count"], 1)
        self.candidate["footprint_diameter_m"] = 0.0380
        with_disc = PhysicalMoveAll._classify_candidates(self.asset, [self.candidate], self.profile)
        self.assertEqual(with_disc["unmatched_count"], 0)
        self.assertEqual(len(with_disc["matches"]), 1)
        self.assertGreaterEqual(with_disc["matches"][0]["match_score"], self.profile["confidence_min"])

    def test_a_disc_that_is_out_of_tolerance_is_unmatched(self):
        self.candidate["footprint_diameter_m"] = 0.0460
        classification = PhysicalMoveAll._classify_candidates(self.asset, [self.candidate], self.profile)
        self.assertEqual(classification["matches"], [])
        self.assertEqual(classification["unmatched_count"], 1)

    def test_a_crop_below_the_smallest_size_is_not_an_error(self):
        image = Image.new("RGB", (1280, 720), "white")
        draw = ImageDraw.Draw(image)
        for position in range(0, 1280, 8):
            draw.rectangle((position, 0, position + 3, 719), fill="black")
        image.save(self.bundle / "color.png")
        tiny = dict(self.candidate)
        tiny["bbox_px"] = [640, 360, 28, 28]
        tiny["dimensions_m"] = [0.04, 0.04, 0.015]
        classification = PhysicalMoveAll._classify_candidates(self.asset, [tiny], self.profile)
        self.assertEqual(classification["matches"], [])
        self.assertEqual(classification["unmatched_count"], 1)
        self.assertEqual(classification["uncertain_count"], 0)


class RecordedCaptureTests(unittest.TestCase):
    """The two exported preview captures, skipped when they are absent."""

    def setUp(self):
        SCRATCH.mkdir(parents=True, exist_ok=True)
        self.addCleanup(shutil.rmtree, SCRATCH, ignore_errors=True)

    @staticmethod
    def _link(source: Path, target: Path):
        target.parent.mkdir(parents=True, exist_ok=True)
        try:
            os.link(source, target)
        except OSError:
            shutil.copy2(source, target)

    def _case(self, name):
        """Detection and profile of one exported capture, skipped when absent."""

        folder = RECORDINGS / name
        bundle = folder / f"{name}.rgbd"
        if not bundle.is_dir():
            self.skipTest(f"recorded capture {name} is absent")
        profile = json.loads((folder / "part_profile.json").read_text(encoding="utf-8"))
        cell = json.loads((folder / "cell_inspect_a.json").read_text(encoding="utf-8"))
        detection = detect_parts(bundle, {"camera_to_base": cell["camera_to_base"]}, cell["detection_region"])
        return folder, bundle, profile, detection

    def _asset_with_sample_depth(self, name, folder, bundle, profile):
        """An asset folder whose samples have depth, standing in for the live data directory.

        The live data directory keeps ``<asset>.rgbd`` next to every camera
        sample, but this sandbox may not read those bundles.  The capture bundle
        of the same place stands in for them here, so the test exercises the
        real code path (part located by depth inside the taught ROI, reference
        cropped with the candidate margin rule) on real images and real depth.
        """

        scratch = SCRATCH / name
        capture = scratch / f"{name}.rgbd"
        for file in ("color.png", "depth_raw.npy", "report.json"):
            self._link(bundle / file, capture / file)
        for sample in profile["samples"]:
            asset_id = sample["asset_id"]
            self._link(folder / f"sample-{asset_id}.png", scratch / f"{asset_id}.png")
            for file in ("depth_raw.npy", "report.json"):
                self._link(bundle / file, scratch / f"{asset_id}.rgbd" / file)
        return {"asset_id": name, "bundle": capture, "capture": {"aligned": True}}

    def test_region_border_parts_are_measured_whole_and_not_clipped(self):
        # T-044: the three parts lying across the left border of the detection
        # region used to be cut at it, flagged ``clipped`` and never picked.
        # They are now measured whole in the grown window, and because the
        # centres of their whole footprints lie inside the region they are all
        # candidates; none touches the image or the grown window border.
        folder, bundle, profile, detection = self._case("d7a8edf8ff96406984304c1f3e343624")
        clipped = [candidate for candidate in detection["candidates"] if candidate["clipped"]]
        self.assertEqual(len(detection["candidates"]), 3)
        self.assertEqual(len(clipped), 0)
        self.assertEqual(detection["clipped_count"], 0)
        # Two objects of the grown window lie outside the region by their
        # whole-footprint centre and are dropped, not reported.
        self.assertEqual(detection["outside_region_count"], 2)
        for candidate in detection["candidates"]:
            self.assertGreater(candidate["footprint_m"][0] * 1000.0, 38.0)
            self.assertGreater(candidate["footprint_m"][1] * 1000.0, 34.0)

    def test_the_inside_part_is_found_when_the_sample_has_depth(self):
        folder, bundle, profile, detection = self._case("d7a8edf8ff96406984304c1f3e343624")
        candidate = next(
            entry for entry in detection["candidates"]
            if entry["candidate_id"] == "candidate-2"
        )
        # The depth mask reads 41.4 x 36.1 mm for a round 39-40 mm part; the
        # filled silhouette gives 38.0 mm, which is inside 40 +/- 3 mm.
        self.assertAlmostEqual(candidate["dimensions_m"][0] * 1000, 41.4, delta=0.5)
        self.assertAlmostEqual(candidate["dimensions_m"][1] * 1000, 36.1, delta=0.5)
        self.assertAlmostEqual(candidate["footprint_diameter_m"] * 1000, 38.0, delta=1.0)
        asset = self._asset_with_sample_depth(
            "d7a8edf8ff96406984304c1f3e343624", folder, bundle, profile
        )
        classification = PhysicalMoveAll._classify_candidates(
            asset, detection["candidates"], profile
        )
        self.assertEqual(classification["clipped_count"], 0)
        # T-044: all three parts are whole now, so all three reach the
        # appearance comparison and match; before the change only the round one
        # could, because the other two were clipped slices of themselves.
        self.assertEqual(len(classification["matches"]), 3)
        matched = {match["candidate_id"] for match in classification["matches"]}
        self.assertIn(candidate["candidate_id"], matched)
        for match in classification["matches"]:
            self.assertGreaterEqual(match["match_score"], profile["confidence_min"])

    def test_the_exported_layout_alone_cannot_score_the_hand_drawn_roi(self):
        """Documents the limit of the export: it holds no sample depth bundle."""

        folder, bundle, profile, detection = self._case("d7a8edf8ff96406984304c1f3e343624")
        asset = {"asset_id": folder.name, "bundle": bundle, "capture": {"aligned": True}}
        classification = PhysicalMoveAll._classify_candidates(asset, detection["candidates"], profile)
        # No sample bundle and no `<asset>.rgbd` next to the capture, so the
        # hand-drawn ROI is the reference and the score stays far below 0.7.
        self.assertEqual(classification["matches"], [])
        self.assertEqual(classification["clipped_count"], 0)
        self.assertEqual(classification["unmatched_count"], 3)
        reference = descriptor(
            folder / f"sample-{profile['samples'][0]['asset_id']}.png", profile["samples"][0]["roi"]
        )
        inside = next(
            candidate for candidate in detection["candidates"]
            if candidate["candidate_id"] == "candidate-2"
        )
        box = inside["bbox_px"]
        margin = max(2, round(0.1 * max(box[2], box[3])))
        appearance = descriptor(
            bundle / "color.png",
            [
                (box[0] - margin) / 1280,
                (box[1] - margin) / 720,
                (box[2] + 2 * margin) / 1280,
                (box[3] + 2 * margin) / 720,
            ],
        )
        self.assertLess(compare(reference, appearance), profile["confidence_min"])

    def test_locates_the_part_inside_a_taught_roi(self):
        folder, bundle, profile, detection = self._case("d7a8edf8ff96406984304c1f3e343624")
        sample = profile["samples"][0]
        located = locate_part(bundle, sample["roi"])
        self.assertIsNotNone(located)
        self.assertFalse(located["clipped"])
        # The located crop is the part box plus the same 10 % margin the
        # candidate crop uses, and it is smaller than the hand-drawn ROI.
        self.assertLess(located["roi"][2], sample["roi"][2])
        self.assertLess(located["roi"][3], sample["roi"][3])
        self.assertAlmostEqual(located["footprint_diameter_m"] * 1000, 36.8, delta=1.5)
        self.assertGreater(located["point_count"], 1000)
        self.assertEqual(len(located["mask"]), located["bbox_px"][3])

    def test_the_earlier_capture_keeps_its_numbers(self):
        folder, bundle, profile, detection = self._case("1825078ada6548fa8341a01b642bcdbe")
        # T-044 measures the three parts of the lower region border whole, so
        # all six are whole objects now and none is clipped.
        self.assertEqual(len(detection["candidates"]), 6)
        self.assertEqual(detection["clipped_count"], 0)
        # The earlier capture reads wider than tall for every part; the filled
        # disc only rescues the three whose silhouette is a full circle.
        diameters = sorted(
            round(candidate["footprint_diameter_m"] * 1000, 1) for candidate in detection["candidates"]
        )
        self.assertEqual(diameters, [35.7, 38.1, 39.7, 40.3, 40.4, 41.0])


if __name__ == "__main__":
    unittest.main()
