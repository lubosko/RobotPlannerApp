"""The accepted size of a part is measured from its taught samples (T-037).

The size the operator types into the part form was the biggest source of false
rejections: the audit of 2026-10-10 to 2026-10-13 shows that the size gate
refused 55 of 86 part-sized sightings of a clear round cap whose typed
40 x 40 x 13 mm with 3 / 3 / 2 tolerances does not describe what the camera
measures.  ``_classify_candidates`` now derives the expected size and its
accepted band from the samples the camera located by depth, and it falls back
to the typed numbers only for a profile whose samples carry no depth.

The synthetic tests patch ``locate_part`` so the measured size of a sample is
exact; the tests over ``recordings/preview_debug`` skip themselves when the
exported captures are absent.
"""

from __future__ import annotations

import json
import os
import shutil
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image

from robot_planner.physical import (
    SIZE_FOOTPRINT_FLOOR_MM,
    SIZE_GROUP_GAP_MM,
    SIZE_HEIGHT_FLOOR_MM,
    SIZE_TOLERANCE_RELATIVE,
    PhysicalMoveAll,
    _sample_size_groups,
)
from robot_planner.rgbd import RgbdError, detect_parts, locate_part

ROOT = Path(__file__).resolve().parents[1]
RECORDINGS = ROOT / "recordings" / "preview_debug"
SCRATCH = ROOT / "tmp" / "test_size_from_samples"

PLANE_MM = 550
FX = FY = 690.0
SIDE = 1280
IMAGE_HEIGHT = 720
# The candidate box of every synthetic test.  Its crop, after the 10 % margin
# and the clamp at the image edge, is the region the sample ROI of the same
# test describes, so the appearance comparison scores the same picture.
CANDIDATE_BOX = [736, 368, 384, 272]
# The candidate crop, after the 10 % margin and away from the image edge.
CANDIDATE_MARGIN = max(2, round(0.1 * max(CANDIDATE_BOX[2], CANDIDATE_BOX[3])))
CROP = [
    CANDIDATE_BOX[0] - CANDIDATE_MARGIN,
    CANDIDATE_BOX[1] - CANDIDATE_MARGIN,
    CANDIDATE_BOX[2] + 2 * CANDIDATE_MARGIN,
    CANDIDATE_BOX[3] + 2 * CANDIDATE_MARGIN,
]
SAMPLE_ROI = [CROP[0] / SIDE, CROP[1] / IMAGE_HEIGHT, CROP[2] / SIDE, CROP[3] / IMAGE_HEIGHT]


def write_bundle(folder: Path, size_mm=None, height_mm=None):
    """A one-part aligned bundle: a square of ``size_mm`` above a flat plate.

    Without ``size_mm`` the frame is only the plate, which is what a test wants
    when the part is described by candidate records instead of by the depth.
    """

    folder.mkdir(parents=True, exist_ok=True)
    depth = np.full((IMAGE_HEIGHT, SIDE), PLANE_MM, dtype=np.uint16)
    if size_mm is not None:
        value = PLANE_MM - (height_mm if height_mm is not None else 13.0)
        pixel_mm = value / FX
        half = size_mm / 2.0 / pixel_mm
        centre_x, centre_y = SIDE / 2.0, IMAGE_HEIGHT / 2.0
        y, x = np.indices(depth.shape)
        mask = (np.abs(x - centre_x) <= half) & (np.abs(y - centre_y) <= half)
        depth[mask] = value
    np.save(folder / "depth_raw.npy", depth)
    (folder / "report.json").write_text(
        json.dumps(
            {
                "depth": {"scale_mm": 1.0},
                "projection_intrinsic": {
                    "fx": FX,
                    "fy": FY,
                    "cx": SIDE / 2.0,
                    "cy": IMAGE_HEIGHT / 2.0,
                },
            }
        ),
        encoding="utf-8",
    )
    return folder


def write_warped_image(path: Path, phase: float = 0.0):
    """A coarse pattern, so the descriptor is not all zeros and scores exactly.

    A smooth pattern survives the 24 x 24 resize much better than fine stripes,
    which alias differently for two crops of different size.  ``phase`` moves
    the whole pattern, so two groups of samples can look different.
    """

    path.parent.mkdir(parents=True, exist_ok=True)
    y, x = np.indices((IMAGE_HEIGHT, SIDE))
    sine = np.sin(2.0 * np.pi * (x / SIDE + phase)) + np.cos(
        2.0 * np.pi * (y / IMAGE_HEIGHT + phase)
    )
    value = np.clip((sine + 2.0) / 4.0 * 255.0, 0, 255).astype(np.uint8)
    array = np.repeat(value[:, :, None], 3, axis=2)
    Image.fromarray(array, "RGB").save(path)
    return path


def sample_reading(sides_mm, disc_mm, height_mm):
    """What ``locate_part`` returns for a sample with the given size.

    ``sides_mm`` is the pair of footprint sides in millimetres, as the located
    sample reports them.
    """

    long_mm, short_mm = max(sides_mm), min(sides_mm)
    return {
        "bbox_px": [64, 64, 128, 128],
        "roi": list(SAMPLE_ROI),
        "mask": np.ones((128, 128), dtype=bool),
        "point_count": 4000,
        "clipped": False,
        "depth_m": 0.55,
        "height_m": height_mm / 1000.0,
        "footprint_diameter_m": disc_mm / 1000.0,
        "footprint_m": [long_mm / 1000.0, short_mm / 1000.0],
        "depth_ratio": 0.99,
    }


def candidate_record(sides_mm, height_mm, disc_mm, candidate_id="candidate-1"):
    """A live candidate as the detector reports it, in metres."""

    long_mm, short_mm = max(sides_mm), min(sides_mm)
    return {
        "candidate_id": candidate_id,
        "dimensions_m": [long_mm / 1000.0, short_mm / 1000.0, height_mm / 1000.0],
        "footprint_m": [long_mm / 1000.0, short_mm / 1000.0],
        "footprint_diameter_m": disc_mm / 1000.0,
        "bbox_px": list(CANDIDATE_BOX),
        "position_base_m": [0.4, 0.1, 0.2],
        "confidence": 0.99,
        "clipped": False,
    }


class MeasurementSceneTests(unittest.TestCase):
    """The sample reading and the candidate record are built as the code reads them."""

    def test_a_square_sample_reads_its_own_sides(self):
        reading = sample_reading((44.0, 43.0), 43.5, 13.2)
        self.assertEqual(reading["footprint_m"], [0.044, 0.043])
        self.assertAlmostEqual(reading["height_m"], 0.0132)
        self.assertAlmostEqual(reading["footprint_diameter_m"], 0.0435)

    def test_a_candidate_keeps_the_detector_convention(self):
        record = candidate_record((44.5, 43.0), 13.2, 43.5)
        self.assertEqual(record["dimensions_m"], [0.0445, 0.043, 0.0132])
        self.assertEqual(record["footprint_m"], [0.0445, 0.043])
        self.assertFalse(record["clipped"])

    def test_the_sample_roi_matches_the_candidate_crop(self):
        # The appearance comparison needs the same picture in both crops: the
        # candidate box plus its 10 % margin, clamped at the image edge, is the
        # region the sample ROI describes.
        margin = max(2, round(0.1 * max(CANDIDATE_BOX[2], CANDIDATE_BOX[3])))
        left = max(0, CANDIDATE_BOX[0] - margin)
        top = max(0, CANDIDATE_BOX[1] - margin)
        right = min(SIDE, CANDIDATE_BOX[0] + CANDIDATE_BOX[2] + margin)
        bottom = min(IMAGE_HEIGHT, CANDIDATE_BOX[1] + CANDIDATE_BOX[3] + margin)
        self.assertEqual(SAMPLE_ROI[0], left / SIDE)
        self.assertEqual(SAMPLE_ROI[1], top / IMAGE_HEIGHT)
        self.assertEqual(SAMPLE_ROI[2], (right - left) / SIDE)
        self.assertEqual(SAMPLE_ROI[3], (bottom - top) / IMAGE_HEIGHT)


class MeasuredSizeTests(unittest.TestCase):
    """The band comes from the located samples, not from the typed numbers."""

    def setUp(self):
        SCRATCH.mkdir(parents=True, exist_ok=True)
        self.addCleanup(shutil.rmtree, SCRATCH, ignore_errors=True)

    def classify(
        self,
        readings,
        candidates,
        dimensions_mm=(40, 40, 13),
        tolerances_mm=(3, 3, 2),
        phase=0.0,
    ):
        """Classify the candidates against the located sample readings.

        The capture and one sample file are written first, because the
        classifier only asks the locator for a sample that has a depth bundle
        beside it.  ``readings`` are the locator answers; an empty list means
        the samples carry no depth and the typed numbers are the expectation.
        ``phase`` moves the picture both the capture and the samples show, so a
        group can be recognisably different from another one.
        """

        identifiers = [f"{index:032x}" for index in range(1, max(1, len(readings)) + 1)]
        bundle = SCRATCH / "capture" / "capture.rgbd"
        bundle.mkdir(parents=True, exist_ok=True)
        write_warped_image(bundle / "color.png", phase)
        write_bundle(bundle)
        for asset_id in identifiers:
            write_warped_image(bundle.parent / f"{asset_id}.png", phase)
            write_bundle(bundle.parent / f"{asset_id}.rgbd")
        profile = {
            "id": "taught-part",
            "dimensions_mm": list(dimensions_mm),
            "tolerances_mm": list(tolerances_mm),
            "samples": [
                {"asset_id": asset_id, "roi": list(SAMPLE_ROI)} for asset_id in identifiers
            ],
            "confidence_min": 0.7,
            "orientations": "flat",
        }
        asset = {"asset_id": "capture", "bundle": bundle, "capture": {"aligned": True}}
        if readings:
            with patch("robot_planner.physical.locate_part", side_effect=list(readings)) as located:
                classification = PhysicalMoveAll._classify_candidates(asset, candidates, profile)
            self.assertEqual(located.call_count, len(readings))
        else:
            classification = PhysicalMoveAll._classify_candidates(asset, candidates, profile)
        return classification

    def test_a_candidate_inside_the_sample_band_passes_whatever_the_typed_numbers_say(self):
        # One taught sample of 44 x 44 x 13 mm; the form still holds the typed
        # 40 x 40 x 13 with 3 / 3 / 2, which would reject this candidate.
        classification = self.classify(
            [sample_reading((44.0, 44.0), 44.0, 13.0)],
            [candidate_record((44.5, 43.0), 13.2, 43.5)],
            dimensions_mm=(40, 40, 13),
            tolerances_mm=(3, 3, 2),
        )
        self.assertEqual(classification["size_source"], "samples")
        self.assertEqual(len(classification["matches"]), 1)
        record = classification["candidates"][0]
        self.assertTrue(record["size_ok"])
        self.assertEqual(record["size_source"], "samples")
        self.assertEqual(record["size_group"], 0)
        self.assertEqual(record["expected_footprint_mm"], [44.0, 44.0])
        self.assertAlmostEqual(record["expected_height_mm"], 13.0, delta=0.001)
        self.assertEqual(record["size_band_footprint_mm"], [[37.4, 50.6], [37.4, 50.6]])
        self.assertEqual(record["size_band_height_mm"], [9.0, 17.0])

    def test_a_fragment_of_half_the_footprint_fails_the_band(self):
        classification = self.classify(
            [sample_reading((36.0, 36.0), 36.0, 15.0)],
            [candidate_record((18.0, 18.0), 15.0, 18.0)],
        )
        self.assertEqual(classification["matches"], [])
        self.assertEqual(classification["unmatched_count"], 1)
        record = classification["candidates"][0]
        self.assertFalse(record["rectangle_ok"])
        self.assertFalse(record["disc_ok"])
        self.assertFalse(record["height_ok"])
        self.assertIsNone(record["size_group"])
        self.assertEqual(record["size_source"], "samples")

    def test_an_object_half_again_as_large_fails_the_band(self):
        classification = self.classify(
            [sample_reading((36.0, 36.0), 36.0, 15.0)],
            [candidate_record((54.0, 54.0), 22.5, 54.0)],
        )
        self.assertEqual(classification["matches"], [])
        self.assertEqual(classification["unmatched_count"], 1)
        self.assertFalse(classification["candidates"][0]["size_ok"])

    def test_two_sample_groups_of_different_size_each_accept_their_own_kind(self):
        readings = [
            sample_reading((26.0, 26.0), 26.0, 9.0),
            sample_reading((46.0, 46.0), 46.0, 23.0),
        ]
        # Twenty millimetres apart is more than the grouping gap, so each
        # sample keeps its own reading instead of one median between them.
        self.assertGreater(46.0 - 26.0, SIZE_GROUP_GAP_MM)
        small = self.classify(readings, [candidate_record((26.5, 25.5), 9.2, 26.0)])
        self.assertEqual(len(small["matches"]), 1)
        large = self.classify(
            readings, [candidate_record((46.5, 45.5), 22.8, 46.0)], phase=0.37
        )
        self.assertEqual(len(large["matches"]), 1)
        self.assertEqual(len(large["size_groups"]), 2)
        between = self.classify(readings, [candidate_record((36.0, 36.0), 16.0, 36.0)])
        self.assertEqual(between["matches"], [])
        self.assertEqual(between["unmatched_count"], 1)

    def test_without_a_located_sample_the_typed_numbers_decide_as_before(self):
        # No sample depth bundle stands beside these samples, so the locator
        # finds nothing and the typed 60 x 60 x 20 with 2 / 2 / 2 is the only
        # expectation: the 45 mm candidate is refused.
        classification = self.classify(
            [],
            [candidate_record((45.0, 45.0), 18.0, 45.0)],
            dimensions_mm=(60, 60, 20),
            tolerances_mm=(2, 2, 2),
        )
        self.assertEqual(classification["size_source"], "typed")
        self.assertEqual(classification["matches"], [])
        self.assertEqual(classification["unmatched_count"], 1)
        record = classification["candidates"][0]
        self.assertEqual(record["size_source"], "typed")
        self.assertEqual(record["expected_footprint_mm"], [60.0, 60.0])
        self.assertEqual(record["size_band_footprint_mm"], [[58.0, 62.0], [58.0, 62.0]])
        self.assertEqual(record["size_band_height_mm"], [18.0, 22.0])

    def test_a_typed_candidate_inside_the_old_tolerance_still_matches(self):
        classification = self.classify(
            [],
            [candidate_record((40.0, 40.0), 15.0, 40.0)],
            dimensions_mm=(40, 40, 15),
            tolerances_mm=(3, 3, 3),
        )
        self.assertEqual(classification["size_source"], "typed")
        self.assertEqual(len(classification["matches"]), 1)

    def test_a_candidate_outside_the_band_is_never_scored(self):
        classification = self.classify(
            [sample_reading((44.0, 44.0), 44.0, 13.0)],
            [candidate_record((20.0, 20.0), 13.0, 20.0)],
        )
        record = classification["candidates"][0]
        self.assertIsNone(record["score"])
        self.assertIsNone(record["direct_score"])
        self.assertEqual(record["verdict"], "unmatched")

    def test_every_record_says_what_the_candidate_was_compared_with(self):
        classification = self.classify(
            [sample_reading((44.0, 44.0), 44.0, 13.0)],
            [candidate_record((44.5, 43.0), 13.2, 43.5)],
        )
        record = classification["candidates"][0]
        for field in (
            "expected_footprint_mm",
            "expected_height_mm",
            "size_band_footprint_mm",
            "size_band_disc_mm",
            "size_band_height_mm",
            "size_source",
            "size_group",
        ):
            self.assertIn(field, record)
        self.assertEqual(classification["size_groups"][0]["sample_count"], 1)
        self.assertIsNotNone(classification["references"][0]["height_m"])
        self.assertIsNotNone(classification["references"][0]["footprint_m"])


class BandConstantsTests(unittest.TestCase):
    """The numbers of the band, against the evidence they were chosen from."""

    def test_the_band_covers_the_measured_spread_and_rejects_the_rest(self):
        # The evidence: the caps measured a 31 to 40 mm footprint and a 12.4 to
        # 17.2 mm height against a 36 mm footprint and a 15 mm height.
        footprint_tolerance = max(SIZE_TOLERANCE_RELATIVE * 36.0, SIZE_FOOTPRINT_FLOOR_MM)
        self.assertLessEqual(36.0 - footprint_tolerance, 31.0)
        self.assertGreaterEqual(36.0 + footprint_tolerance, 40.0)
        # Half of 36 mm and 1.5 times 36 mm must both fail.
        self.assertGreater(36.0 - footprint_tolerance, 18.0)
        self.assertLess(36.0 + footprint_tolerance, 54.0)
        height_tolerance = max(SIZE_TOLERANCE_RELATIVE * 15.0, SIZE_HEIGHT_FLOOR_MM)
        self.assertLessEqual(15.0 - height_tolerance, 12.4)
        self.assertGreaterEqual(15.0 + height_tolerance, 17.2)

    def test_the_grouping_keeps_close_samples_together(self):
        groups = _sample_size_groups([
            {"footprint_mm": [36.0, 40.0], "disc_mm": 38.0, "height_mm": 13.0},
            {"footprint_mm": [37.0, 41.0], "disc_mm": 39.0, "height_mm": 14.0},
        ])
        self.assertEqual(len(groups), 1)
        self.assertEqual(groups[0]["sample_count"], 2)
        self.assertEqual(groups[0]["expected_footprint_mm"], [36.5, 40.5])
        self.assertAlmostEqual(groups[0]["expected_height_mm"], 13.5)

    def test_the_grouping_splits_a_swung_out_lever(self):
        groups = _sample_size_groups([
            {"footprint_mm": [42.0, 65.0], "disc_mm": 50.0, "height_mm": 13.0},
            {"footprint_mm": [63.0, 87.0], "disc_mm": 60.0, "height_mm": 14.0},
        ])
        self.assertEqual(len(groups), 2)
        self.assertEqual(groups[0]["expected_footprint_mm"], [42.0, 65.0])
        self.assertEqual(groups[1]["expected_footprint_mm"], [63.0, 87.0])


class RecordedSizeTests(unittest.TestCase):
    """The exported captures keep every match they had before the change."""

    # The candidate ids that were matches with the typed numbers; the card
    # requires that each of them stays a match.
    BASELINE = {
        "be897deac0d94ffe9c451af989d08deb": {
            "candidate-1", "candidate-2", "candidate-3", "candidate-5",
        },
        "15280a9d5f464174a84f8a518ee6f66b": {
            "candidate-1", "candidate-2", "candidate-3", "candidate-5",
        },
        "e8119e461e7f4b84bb639fe36addc2c9": set(),
        "d7a8edf8ff96406984304c1f3e343624": {"candidate-2"},
    }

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

    def classify(self, name):
        """Detection and classification of one capture, skipped when absent."""

        folder = RECORDINGS / name
        bundle = folder / f"{name}.rgbd"
        if not bundle.is_dir():
            self.skipTest(f"recorded capture {name} is absent")
        profile = json.loads((folder / "part_profile.json").read_text(encoding="utf-8"))
        cell = json.loads((folder / "cell_inspect_a.json").read_text(encoding="utf-8"))
        detection = detect_parts(
            bundle, {"camera_to_base": cell["camera_to_base"]}, cell["detection_region"]
        )
        # The live data directory keeps the depth of every camera sample next to
        # it.  This export holds no such bundles, so the capture bundle of the
        # same place stands in for them, exactly as the T-032 tests do.
        scratch = SCRATCH / name
        capture = scratch / f"{name}.rgbd"
        for file in ("color.png", "depth_raw.npy", "report.json"):
            self._link(bundle / file, capture / file)
        for sample in profile["samples"]:
            asset_id = sample["asset_id"]
            self._link(folder / f"sample-{asset_id}.png", scratch / f"{asset_id}.png")
            # The sample's own depth bundle when the export holds it, as the
            # live data directory does; otherwise the capture stands in.
            own = folder / f"sample-{asset_id}.rgbd"
            source = own if own.is_dir() else bundle
            for file in ("depth_raw.npy", "report.json"):
                self._link(source / file, scratch / f"{asset_id}.rgbd" / file)
        asset = {"asset_id": name, "bundle": capture, "capture": {"aligned": True}}
        return PhysicalMoveAll._classify_candidates(asset, detection["candidates"], profile)

    def test_every_previous_match_is_still_a_match(self):
        for name, expected in self.BASELINE.items():
            classification = self.classify(name)
            observed = {match["candidate_id"] for match in classification["matches"]}
            self.assertTrue(
                expected.issubset(observed),
                f"{name}: expected matches {sorted(expected)}, got {sorted(observed)}",
            )

    def test_the_samples_are_the_source_of_the_size(self):
        for name in self.BASELINE:
            classification = self.classify(name)
            self.assertEqual(classification["size_source"], "samples", name)
            self.assertTrue(classification["size_groups"], name)
            located = [entry for entry in classification["references"] if entry["located"]]
            self.assertTrue(located, name)
            for entry in located:
                self.assertIsNotNone(entry["height_m"], name)
                self.assertIsNotNone(entry["footprint_m"], name)
            for record in classification["candidates"]:
                self.assertEqual(record["size_source"], "samples", name)
                self.assertIsNotNone(record["expected_footprint_mm"], name)
                self.assertIsNotNone(record["expected_height_mm"], name)

    def test_the_caps_keep_their_previously_matched_parts(self):
        classification = self.classify("be897deac0d94ffe9c451af989d08deb")
        observed = {match["candidate_id"] for match in classification["matches"]}
        self.assertEqual(observed, self.BASELINE["be897deac0d94ffe9c451af989d08deb"])
        height_band = classification["size_groups"][0]["size_band_height_mm"]
        # The evidence measured 12.4 to 17.2 mm on the caps at 15 +/- 4 mm.
        self.assertLessEqual(height_band[0], 12.4)
        self.assertGreaterEqual(height_band[1], 17.2)

    def test_the_relay_holders_pass_the_size_of_their_own_samples(self):
        """Three holders on the plate, two taught samples with their own depth.

        Typed as 80 x 65 x 15 with 2 / 2 / 1 the size gate refused all three
        (audit, 2026-10-12). Measured on the samples, all three pass the size
        gate; the appearance comparison then decides.
        """

        name = "ed4807e278c441078bdf05adb9b52273"
        if not (RECORDINGS / name / f"{name}.rgbd").is_dir():
            self.skipTest(f"recorded capture {name} is absent")
        classification = self.classify(name)
        located = [entry for entry in classification["references"] if entry["located"]]
        self.assertEqual(len(located), 2)
        records = [record for record in classification["candidates"] if not record["clipped"]]
        self.assertEqual(len(records), 3)
        self.assertEqual([record["size_ok"] for record in records], [True, True, True])
        self.assertGreaterEqual(len(classification["matches"]), 2)

    def test_a_sample_roi_at_the_image_edge_is_located(self):
        bundle = (
            RECORDINGS
            / "ed4807e278c441078bdf05adb9b52273"
            / "sample-98c2670d714c49f5915b3fdb029fc71f.rgbd"
        )
        if not bundle.is_dir():
            self.skipTest("relay sample bundle is absent")
        # The padded support-plane window of this ROI reaches past the bottom of
        # the image. It used to be refused as an invalid region, which left the
        # user's second relay sample unlocated; the window is now cut at the
        # image border.
        located = locate_part(
            bundle,
            [0.52890625, 0.6060329861111111, 0.16718749999999993, 0.2944444444444444],
        )
        self.assertIsNotNone(located)
        self.assertGreater(located["footprint_m"][0], 0.07)


if __name__ == "__main__":
    unittest.main()
