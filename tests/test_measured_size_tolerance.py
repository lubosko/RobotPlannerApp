"""A measured size tolerance replaces the fixed band of the sample groups (T-051).

The profile may now carry ``size_tolerance_mm``: the operator measured real
parts and things that are not the part, and the tolerance from that measurement
is what the candidate is judged against.  The fixed relative rule stays for a
profile without the field, and the typed path (no sample with depth) never reads
it.  The synthetic scene and its helpers come from ``tests/test_size_from_samples``
so both tests measure the same way.
"""

from __future__ import annotations

import shutil
import unittest
from pathlib import Path
from unittest.mock import patch

from robot_planner.physical import (
    SIZE_FOOTPRINT_FLOOR_MM,
    SIZE_HEIGHT_FLOOR_MM,
    SIZE_TOLERANCE_RELATIVE,
    PhysicalMoveAll,
    _tolerance_band,
)
from tests.test_size_from_samples import (
    ROOT,
    SAMPLE_ROI,
    candidate_record,
    sample_reading,
    write_bundle,
    write_warped_image,
)

SCRATCH = ROOT / "tmp" / "test_measured_size_tolerance"


class MeasuredToleranceTests(unittest.TestCase):
    """The field the operator measured is the band the classifier uses."""

    def setUp(self):
        SCRATCH.mkdir(parents=True, exist_ok=True)
        self.addCleanup(shutil.rmtree, SCRATCH, ignore_errors=True)

    def classify(
        self,
        readings,
        candidates,
        size_tolerance=None,
        dimensions_mm=(40, 40, 13),
        tolerances_mm=(3, 3, 2),
        phase=0.0,
    ):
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
        if size_tolerance is not None:
            profile["size_tolerance_mm"] = dict(size_tolerance)
        asset = {"asset_id": "capture", "bundle": bundle, "capture": {"aligned": True}}
        if readings:
            with patch("robot_planner.physical.locate_part", side_effect=list(readings)):
                return PhysicalMoveAll._classify_candidates(asset, candidates, profile)
        return PhysicalMoveAll._classify_candidates(asset, candidates, profile)

    def test_a_four_millimetre_tolerance_accepts_a_candidate_three_millimetres_off(self):
        # The sample measured 44 x 44 x 13 mm.  The candidate is 3 mm wider and
        # looks exactly like the samples, so only the band can refuse it.
        measurement = sample_reading((44.0, 44.0), 44.0, 13.0)
        candidate = candidate_record((47.0, 47.0), 13.0, 47.0)
        wide = self.classify(
            [measurement], [candidate], size_tolerance={"footprint": 4.0, "height": 4.0}
        )
        self.assertEqual(len(wide["matches"]), 1)
        record = wide["candidates"][0]
        self.assertTrue(record["size_ok"])
        self.assertEqual(record["size_band_footprint_mm"], [[40.0, 48.0], [40.0, 48.0]])
        self.assertEqual(record["size_band_disc_mm"], [40.0, 48.0])
        self.assertEqual(record["size_band_height_mm"], [9.0, 17.0])

        narrow = self.classify(
            [measurement], [candidate], size_tolerance={"footprint": 2.0, "height": 4.0}
        )
        self.assertEqual(narrow["matches"], [])
        self.assertEqual(narrow["unmatched_count"], 1)
        self.assertEqual(
            narrow["candidates"][0]["size_band_footprint_mm"],
            [[42.0, 46.0], [42.0, 46.0]],
        )

    def test_the_height_tolerance_is_its_own_number(self):
        measurement = sample_reading((44.0, 44.0), 44.0, 13.0)
        candidate = candidate_record((44.0, 44.0), 16.0, 44.0)
        loose = self.classify(
            [measurement], [candidate], size_tolerance={"footprint": 2.0, "height": 4.0}
        )
        self.assertTrue(loose["candidates"][0]["size_ok"])
        tight = self.classify(
            [measurement], [candidate], size_tolerance={"footprint": 2.0, "height": 2.0}
        )
        self.assertFalse(tight["candidates"][0]["size_ok"])
        self.assertEqual(tight["candidates"][0]["size_band_height_mm"], [11.0, 15.0])

    def test_without_the_field_the_relative_rule_is_unchanged(self):
        expected_footprint = _tolerance_band(44.0, SIZE_FOOTPRINT_FLOOR_MM)
        expected_height = _tolerance_band(13.0, SIZE_HEIGHT_FLOOR_MM)
        classification = self.classify(
            [sample_reading((44.0, 44.0), 44.0, 13.0)],
            [candidate_record((47.0, 47.0), 13.0, 47.0)],
        )
        self.assertEqual(len(classification["matches"]), 1)
        record = classification["candidates"][0]
        self.assertEqual(
            record["size_band_footprint_mm"],
            [[expected_footprint[0], expected_footprint[1]]] * 2,
        )
        self.assertEqual(record["size_band_height_mm"], list(expected_height))
        # The relative share is what this test checks; it is wider than the
        # measured 2 mm band used above.
        self.assertGreater(SIZE_TOLERANCE_RELATIVE * 44.0, 2.0)

    def test_the_typed_path_ignores_the_field(self):
        # These samples carry no depth bundle, so the typed numbers decide.  A
        # measured field must not move that path.
        candidate = candidate_record((45.0, 45.0), 18.0, 45.0)
        without = self.classify(
            [], [candidate], dimensions_mm=(60, 60, 20), tolerances_mm=(2, 2, 2)
        )
        with_field = self.classify(
            [],
            [candidate],
            size_tolerance={"footprint": 20.0, "height": 20.0},
            dimensions_mm=(60, 60, 20),
            tolerances_mm=(2, 2, 2),
        )
        self.assertEqual(without["size_source"], "typed")
        self.assertEqual(with_field["size_source"], "typed")
        self.assertEqual(with_field["candidates"], without["candidates"])
        self.assertEqual(with_field["matches"], without["matches"])
        self.assertEqual(without["matches"], [])
        self.assertEqual(
            with_field["candidates"][0]["size_band_footprint_mm"],
            [[58.0, 62.0], [58.0, 62.0]],
        )


if __name__ == "__main__":
    unittest.main()
