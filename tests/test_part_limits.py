"""Limits from measurement: the pure rules that turn readings into limits (T-051).

The model is the Keyence IV4 "Limit Adjustment" (manual page 4-80, summarized in
``docs/KEYENCE_ANALYZA_IDENTIFIKACIA_DIELOV.md`` section 1): the operator shows
good parts and things that are not the part, and the threshold goes between the
two groups.  These tests use synthetic records only; they never touch a camera,
a recording or a robot.
"""

from __future__ import annotations

import unittest

from robot_planner.part_limits import limit_measures, suggest_limits
from robot_planner.physical import _sample_size_groups


def one_group(short_mm=40.0, long_mm=40.0, disc_mm=40.0, height_mm=10.0):
    """One taught reading, the shape ``_classify_candidates`` groups produce."""

    return _sample_size_groups(
        [
            {
                "footprint_mm": [short_mm, long_mm],
                "disc_mm": disc_mm,
                "height_mm": height_mm,
            }
        ]
    )


def record(short_mm, long_mm, disc_mm, height_mm, score, candidate_id="candidate-1"):
    """One classified candidate, in the units and keys the classifier writes."""

    return {
        "candidate_id": candidate_id,
        "footprint_mm": [short_mm, long_mm],
        "dimensions_mm": [long_mm, short_mm, height_mm],
        "footprint_diameter_mm": disc_mm,
        "score": score,
        "verdict": "match",
    }


CURRENT = {"footprint_mm": 6.6, "height_mm": 4.0, "score_min": 0.85}


class LimitMeasuresTests(unittest.TestCase):
    """One record becomes values and deviations from the nearest group."""

    def test_a_reading_reports_its_value_and_deviation(self):
        groups = one_group(44.0, 44.0, 44.0, 13.0)
        measures = limit_measures(record(44.5, 43.0, 43.5, 13.2, 0.93), groups)
        self.assertEqual(measures["group"], 0)
        self.assertEqual(measures["measures"]["footprint_short_mm"]["value"], 43.0)
        self.assertAlmostEqual(
            measures["measures"]["footprint_short_mm"]["deviation_mm"], 1.0
        )
        self.assertEqual(measures["measures"]["footprint_long_mm"]["value"], 44.5)
        self.assertAlmostEqual(
            measures["measures"]["footprint_long_mm"]["deviation_mm"], 0.5
        )
        self.assertAlmostEqual(measures["measures"]["disc_mm"]["deviation_mm"], 0.5)
        self.assertAlmostEqual(measures["measures"]["height_mm"]["deviation_mm"], 0.2)
        self.assertEqual(measures["measures"]["score"]["value"], 0.93)
        self.assertIsNone(measures["measures"]["score"]["deviation_mm"])

    def test_a_missing_reading_is_none(self):
        measures = limit_measures(
            {
                "candidate_id": "candidate-1",
                "footprint_mm": None,
                "dimensions_mm": None,
                "footprint_diameter_mm": None,
                "score": None,
            },
            one_group(),
        )
        self.assertIsNone(measures["group"])
        for measure in (
            "footprint_short_mm",
            "footprint_long_mm",
            "disc_mm",
            "height_mm",
            "score",
        ):
            self.assertIsNone(measures["measures"][measure]["value"], measure)

    def test_the_nearest_group_of_a_two_group_part_decides_the_deviation(self):
        # The relay was taught with its lever in and out: 85 x 64 and 85 x 79.
        # The footprint is stored short side first, so the groups are 64 x 85
        # and 79 x 85.
        groups = _sample_size_groups(
            [
                {"footprint_mm": [64.0, 85.0], "disc_mm": 74.0, "height_mm": 15.0},
                {"footprint_mm": [79.0, 85.0], "disc_mm": 82.0, "height_mm": 15.0},
            ]
        )
        self.assertEqual(len(groups), 2)
        self.assertEqual(groups[0]["expected_footprint_mm"], [64.0, 85.0])
        self.assertEqual(groups[1]["expected_footprint_mm"], [79.0, 85.0])

        near_short = limit_measures(record(64.5, 84.0, 74.0, 15.1, 0.9), groups)
        self.assertEqual(near_short["group"], 0)
        self.assertAlmostEqual(
            near_short["measures"]["footprint_short_mm"]["deviation_mm"], 0.5
        )
        self.assertAlmostEqual(
            near_short["measures"]["footprint_long_mm"]["deviation_mm"], 1.0
        )

        near_long = limit_measures(record(79.5, 85.5, 82.0, 15.1, 0.9), groups)
        self.assertEqual(near_long["group"], 1)
        self.assertAlmostEqual(
            near_long["measures"]["footprint_short_mm"]["deviation_mm"], 0.5
        )
        self.assertAlmostEqual(
            near_long["measures"]["footprint_long_mm"]["deviation_mm"], 0.5
        )


class SuggestLimitsTests(unittest.TestCase):
    """The midpoint rule and the reserves around it."""

    def measured(self, readings):
        groups = one_group()
        return [
            limit_measures(
                record(
                    short,
                    long_mm,
                    disc,
                    height,
                    score,
                    candidate_id=f"candidate-{index + 1}",
                ),
                groups,
            )
            for index, (short, long_mm, disc, height, score) in enumerate(readings)
        ]

    def suggest(self, readings, labels):
        return suggest_limits(self.measured(readings), labels, CURRENT)

    def test_the_midpoint_between_the_largest_part_and_the_smallest_not_part(self):
        suggestion = self.suggest(
            [
                (41.0, 41.0, 41.0, 10.0, 0.90),
                (42.0, 42.0, 42.0, 10.0, 0.95),
                (45.0, 45.0, 45.0, 10.0, 0.80),
            ],
            ["part", "part", "not_part"],
        )
        row = suggestion["measures"]["footprint_short_mm"]
        self.assertTrue(row["separable"])
        self.assertAlmostEqual(row["ok_max_mm"], 2.0)
        self.assertAlmostEqual(row["bad_min_mm"], 5.0)
        self.assertAlmostEqual(row["suggested_mm"], 3.5)
        self.assertEqual(suggestion["part_count"], 2)
        self.assertEqual(suggestion["not_part_count"], 1)
        # The other footprint readings of these records were exact, so the
        # footprint suggestion takes the largest of the three: 3.5 mm.
        self.assertAlmostEqual(suggestion["footprint"]["suggested_mm"], 3.5)
        # The height did not change between the examples, so the largest part
        # deviation is 0 and the smallest not-part deviation is also 0.
        self.assertFalse(suggestion["height"]["separable"])
        self.assertIsNone(suggestion["height"]["suggested_mm"])

    def test_without_a_not_part_the_reserve_is_at_least_one_millimetre(self):
        suggestion = self.suggest(
            [
                (41.0, 41.0, 41.0, 10.0, 0.90),
                (42.0, 42.0, 42.0, 10.0, 0.95),
            ],
            ["part", "part"],
        )
        row = suggestion["measures"]["footprint_short_mm"]
        self.assertTrue(row["separable"])
        self.assertAlmostEqual(row["suggested_mm"], 3.0)
        self.assertFalse(suggestion["enough_parts"])
        self.assertEqual(suggestion["part_count"], 2)

    def test_without_a_not_part_a_large_spread_gets_half_again_as_reserve(self):
        suggestion = self.suggest(
            [
                (41.0, 41.0, 41.0, 10.0, 0.90),
                (44.0, 44.0, 44.0, 10.0, 0.90),
            ],
            ["part", "part"],
        )
        # The largest part sits 4 mm from the expected size; half of that is
        # 2 mm, which beats the 1 mm floor and gives 6 mm.
        self.assertAlmostEqual(
            suggestion["measures"]["footprint_short_mm"]["suggested_mm"], 6.0
        )

    def test_an_overlap_gives_no_suggestion(self):
        suggestion = self.suggest(
            [
                (43.0, 43.0, 43.0, 10.0, 0.90),
                (42.0, 42.0, 42.0, 10.0, 0.95),
            ],
            ["part", "not_part"],
        )
        row = suggestion["measures"]["footprint_short_mm"]
        self.assertFalse(row["separable"])
        self.assertIsNone(row["suggested_mm"])
        self.assertIsNone(suggestion["footprint"]["suggested_mm"])

    def test_the_tolerance_never_falls_below_two_millimetres(self):
        suggestion = self.suggest(
            [
                (40.5, 40.5, 40.5, 10.0, 0.90),
                (40.8, 40.8, 40.8, 10.0, 0.95),
            ],
            ["part", "not_part"],
        )
        row = suggestion["measures"]["footprint_short_mm"]
        self.assertTrue(row["separable"])
        self.assertAlmostEqual(row["suggested_mm"], 2.0)
        # The operator sees what that widened band would accept.
        self.assertEqual(row["accepted_parts"], 1)
        self.assertEqual(row["accepted_not_parts"], 1)

    def test_the_score_is_clamped_to_the_profile_range(self):
        scores = self.suggest(
            [(40.0, 40.0, 40.0, 10.0, 0.52),],
            ["part"],
        )
        # 0.52 - 0.05 would be 0.47, which the profile cannot hold.
        self.assertEqual(scores["score"]["suggested"], 0.5)
        self.assertEqual(scores["score"]["accepted_parts"], 1)

        separated = self.suggest(
            [
                (40.0, 40.0, 40.0, 10.0, 0.90),
                (40.0, 40.0, 40.0, 10.0, 0.80),
            ],
            ["part", "not_part"],
        )
        self.assertEqual(separated["score"]["suggested"], 0.85)
        self.assertEqual(separated["score"]["accepted_parts"], 1)
        # The not-part at 0.80 is below the 0.85 threshold the parts set.
        self.assertEqual(separated["score"]["accepted_not_parts"], 0)

    def test_a_score_overlap_gives_no_threshold(self):
        suggestion = self.suggest(
            [
                (40.0, 40.0, 40.0, 10.0, 0.70),
                (40.0, 40.0, 40.0, 10.0, 0.75),
            ],
            ["part", "not_part"],
        )
        self.assertFalse(suggestion["score"]["separable"])
        self.assertIsNone(suggestion["score"]["suggested"])

    def test_enough_parts_needs_three_labelled_parts(self):
        two = self.suggest(
            [
                (40.0, 40.0, 40.0, 10.0, 0.9),
                (40.0, 40.0, 40.0, 10.0, 0.9),
                (40.0, 40.0, 40.0, 10.0, 0.9),
            ],
            ["part", "part", "not_part"],
        )
        self.assertFalse(two["enough_parts"])
        three = self.suggest(
            [
                (40.0, 40.0, 40.0, 10.0, 0.9),
                (40.0, 40.0, 40.0, 10.0, 0.9),
                (40.0, 40.0, 40.0, 10.0, 0.9),
            ],
            ["part", "part", "part"],
        )
        self.assertTrue(three["enough_parts"])

    def test_unlabelled_candidates_are_ignored(self):
        suggestion = self.suggest(
            [
                (41.0, 41.0, 41.0, 10.0, 0.90),
                (60.0, 60.0, 60.0, 30.0, 0.10),
            ],
            ["part", None],
        )
        self.assertEqual(suggestion["measured_count"], 2)
        self.assertEqual(suggestion["part_count"], 1)
        self.assertEqual(suggestion["not_part_count"], 0)
        self.assertEqual(suggestion["unlabelled_count"], 1)

    def test_the_result_is_plain_json(self):
        import json

        suggestion = self.suggest(
            [
                (41.0, 41.0, 41.0, 10.0, 0.90),
                (42.0, 42.0, 42.0, 10.0, 0.95),
                (45.0, 45.0, 45.0, 10.0, 0.80),
            ],
            ["part", "part", "not_part"],
        )
        json.dumps(suggestion, allow_nan=False)


if __name__ == "__main__":
    unittest.main()

