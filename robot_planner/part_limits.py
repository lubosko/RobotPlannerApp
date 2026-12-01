"""Limits from measurement, after the Keyence IV4 "Limit Adjustment" (T-051).

The IV4 manual (page 4-80) sets a threshold by showing the sensor good parts and
good-looking objects that are not the part: good parts score above X, the wrong
ones below Y, and the threshold goes between the two.  The card
``docs/KEYENCE_ANALYZA_IDENTIFIKACIA_DIELOV.md`` section 4, step 1, asks for the
same for the classic method: the operator labels measured candidates, this
module turns their measurements into a size tolerance and an appearance
threshold, and the operator saves the result as a new revision of the part
profile.

Everything here is a pure function over the records
``PhysicalMoveAll._classify_candidates`` already writes, so the numbers shown in
the dialog can be tested without a camera or a robot.
"""

from __future__ import annotations

import math

# The size readings a candidate record carries.  The footprint is one accepted
# band around the taught footprint, so short side, long side and the equivalent
# disc are combined into one tolerance; the height keeps its own.
FOOTPRINT_MEASURES = ("footprint_short_mm", "footprint_long_mm", "disc_mm")
SIZE_MEASURES = (*FOOTPRINT_MEASURES, "height_mm")
# A suggested tolerance never makes the band narrower than the camera can
# measure, whatever the labelled examples happen to show.
MIN_TOLERANCE_MM = 2.0
# Without a not-part example the tolerance adds this reserve to the largest
# deviation of a part: at least a millimetre, or half of the deviation itself.
NO_NOT_PART_FLOOR_MM = 1.0
NO_NOT_PART_SHARE = 0.5
# The appearance score is offered in the range the profile's ``confidence_min``
# accepts.  Without a not-part score the suggestion sits just below the lowest
# part, so an unlucky part is not rejected by its own teaching.
MIN_SCORE = 0.5
MAX_SCORE = 1.0
SCORE_RESERVE = 0.05
# Fewer labelled parts than this describe a single part badly; the numbers are
# still returned, but the dialog warns before they are saved.
MIN_PARTS_FOR_CONFIDENCE = 3


def _finite(value):
    """The value as a finite float, or None when the record has no reading."""

    if type(value) not in (int, float):
        return None
    value = float(value)
    return value if math.isfinite(value) else None


def _footprint_sides(record):
    """The measured footprint sides, short first, or None without a reading."""

    raw = record.get("footprint_mm")
    if isinstance(raw, (list, tuple)) and len(raw) == 2:
        sides = [_finite(value) for value in raw]
        if all(value is not None and value > 0 for value in sides):
            return sorted(sides)
    # The oriented footprint is absent on an older detection result; the axis
    # aligned extents are then the same reading the classifier fell back to.
    dimensions = record.get("dimensions_mm")
    if isinstance(dimensions, (list, tuple)) and len(dimensions) == 3:
        sides = [_finite(value) for value in dimensions[:2]]
        if all(value is not None and value > 0 for value in sides):
            return sorted(sides)
    return None


def _footprint_deviation(sides, disc_mm, group):
    """How far one reading sits from a group's expected footprint.

    The larger of the side deviations is used, so a candidate that matches one
    side of a group but not the other is not pulled to it; a candidate with only
    a disc reading is compared by the disc.
    """

    deviations = []
    expected = group.get("expected_footprint_mm")
    if sides is not None and isinstance(expected, (list, tuple)) and len(expected) == 2:
        expected_short = _finite(expected[0])
        expected_long = _finite(expected[1])
        if expected_short is not None and expected_long is not None:
            deviations.extend(
                (
                    abs(sides[0] - expected_short),
                    abs(sides[1] - expected_long),
                )
            )
    expected_disc = _finite(group.get("expected_footprint_disc_mm"))
    if disc_mm is not None and expected_disc is not None:
        deviations.append(abs(disc_mm - expected_disc))
    if not deviations:
        return None
    return max(deviations)


def _nearest_group(sides, disc_mm, groups):
    """Index of the group whose expected footprint is closest, or None."""

    best_index = None
    best_deviation = None
    for index, group in enumerate(groups or []):
        deviation = _footprint_deviation(sides, disc_mm, group)
        if deviation is None:
            continue
        if best_deviation is None or deviation < best_deviation:
            best_index, best_deviation = index, deviation
    return best_index


def _deviation(value, expected):
    if value is None or expected is None:
        return None
    return abs(value - expected)


def limit_measures(record, groups):
    """The measurements of one classified candidate and their deviations.

    ``record`` is one entry of ``_classify_candidates(...)["candidates"]``;
    ``groups`` is that call's ``size_groups``.  For every size reading the
    result carries the measured value and its absolute deviation from the
    expected value of the nearest group, the group being the one whose expected
    footprint is closest (the larger side deviation decides).  ``score`` has a
    value only.  A reading the record does not hold is None, including the
    deviation that cannot be computed from it.
    """

    sides = _footprint_sides(record)
    disc_mm = _finite(record.get("footprint_diameter_mm"))
    height_mm = None
    dimensions = record.get("dimensions_mm")
    if isinstance(dimensions, (list, tuple)) and len(dimensions) == 3:
        height_mm = _finite(dimensions[2])
    score = _finite(record.get("score"))
    group_index = _nearest_group(sides, disc_mm, groups)
    group = groups[group_index] if group_index is not None else {}
    expected_sides = group.get("expected_footprint_mm") or []
    measured = {
        "footprint_short_mm": sides[0] if sides is not None else None,
        "footprint_long_mm": sides[1] if sides is not None else None,
        "disc_mm": disc_mm,
        "height_mm": height_mm,
    }
    expected = {
        "footprint_short_mm": _finite(expected_sides[0]) if len(expected_sides) > 0 else None,
        "footprint_long_mm": _finite(expected_sides[1]) if len(expected_sides) > 1 else None,
        "disc_mm": _finite(group.get("expected_footprint_disc_mm")),
        "height_mm": _finite(group.get("expected_height_mm")),
    }
    measures = {}
    for measure in SIZE_MEASURES:
        value = measured[measure]
        deviation = _deviation(value, expected[measure])
        measures[measure] = {
            "value": round(value, 3) if value is not None else None,
            "deviation_mm": round(deviation, 3) if deviation is not None else None,
        }
    measures["score"] = {
        "value": round(score, 4) if score is not None else None,
        "deviation_mm": None,
    }
    return {
        "candidate_id": record.get("candidate_id"),
        "group": group_index,
        "measures": measures,
    }


def _size_values(measured, indices, measure):
    values = []
    for index in indices:
        deviation = measured[index]["measures"][measure]["deviation_mm"]
        if deviation is not None:
            values.append(float(deviation))
    return values


def _score_values(measured, indices):
    values = []
    for index in indices:
        value = measured[index]["measures"]["score"]["value"]
        if value is not None:
            values.append(float(value))
    return values


def _deviation_within(entry, measure, limit):
    if measure is None:
        # Footprint rule: the rectangle in both sides or the disc.
        measures = entry["measures"]
        short = measures["footprint_short_mm"]["deviation_mm"]
        long = measures["footprint_long_mm"]["deviation_mm"]
        disc = measures["disc_mm"]["deviation_mm"]
        rectangle = short is not None and long is not None and short <= limit and long <= limit
        return rectangle or (disc is not None and disc <= limit)
    deviation = entry["measures"][measure]["deviation_mm"]
    return deviation is not None and deviation <= limit


def _accepted(measured, indices, measure, limit):
    if limit is None:
        return None
    return sum(1 for index in indices if _deviation_within(measured[index], measure, limit))


def _size_suggestion(measured, part_indices, not_part_indices, measure, current_mm):
    """The suggestion for one size reading, from labelled examples only."""

    part_values = _size_values(measured, part_indices, measure)
    not_part_values = _size_values(measured, not_part_indices, measure)
    ok_max = max(part_values) if part_values else None
    bad_min = min(not_part_values) if not_part_values else None
    row = {
        "current_mm": current_mm,
        "ok_max_mm": round(ok_max, 3) if ok_max is not None else None,
        "bad_min_mm": round(bad_min, 3) if bad_min is not None else None,
        "suggested_mm": None,
        "separable": False,
        "accepted_parts": None,
        "accepted_not_parts": None,
        "measured_parts": len(part_values),
        "measured_not_parts": len(not_part_values),
    }
    if ok_max is None:
        return row
    if bad_min is not None and bad_min <= ok_max:
        # The labelled examples do not separate this reading, so there is no
        # threshold to suggest.  The operator sees both ends of the overlap.
        return row
    if bad_min is None:
        suggested = ok_max + max(NO_NOT_PART_FLOOR_MM, NO_NOT_PART_SHARE * ok_max)
    else:
        suggested = (ok_max + bad_min) / 2.0
    suggested = max(MIN_TOLERANCE_MM, suggested)
    row["suggested_mm"] = round(suggested, 3)
    row["separable"] = True
    row["accepted_parts"] = _accepted(measured, part_indices, measure, suggested)
    row["accepted_not_parts"] = _accepted(measured, not_part_indices, measure, suggested)
    return row


def _footprint_suggestion(measured, part_indices, not_part_indices, rows, current_mm):
    """One footprint tolerance for the short side, the long side and the disc."""

    suggested = [rows[measure]["suggested_mm"] for measure in FOOTPRINT_MEASURES]
    separable = all(row is not None for row in suggested)
    ok_max_parts = [rows[measure]["ok_max_mm"] for measure in FOOTPRINT_MEASURES]
    bad_min_parts = [rows[measure]["bad_min_mm"] for measure in FOOTPRINT_MEASURES]
    ok_max = [value for value in ok_max_parts if value is not None]
    bad_min = [value for value in bad_min_parts if value is not None]
    row = {
        "current_mm": current_mm,
        "ok_max_mm": round(max(ok_max), 3) if ok_max else None,
        "bad_min_mm": round(min(bad_min), 3) if bad_min else None,
        "suggested_mm": None,
        "separable": separable,
        "accepted_parts": None,
        "accepted_not_parts": None,
    }
    if not separable:
        return row
    limit = max(suggested)
    row["suggested_mm"] = round(limit, 3)
    row["accepted_parts"] = _accepted(measured, part_indices, None, limit)
    row["accepted_not_parts"] = _accepted(measured, not_part_indices, None, limit)
    return row


def _score_suggestion(measured, part_indices, not_part_indices, current):
    part_values = _score_values(measured, part_indices)
    not_part_values = _score_values(measured, not_part_indices)
    lowest_part = min(part_values) if part_values else None
    highest_not = max(not_part_values) if not_part_values else None
    row = {
        "current": current,
        "lowest_part": round(lowest_part, 4) if lowest_part is not None else None,
        "highest_not_part": round(highest_not, 4) if highest_not is not None else None,
        "suggested": None,
        "separable": False,
        "accepted_parts": None,
        "accepted_not_parts": None,
        "measured_parts": len(part_values),
        "measured_not_parts": len(not_part_values),
    }
    if lowest_part is None:
        return row
    if highest_not is not None and highest_not >= lowest_part:
        return row
    if highest_not is None:
        suggested = lowest_part - SCORE_RESERVE
    else:
        suggested = (lowest_part + highest_not) / 2.0
    suggested = min(MAX_SCORE, max(MIN_SCORE, suggested))
    suggested = round(suggested, 2)
    row["suggested"] = suggested
    row["separable"] = True
    row["accepted_parts"] = sum(1 for value in part_values if value >= suggested)
    row["accepted_not_parts"] = sum(1 for value in not_part_values if value >= suggested)
    return row


def _candidate_accepted(entry, footprint_mm, height_mm, score_min):
    measures = entry["measures"]
    if footprint_mm is None or height_mm is None or score_min is None:
        return False
    if not _deviation_within(entry, None, footprint_mm):
        return False
    height = measures["height_mm"]["deviation_mm"]
    if height is None or height > height_mm:
        return False
    score = measures["score"]["value"]
    return score is not None and score >= score_min


def suggest_limits(measured, labels, current):
    """The suggested bands and threshold from the labelled measurements.

    ``measured`` is the list returned by :func:`limit_measures` for the
    candidates of every capture, in the same order as ``labels``.  A label is
    ``"part"``, ``"not_part"``, or anything else for unlabelled, which is
    ignored.  ``current`` holds the values the profile uses now (``footprint_mm``,
    ``height_mm``, ``score_min``) so the result shows both sides of the change.

    For each size reading the suggestion is the midpoint between the largest
    deviation of a labelled part and the smallest deviation of a labelled
    not-part; without a not-part it adds a reserve above the largest part.  It
    never narrows below ``MIN_TOLERANCE_MM`` and is withdrawn when the labelled
    examples overlap.  The footprint tolerance is the largest of its three
    readings.  The score threshold is the midpoint between the lowest part score
    and the highest not-part score, or just below the lowest part when no
    not-part was scored, clamped to the range the profile accepts.
    """

    entries = list(measured)
    label_list = list(labels) if labels is not None else []
    labels_by_index = list(label_list[: len(entries)])
    part_indices = [index for index, label in enumerate(labels_by_index) if label == "part"]
    not_part_indices = [
        index for index, label in enumerate(labels_by_index) if label == "not_part"
    ]
    current = {
        "footprint_mm": _finite((current or {}).get("footprint_mm")),
        "height_mm": _finite((current or {}).get("height_mm")),
        "score_min": _finite((current or {}).get("score_min")),
    }
    rows = {
        "footprint_short_mm": _size_suggestion(
            entries,
            part_indices,
            not_part_indices,
            "footprint_short_mm",
            current["footprint_mm"],
        ),
        "footprint_long_mm": _size_suggestion(
            entries,
            part_indices,
            not_part_indices,
            "footprint_long_mm",
            current["footprint_mm"],
        ),
        "disc_mm": _size_suggestion(
            entries, part_indices, not_part_indices, "disc_mm", current["footprint_mm"]
        ),
        "height_mm": _size_suggestion(
            entries, part_indices, not_part_indices, "height_mm", current["height_mm"]
        ),
    }
    footprint = _footprint_suggestion(
        entries, part_indices, not_part_indices, rows, current["footprint_mm"]
    )
    height = rows["height_mm"]
    score = _score_suggestion(
        entries, part_indices, not_part_indices, current["score_min"]
    )
    accepted_parts = sum(
        1
        for index in part_indices
        if _candidate_accepted(
            entries[index],
            footprint["suggested_mm"],
            rows["height_mm"]["suggested_mm"],
            score["suggested"],
        )
    )
    accepted_not_parts = sum(
        1
        for index in not_part_indices
        if _candidate_accepted(
            entries[index],
            footprint["suggested_mm"],
            rows["height_mm"]["suggested_mm"],
            score["suggested"],
        )
    )
    return {
        "measured_count": len(entries),
        "part_count": len(part_indices),
        "not_part_count": len(not_part_indices),
        "unlabelled_count": len(entries) - len(part_indices) - len(not_part_indices),
        "enough_parts": len(part_indices) >= MIN_PARTS_FOR_CONFIDENCE,
        "current": current,
        "measures": rows,
        "footprint": footprint,
        "height": height,
        "score": score,
        "accepted": {
            "parts": accepted_parts,
            "not_parts": accepted_not_parts,
            "part_count": len(part_indices),
            "not_part_count": len(not_part_indices),
        },
        # What the dialog saves as the new profile fields; None asks the operator
        # to widen the examples or type the value.
        "suggested": {
            "footprint_mm": footprint["suggested_mm"],
            "height_mm": rows["height_mm"]["suggested_mm"],
            "score_min": score["suggested"],
        },
    }
