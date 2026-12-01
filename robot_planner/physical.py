"""Physical MoveAll orchestration over bounded controller skills."""

from __future__ import annotations

import threading
import json
import math
import time
from pathlib import Path
from statistics import median
from uuid import uuid4

from PIL import Image

from .robot_link import RobotLinkError, lower_pick_point, encode_pick_parameters, validate_skill_parameters
from .rgbd import (
    RgbdError,
    candidate_region,
    foreground_map,
    locate_part,
    sample_asset,
    verify_new_object,
)
from .vision import compare, compare_signatures, descriptor, polar_signature


# The accepted size band of a part is measured from its own taught samples
# (T-037), because the size the operator types is a hand-tuned number that a
# clear or dark part misses.  The band is a relative share of the median the
# samples measured, never narrower than a floor in millimetres: the same part
# read at two places of the plate and over two backgrounds differs by more than
# any pure percentage of it.  Evidence from the audit of 2026-10-10 to
# 2026-10-13: the clear round caps measured a 31 to 40 mm footprint and a 12.4
# to 17.2 mm height, which is what 36 +/- 6 mm and 15 +/- 4 mm cover.
SIZE_TOLERANCE_RELATIVE = 0.15
SIZE_FOOTPRINT_FLOOR_MM = 5.0
SIZE_HEIGHT_FLOOR_MM = 4.0
# Samples that differ by more than this are not the same reading of one shape:
# a part with a lever swung out, or a sample of the other side of a pallet,
# measures its own footprint.  Every group then keeps its own median and band,
# and a candidate passes when it fits any one of them.  It is the floor of the
# rule, so a large part whose groups differ by a share of their size still
# groups by ``SIZE_TOLERANCE_RELATIVE``.
SIZE_GROUP_GAP_MM = 12.0
# Below this the expectation would come from a fragment or noise rather than
# from a taught part, so the computed median is not trusted and the next
# reading is used; above it a merged double blob never becomes the expectation.
SIZE_EXPECTED_MIN_MM = 5.0
SIZE_EXPECTED_MAX_MM = 250.0


def _tolerance_band(expected_mm: float, floor_mm: float) -> tuple[float, float]:
    """The accepted range around one measured or typed expected size.

    The share is applied to the expected value and the floor keeps the band
    wide enough for the spread the evidence measured; the wider of the two
    wins, so a small part is not judged more tightly than the camera can
    measure and a large one is not judged more tightly than its own share.
    """

    tolerance = max(SIZE_TOLERANCE_RELATIVE * expected_mm, floor_mm)
    return expected_mm - tolerance, expected_mm + tolerance


def size_band_fields(group: dict) -> dict:
    """The expected size and the accepted band of one sample group.

    Both the candidate records and the run's result use this shape, so the
    audit of a refusal and the audit of a run read the same numbers.
    """

    return {
        "expected_footprint_mm": [
            round(value, 3) for value in group["expected_footprint_mm"]
        ],
        "expected_footprint_disc_mm": round(group["expected_footprint_disc_mm"], 3),
        "expected_height_mm": round(group["expected_height_mm"], 3),
        "size_band_footprint_mm": [
            [round(value, 3) for value in band] for band in group["rectangle_mm"]
        ],
        "size_band_disc_mm": [round(value, 3) for value in group["disc_mm"]],
        "size_band_height_mm": [
            round(value, 3) for value in group["height_band_mm"]
        ],
    }


def _sample_size_groups(measured: list[dict], size_tolerance_mm=None) -> list[dict]:
    """Expected size and accepted band from the located taught samples.

    ``measured`` holds one entry per located sample with the footprint sides in
    millimetres (short first, as a candidate records them), the equivalent disc
    diameter and the height above the plate.
    Samples whose footprint sides are within ``SIZE_GROUP_GAP_MM`` of each
    other belong to one group; each group is described by the median of its own
    readings, so samples of the same part taken from two sides, or with a lever
    swung out, do not dilute each other's median.  The result is ordered by
    size and the first entry is the median over everything located, which is
    what a record reports when no group decides.

    ``size_tolerance_mm`` is the profile's measured tolerance (T-051): when it
    is given, every band is ``expected +/- footprint`` and the height band is
    ``expected +/- height`` instead of the relative rule.  The operator chose
    those widths from measured parts and things that are not the part, so they
    replace the fixed rule rather than adjust it.
    """

    if not measured:
        return []
    tolerance = None
    if isinstance(size_tolerance_mm, dict):
        footprint_tolerance = size_tolerance_mm.get("footprint")
        height_tolerance = size_tolerance_mm.get("height")
        if (
            type(footprint_tolerance) in (int, float)
            and type(height_tolerance) in (int, float)
            and math.isfinite(float(footprint_tolerance))
            and math.isfinite(float(height_tolerance))
            and 0 < float(footprint_tolerance)
            and 0 < float(height_tolerance)
        ):
            tolerance = (float(footprint_tolerance), float(height_tolerance))
    ordered = sorted(measured, key=lambda entry: sum(entry["footprint_mm"]) / 2.0)
    clusters = []
    for entry in ordered:
        placed = False
        for cluster in clusters:
            best = cluster[-1]
            gap = max(
                abs(entry["footprint_mm"][0] - best["footprint_mm"][0]),
                abs(entry["footprint_mm"][1] - best["footprint_mm"][1]),
            )
            if gap <= SIZE_GROUP_GAP_MM:
                cluster.append(entry)
                placed = True
                break
        if not placed:
            clusters.append([entry])
    groups = []
    for entries in clusters:
        # The sides are kept short first, the order the candidate records use.
        short_mm = median(entry["footprint_mm"][0] for entry in entries)
        long_mm = median(entry["footprint_mm"][1] for entry in entries)
        disc_mm = median(entry["disc_mm"] for entry in entries)
        height_mm = median(entry["height_mm"] for entry in entries)
        if tolerance is not None:
            footprint_tolerance, height_tolerance = tolerance
            short_low, short_high = (
                short_mm - footprint_tolerance,
                short_mm + footprint_tolerance,
            )
            long_low, long_high = (
                long_mm - footprint_tolerance,
                long_mm + footprint_tolerance,
            )
            disc_low, disc_high = (
                disc_mm - footprint_tolerance,
                disc_mm + footprint_tolerance,
            )
            height_low, height_high = (
                height_mm - height_tolerance,
                height_mm + height_tolerance,
            )
        else:
            short_low, short_high = _tolerance_band(short_mm, SIZE_FOOTPRINT_FLOOR_MM)
            long_low, long_high = _tolerance_band(long_mm, SIZE_FOOTPRINT_FLOOR_MM)
            disc_low, disc_high = _tolerance_band(disc_mm, SIZE_FOOTPRINT_FLOOR_MM)
            height_low, height_high = _tolerance_band(height_mm, SIZE_HEIGHT_FLOOR_MM)
        groups.append({
            "sample_count": len(entries),
            "expected_footprint_mm": [short_mm, long_mm],
            "expected_footprint_disc_mm": disc_mm,
            "expected_height_mm": height_mm,
            "rectangle_mm": [[short_low, short_high], [long_low, long_high]],
            "disc_mm": [disc_low, disc_high],
            "height_band_mm": [height_low, height_high],
        })
    return groups


# How often one part is picked before the run stops (first try included).
PICK_ATTEMPTS = 3
# Parts picked from one capture lie at least this far apart (centre to centre,
# in the plate plane), so lifting one does not move the next before it is
# picked (app_improvement_v0.1, point 5.1, 2026-10-22).  Closer parts wait for
# the next capture.
BATCH_CLEARANCE_M = 0.06
# Production mode: how long the robot waits at inspect_a between looks at an
# empty plate, and the limits the operator may choose.
PRODUCTION_POLL_S = 5.0
PRODUCTION_POLL_LIMITS_S = (1.0, 120.0)


def part_yaw_base_deg(candidate, camera_to_base):
    """Direction of a part's long side about base +Z, in degrees, or None.

    The detector reports the direction in the image (``orientation_xyzw``, a
    turn about the camera's optical axis); the camera's x and y axes are
    turned into the base frame with ``camera_to_base`` and projected onto the
    plate plane.
    """

    if candidate.get("orientation_meaningful") is False:
        return None
    x, y, z, w = candidate.get("orientation_xyzw") or (0.0, 0.0, 0.0, 1.0)
    angle = 2.0 * math.atan2(z, w)
    rotation = [list(row[:3]) for row in camera_to_base[:3]]
    direction = (math.cos(angle), math.sin(angle), 0.0)
    base = [sum(rotation[row][col] * direction[col] for col in range(3)) for row in range(3)]
    if math.hypot(base[0], base[1]) < 1e-6:
        return None
    return math.degrees(math.atan2(base[1], base[0]))


def fold_half_turn(degrees):
    """An angle folded into (-90, 90]: a box turned by half a turn looks the same."""

    folded = (degrees + 90.0) % 180.0 - 90.0
    return 90.0 if folded == -90.0 else folded


class PhysicalRunError(RuntimeError):
    def __init__(self, code: str):
        super().__init__(code)
        self.code = code


# A part refused by the laser check is looked at again once from inspect_a;
# the second refusal in a row stops the run (docs/LASER_PICK_GUARD.md).
LASER_GUARD_ATTEMPTS = 2


class PhysicalMoveAll:
    """Run a fail-closed pick/drop loop without generating robot trajectories."""

    def __init__(self, sockets, capture, detect, event, gripper, pose_check=None, classify=None,
                 telemetry_snapshot=None, laser_analysis=None, pick_model_frame=None, close_look=None,
                 remains=None, batch_limit=None):
        self.sockets = sockets
        # Bin picking (T-114) only: its own "the picked part is still there"
        # rule, which also decides that a pick did not work, and at most
        # ``batch_limit`` parts per capture.  None keeps the rules below.
        self.remains = remains
        self.batch_limit = batch_limit
        # Which method decides that a depth candidate is the part: the classic
        # comparison with taught samples, or AI vision (ai_vision.py), chosen
        # per part by the server. Same arguments and result shape.
        self.classify = classify
        self.capture = capture
        self.detect = detect
        self.event = event
        self.gripper = gripper
        self.holding = False
        # Returns how far the robot stands from the cell profile, or None.
        self.pose_check = pose_check
        self.telemetry_snapshot = telemetry_snapshot
        self.laser_analysis = laser_analysis
        self.pick_model_frame = pick_model_frame
        # Where the part stands against the cup axis in a capture taken after
        # approach_pick (laser_service._laser_close_look).
        self.close_look = close_look
        self.stop_requested = threading.Event()
        self.pause_requested = threading.Event()
        # Production mode: finish after the part in hand, then go home.
        self.finish_requested = threading.Event()

    def stop(self):
        self.stop_requested.set()
        try:
            self.sockets.dispatch("stop", timeout=3)
        except RobotLinkError:
            pass

    def finish(self):
        self.finish_requested.set()

    def pause(self):
        self.pause_requested.set()

    def resume(self):
        self.pause_requested.clear()

    def run(
        self,
        run_id: str,
        object_profile: dict,
        manipulation: dict,
        cell: dict,
        target_count: int | str = "all",
        selected_position_base_m: list[float] | None = None,
        verify_transfer: bool = True,
        drop_points: list[dict] | None = None,
        speeds: dict | None = None,
        production: dict | None = None,
        drop_rotation: bool = False,
        laser_look: dict | None = None,
        laser_log: bool = False,
        laser_check: dict | None = None,
    ):
        from .laser_service import validate_run_options
        try:
            options = {"count": target_count, "mode": "production" if production else "once", "laser_log": laser_log}
            if laser_look is not None:
                options["laser_look"] = laser_look
            validate_run_options(options, verify_transfer)
        except Exception as error:
            raise PhysicalRunError(getattr(error, "code", "LASER_LOOK_INVALID")) from error
        if target_count != "all" and (type(target_count) is not int or target_count < 1):
            raise PhysicalRunError("PHYSICAL_TARGET_COUNT_INVALID")
        transferred = 0
        if speeds:
            # Before the first motion, so the run never uses speeds the
            # controller merely remembers.
            self._skill(run_id, "set_speeds", dict(speeds))
        previous_pick = None
        attempts = 0
        destination_before_asset = None
        if verify_transfer:
            self._skill(run_id, "inspect_b")
            destination_asset = self.capture("inspect_b_before")
            if destination_asset.get("capture", {}).get("aligned") is not True:
                raise PhysicalRunError("PHYSICAL_RGBD_NOT_ALIGNED")
            destination_before_asset = destination_asset
        previous_picks: list[list[float]] = []
        if laser_check and laser_check.get("mode") not in ("measure", "guard"):
            laser_check = None
        guard_refusals = 0
        # The laser stays off for the inspect_a pictures when it is on a relay.
        self._laser_output(run_id, laser_check, 0)
        while True:
            if target_count != "all" and transferred >= target_count:
                self._skill(run_id, "safe_home")
                return {"state": "completed", "transferred": transferred, "completion_reason": "TARGET_COUNT_REACHED", "unmatched_count": 0}
            self._boundary(run_id, transferred)
            if production and self.finish_requested.is_set():
                self._skill(run_id, "safe_home")
                return {"state": "completed", "transferred": transferred, "completion_reason": "PRODUCTION_FINISHED", "unmatched_count": 0}
            started = time.monotonic()
            self._skill(run_id, "inspect_a")
            arrived = time.monotonic()
            check = self.pose_check() if self.pose_check else None
            if check is not None and not check["within_tolerance"]:
                # The camera pose is computed from the profile's copy of this
                # pose; if the robot stands elsewhere every pick point is off.
                self.event("PhysicalInspectPoseChanged", {"run_id": run_id, **check})
                raise PhysicalRunError("INSPECT_POSE_CHANGED")
            source_asset = self.capture("inspect_a")
            captured = time.monotonic()
            light = source_asset.get("light_check")
            if light and not light["ok"] and light.get("stop_cycle", True):
                # The light differs from the stored reference: recognition
                # results are not trusted, so nothing is picked.
                self.event(
                    "PhysicalLightChanged",
                    {"run_id": run_id, "asset_id": source_asset["asset_id"], "light_check": light},
                )
                raise PhysicalRunError("LIGHT_CONDITIONS_CHANGED")
            source = self.detect(source_asset, cell["inspect_a"])
            if source.get("uncertain"):
                # One capture can be spoiled by depth noise. The scene has not
                # changed and nothing has moved, so one more look is safe; a
                # second uncertain capture stops the run.
                self.event(
                    "PhysicalDetectionRetried",
                    {
                        "run_id": run_id,
                        "asset_id": source_asset["asset_id"],
                        "unassigned_foreground_pixels": source.get("unassigned_foreground_pixels"),
                    },
                )
                source_asset = self.capture("inspect_a")
                source = self.detect(source_asset, cell["inspect_a"])
                if source.get("uncertain"):
                    if production:
                        # Nothing is on the cup between parts; a hand placing
                        # new parts makes the scene uncertain, so wait and look
                        # again instead of stopping the line.
                        if self._production_wait(run_id, production, "DETECTION_UNCERTAIN", transferred):
                            continue
                        self._skill(run_id, "safe_home")
                        return {"state": "completed", "transferred": transferred, "completion_reason": "PRODUCTION_FINISHED", "unmatched_count": 0}
                    raise PhysicalRunError("PHYSICAL_DETECTION_UNCERTAIN")
            detected = time.monotonic()
            self.event(
                "PhysicalSceneCaptured",
                {
                    "run_id": run_id,
                    "location": "A",
                    "asset_id": source_asset["asset_id"],
                    "candidate_count": len(source["candidates"]),
                },
            )
            if source["empty_confirmed"]:
                if production:
                    if self._production_wait(run_id, production, "SOURCE_EMPTY", transferred):
                        continue
                    self._skill(run_id, "safe_home")
                    return {"state": "completed", "transferred": transferred, "completion_reason": "PRODUCTION_FINISHED", "unmatched_count": 0}
                if target_count != "all" and transferred < target_count:
                    raise PhysicalRunError("PHYSICAL_TARGET_COUNT_UNMET")
                self._skill(run_id, "safe_home")
                return {"state": "completed", "transferred": transferred, "completion_reason": "SOURCE_EMPTY_CONFIRMED", "unmatched_count": 0}
            classify = self.classify or self._classify_candidates
            classification = classify(source_asset, source["candidates"], object_profile)
            matching = classification["matches"]
            classified = time.monotonic()
            self.event(
                "PhysicalCandidatesMatched",
                {
                    "run_id": run_id,
                    "asset_id": source_asset["asset_id"],
                    "candidate_count": len(source["candidates"]),
                    "matching_count": len(matching),
                    "uncertain_count": classification["uncertain_count"],
                    "unmatched_count": classification["unmatched_count"],
                    "clipped_count": classification.get("clipped_count", 0),
                    "object_id": object_profile["id"],
                    # Why each candidate did or did not match, so a part left
                    # on the plate can be explained from the audit alone.
                    "candidates": json.loads(
                        json.dumps(classification.get("candidates") or [], default=str)
                    ),
                },
            )
            # Where the time of one look goes (point 5.5 of the plan).
            self.event(
                "PhysicalCycleTiming",
                {
                    "run_id": run_id,
                    "asset_id": source_asset["asset_id"],
                    "inspect_a_ms": round((arrived - started) * 1000),
                    "capture_ms": round((captured - arrived) * 1000),
                    "detect_ms": round((detected - captured) * 1000),
                    "classify_ms": round((classified - detected) * 1000),
                    "arrival_to_plan_ms": round((classified - arrived) * 1000),
                    "camera_ms": (source_asset.get("capture") or {}).get("timing_ms"),
                },
            )
            if not matching:
                if production:
                    reason = "RECOGNITION_UNCERTAIN" if classification["uncertain_count"] else "NO_LEARNED_PART"
                    if self._production_wait(run_id, production, reason, transferred):
                        continue
                    self._skill(run_id, "safe_home")
                    return {"state": "completed", "transferred": transferred, "completion_reason": "PRODUCTION_FINISHED", "unmatched_count": classification["unmatched_count"]}
                if classification["uncertain_count"]:
                    raise PhysicalRunError("PHYSICAL_RECOGNITION_UNCERTAIN")
                if target_count != "all":
                    raise PhysicalRunError("PHYSICAL_TARGET_COUNT_UNMET")
                self._skill(run_id, "safe_home")
                return {"state": "completed", "transferred": transferred, "completion_reason": "LEARNED_PARTS_EXHAUSTED", "unmatched_count": classification["unmatched_count"]}
            if selected_position_base_m is not None and transferred == 0:
                matching = sorted(
                    matching,
                    key=lambda item: sum(
                        (item["position_base_m"][axis] - selected_position_base_m[axis]) ** 2
                        for axis in range(3)
                    ),
                )
                if not matching or sum(
                    (matching[0]["position_base_m"][axis] - selected_position_base_m[axis]) ** 2
                    for axis in range(3)
                ) > 0.02**2:
                    raise PhysicalRunError("PHYSICAL_PREVIEW_STALE")
            if laser_look is not None:
                candidate = matching[0]
                pick = self._plan_pick(run_id, candidate, object_profile, manipulation, classification, strict=True)
                return self._laser_look(run_id, candidate, pick, source_asset, laser_look)
            if verify_transfer:
                candidate = matching[0]
                pick = self._plan_pick(run_id, candidate, object_profile, manipulation, classification, strict=True)
                self._skill(run_id, "approach_pick", pick)
                pick_params = None
                if laser_check:
                    accepted, pick_params = self._laser_guard(run_id, candidate, pick, laser_check)
                    if not accepted:
                        guard_refusals += 1
                        if guard_refusals >= LASER_GUARD_ATTEMPTS:
                            raise PhysicalRunError("PHYSICAL_LASER_CHECK_FAILED")
                        # Back to inspect_a for a new look at the same part.
                        continue
                    guard_refusals = 0
                elif laser_log:
                    self._laser_log(run_id, candidate, "approach")
                self._skill(run_id, "pick", pick_params)
                self._skill(run_id, "retreat")
                if laser_log:
                    self._laser_log(run_id, candidate, "retreat")
                self._skill(run_id, "inspect_a")
                source_after_asset = self.capture("inspect_a_after_pick")
                source_after = self.detect(source_after_asset, cell["inspect_a"])
                if source_after.get("uncertain"):
                    raise PhysicalRunError("PHYSICAL_SOURCE_PICK_NOT_VERIFIED")
                if (self.remains or self._candidate_remains)(candidate, source_after["candidates"]):
                    raise PhysicalRunError("PHYSICAL_SOURCE_PICK_NOT_VERIFIED")
                self._skill(run_id, "move_above_b")
                self._skill(run_id, "drop")
                self._skill(run_id, "inspect_b")
                destination_asset = self.capture("inspect_b")
                destination_check = verify_new_object(
                    Path(destination_before_asset["bundle"]),
                    Path(destination_asset["bundle"]),
                    cell["inspect_b"]["detection_region"],
                )
                self.event("PhysicalDestinationChecked", {
                    "run_id": run_id,
                    "before_asset_id": destination_before_asset["asset_id"],
                    "after_asset_id": destination_asset["asset_id"],
                    **destination_check,
                })
                if not destination_check["verified"]:
                    raise PhysicalRunError("PHYSICAL_DESTINATION_NOT_VERIFIED")
                transferred += 1
                self.event(
                    "PhysicalPartTransferred",
                    {
                        "run_id": run_id,
                        "transfer_id": str(uuid4()),
                        "candidate_id": candidate["candidate_id"],
                        "source_asset_id": source_asset["asset_id"],
                        "source_after_asset_id": source_after_asset["asset_id"],
                        "destination_asset_id": destination_asset["asset_id"],
                        "verified": True,
                        "transferred": transferred,
                    },
                )
                destination_before_asset = destination_asset
                continue
            # Nothing checks that the part left the plate, so a part that is
            # still at the place of a previous pick means that pick did not
            # work: try the same part again, at most PICK_ATTEMPTS times in all
            # (the user's choice of 2026-10-15), then stop.
            if self.remains is not None:
                repeated = next(
                    (
                        item for item in matching
                        if any(self.remains({"position_base_m": old}, [item]) for old in previous_picks)
                    ),
                    None,
                )
            else:
                repeated = next(
                    (
                        item for item in matching
                        if any(math.dist(item["position_base_m"], old) < 0.005 for old in previous_picks)
                    ),
                    None,
                )
            if repeated is not None:
                transferred -= 1
                attempts += 1
                self.event(
                    "PhysicalPickNotEffective",
                    {"run_id": run_id, "position_base_m": list(repeated["position_base_m"]), "attempt": attempts},
                )
                if attempts >= PICK_ATTEMPTS:
                    raise PhysicalRunError("PHYSICAL_PICK_NOT_EFFECTIVE")
                batch = [repeated]
            else:
                attempts = 0
                limit = None if target_count == "all" else target_count - transferred
                if selected_position_base_m is not None and transferred == 0:
                    limit = 1
                if self.batch_limit is not None:
                    limit = self.batch_limit if limit is None else min(limit, self.batch_limit)
                batch = self._batch(matching, object_profile, limit)
            self.event(
                "PhysicalBatchPlanned",
                {
                    "run_id": run_id,
                    "asset_id": source_asset["asset_id"],
                    "batch_size": len(batch),
                    "candidate_ids": [item["candidate_id"] for item in batch],
                },
            )
            previous_picks = []
            for index, candidate in enumerate(batch):
                if index:
                    # Pause and stop act between parts, as between captures.
                    self._boundary(run_id, transferred)
                    if production and self.finish_requested.is_set():
                        break
                pick = self._plan_pick(run_id, candidate, object_profile, manipulation, classification, strict=index == 0)
                if pick is None:
                    continue
                position = list(candidate["position_base_m"])
                previous_picks.append(position)
                if index:
                    # The controller accepts approach_pick only right after
                    # inspect_a, whose orientation the pick keeps (refused with
                    # detail 3 on the cell, 2026-10-24); no new capture.
                    self._skill(run_id, "inspect_a")
                self._skill(run_id, "approach_pick", pick)
                pick_params = None
                if laser_check:
                    accepted, pick_params = self._laser_guard(run_id, candidate, pick, laser_check)
                    if not accepted:
                        guard_refusals += 1
                        if guard_refusals >= LASER_GUARD_ATTEMPTS:
                            raise PhysicalRunError("PHYSICAL_LASER_CHECK_FAILED")
                        # Not picked: the next capture must not count it as a
                        # pick that did not work.
                        previous_picks.pop()
                        break
                    guard_refusals = 0
                elif laser_log:
                    self._laser_log(run_id, candidate, "approach")
                self._skill(run_id, "pick", pick_params)
                self._skill(run_id, "retreat")
                if laser_log:
                    self._laser_log(run_id, candidate, "retreat")
                self._skill(run_id, "move_above_b")
                # One release point per part in order; after the last one the
                # first is used again (the user's choice of 2026-10-09).
                drop_point = drop_points[transferred % len(drop_points)] if drop_points else None
                drop_params = self._drop_parameters(run_id, drop_point, candidate, cell, drop_rotation)
                self._skill(run_id, "drop", drop_params)
                transferred += 1
                self.event(
                    "PhysicalPartTransferred",
                    {
                        "run_id": run_id,
                        "transfer_id": str(uuid4()),
                        "candidate_id": candidate["candidate_id"],
                        "source_asset_id": source_asset["asset_id"],
                        "position_base_m": position,
                        "match_score": candidate.get("match_score"),
                        "drop_point": drop_params,
                        "verified": False,
                        "transferred": transferred,
                    },
                )
                if target_count != "all" and transferred >= target_count:
                    break

    def _laser_output(self, run_id, check, value):
        """Switch the laser relay when one is configured and the program offers io_set."""
        if check and check.get("output_port") and "io_set_v1" in (check.get("features") or ()):
            self._skill(run_id, "io_set", {"port": int(check["output_port"]), "value": int(value)})

    def _laser_guard(self, run_id, candidate, pick, check):
        """The close look after approach_pick: (accepted, parameters for pick).

        ``measure`` only records; ``guard`` refuses the descent when the part
        stands farther from the cup axis than ``max_offset_mm`` or the height
        under the axis differs from the plan by more than ``max_height_mm``, or
        when the look itself fails.  With ``pick_correction_v1`` an accepted
        guard sends the pick point shifted onto the part.
        """
        mode = check["mode"]
        payload = {"run_id": run_id, "candidate_id": candidate["candidate_id"], "mode": mode,
                   "max_offset_mm": check["max_offset_mm"], "max_height_mm": check["max_height_mm"]}
        result = None
        self._laser_output(run_id, check, 1)
        try:
            asset = self.capture("laser_check")
            payload["asset_id"] = asset["asset_id"]
            if self.telemetry_snapshot is None or self.close_look is None:
                raise PhysicalRunError("CONTROLLER_TELEMETRY_REQUIRED")
            pose = self.telemetry_snapshot()
            result = self.close_look(asset, pose, candidate)
        except PhysicalRunError as error:
            payload["error"] = error.code
        except Exception as error:
            payload["error"] = getattr(error, "code", type(error).__name__)
        finally:
            self._laser_output(run_id, check, 0)
        reasons = []
        if not result or not result.get("part_found"):
            reasons.append(payload.get("error") or "LASER_PART_NOT_FOUND")
        elif math.hypot(*result["offset_mm"]) > check["max_offset_mm"]:
            reasons.append("LASER_OFFSET_TOO_LARGE")
        if result and result.get("height_diff_mm") is not None and abs(result["height_diff_mm"]) > check["max_height_mm"]:
            reasons.append("LASER_HEIGHT_MISMATCH")
        refused = mode == "guard" and bool(reasons)
        params = None
        if mode == "guard" and not refused and "pick_correction_v1" in (check.get("features") or ()):
            dx, dy = result["offset_mm"]
            position = list(pick["position_base_m"])
            # Controller (X, Y) = model (y, -x): move the cup onto the part.
            params = {"position_base_m": [position[0] - dy / 1000, position[1] + dx / 1000, position[2]]}
        payload.update(result=dict(result or {}), reasons=reasons,
                       verdict="refused" if refused else ("ok" if not reasons else "logged"),
                       corrected_position_base_m=(params or {}).get("position_base_m"))
        self.event("PhysicalLaserCheck", payload)
        return not refused, params

    def _laser_evidence(self, location):
        asset = self.capture(location)
        if self.telemetry_snapshot is None or self.laser_analysis is None:
            raise PhysicalRunError("CONTROLLER_TELEMETRY_REQUIRED")
        pose = self.telemetry_snapshot()
        return asset, pose, self.laser_analysis(asset, pose)

    def _laser_log(self, run_id, candidate, stage):
        payload = {"run_id": run_id, "candidate_id": candidate["candidate_id"], "stage": stage}
        try:
            asset = self.capture(f"laser_log_{stage}")
            payload["asset_id"] = asset["asset_id"]
            pose = self.telemetry_snapshot()
            payload["telemetry"] = pose
            payload["analysis"] = self.laser_analysis(asset, pose)
        except Exception as error:
            payload["error"] = getattr(error, "code", type(error).__name__)
        self.event("PhysicalLaserLog", payload)

    def _laser_look(self, run_id, candidate, pick, source_asset, look):
        dx, dy = look["offset_mm"]
        shifted = dict(pick)
        position = list(pick["position_base_m"])
        shifted["position_base_m"] = [position[0] - dy / 1000, position[1] + dx / 1000, position[2]]
        # Apply the same controller bounds before requesting the approach.
        try:
            validate_skill_parameters("approach_pick", shifted)
            encode_pick_parameters(shifted, self.pick_model_frame)
        except RobotLinkError as error:
            raise PhysicalRunError(error.code) from error
        self._skill(run_id, "approach_pick", shifted)
        payload = {"run_id": run_id, "candidate_id": candidate["candidate_id"],
                   "position_base_m": position, "top_z_m": candidate["position_base_m"][2],
                   "offset_mm": look["offset_mm"], "shifted_position_base_m": shifted["position_base_m"],
                   "source_asset_id": source_asset["asset_id"]}
        try:
            asset = self.capture("laser_look")
            payload["look_asset_id"] = asset["asset_id"]
            if self.telemetry_snapshot is None or self.laser_analysis is None:
                raise PhysicalRunError("CONTROLLER_TELEMETRY_REQUIRED")
            pose = self.telemetry_snapshot()
            payload.update(telemetry=pose, positions=pose.get("positions"), tcp=pose.get("tcp"),
                           camera_to_base=pose["camera_to_base"])
            payload["analysis"] = self.laser_analysis(asset, pose)
        except Exception as error:
            payload["error"] = getattr(error, "code", type(error).__name__)
            raise PhysicalRunError(payload["error"]) from error
        finally:
            self.event("PhysicalLaserLook", payload)
            # Only reached after a completed approach. A failed/unknown motion
            # is never followed by an automatic recovery or retry.
            self._skill(run_id, "inspect_a")
            self._skill(run_id, "safe_home")
        return {"state": "completed", "transferred": 0, "completion_reason": "LASER_LOOK_DONE", "unmatched_count": 0}

    def _plan_pick(self, run_id, candidate, object_profile, manipulation, classification, strict):
        """The pick of one candidate, or None for a later part of a batch that cannot be taken.

        ``strict`` keeps the refusals of the first part of a capture as before;
        a later part that fails the same checks waits for the next capture.
        """

        if candidate["confidence"] < object_profile["confidence_min"]:
            if strict:
                raise PhysicalRunError("PHYSICAL_DETECTION_UNCERTAIN")
            return None
        cup_diameter_mm = float(self.gripper.get("vacuum_cup_diameter_mm") or 0)
        if cup_diameter_mm and min(candidate["dimensions_m"][:2]) * 1000 < cup_diameter_mm:
            if strict:
                raise PhysicalRunError("PHYSICAL_VACUUM_FOOTPRINT_TOO_SMALL")
            return None
        pick = {
            "position_base_m": candidate["position_base_m"],
            "orientation_xyzw": manipulation["orientation_xyzw"],
            "approach_m": manipulation["approach_m"],
            "grasp_offset_m": manipulation["grasp_m"],
            "candidate_id": candidate["candidate_id"],
        }
        depth_m = float(self.gripper.get("pick_depth_mm", 3.0)) / 1000.0
        top_z = float(pick["position_base_m"][2])
        pick = lower_pick_point(pick, depth_m)
        self.event(
            "PhysicalPickPlanned",
            {
                "run_id": run_id,
                "candidate_id": candidate["candidate_id"],
                "position_base_m": list(pick["position_base_m"]),
                "top_z_m": round(top_z, 6),
                "requested_z_m": round(top_z - depth_m, 6),
                "pick_z_m": round(float(pick["position_base_m"][2]), 6),
                "floor_applied": float(pick["position_base_m"][2]) > top_z - depth_m + 1e-9,
                "method": classification.get("method", "classic"),
            },
        )
        return pick

    @staticmethod
    def _batch(matching, object_profile, limit=None):
        """Parts of one capture that can be picked one after another.

        Greedy in the matcher's order: a part is added when its centre is at
        least BATCH_CLEARANCE_M from every part already chosen, in the plate
        plane.  The first part is always chosen.
        """

        chosen = []
        for item in matching:
            if limit is not None and len(chosen) >= limit:
                break
            position = item["position_base_m"]
            if all(
                math.dist(position[:2], other["position_base_m"][:2]) >= BATCH_CLEARANCE_M
                for other in chosen
            ):
                chosen.append(item)
        return chosen

    def _production_wait(self, run_id, production, reason, transferred):
        """Wait at inspect_a for new parts; False when the operator asked to finish."""

        poll_s = float(production.get("poll_s", PRODUCTION_POLL_S))
        self.event(
            "PhysicalProductionWaiting",
            {"run_id": run_id, "reason": reason, "poll_s": poll_s, "transferred": transferred},
        )
        deadline = time.monotonic() + poll_s
        while time.monotonic() < deadline:
            if self.stop_requested.wait(0.1):
                raise PhysicalRunError("STOP_REQUESTED")
            if self.finish_requested.is_set():
                return False
        self._boundary(run_id, transferred)
        return not self.finish_requested.is_set()

    def _drop_parameters(self, run_id, drop_point, candidate, cell, drop_rotation):
        """The release point sent with ``drop``, with the part's turn when asked for.

        ``drop_point`` may carry ``yaw_deg``: where the long side of the part
        should point, about base +Z.  The turn is that minus the part's measured
        direction, folded into (-90, 90] because a box looks the same turned by
        half a turn.  A part without a meaningful direction is not turned.
        """

        if not drop_point:
            return None
        params = {
            "position_base_m": list(drop_point["position_base_m"]),
            "approach_m": drop_point["approach_m"],
        }
        target = drop_point.get("yaw_deg")
        if target is None:
            return params
        part_yaw = part_yaw_base_deg(candidate, cell["inspect_a"]["camera_to_base"])
        if part_yaw is None:
            self.event(
                "PhysicalDropRotationSkipped",
                {"run_id": run_id, "candidate_id": candidate["candidate_id"], "reason": "NO_PART_DIRECTION"},
            )
            return params
        rotation = fold_half_turn(float(target) - part_yaw)
        if not drop_rotation:
            self.event(
                "PhysicalDropRotationSkipped",
                {
                    "run_id": run_id,
                    "candidate_id": candidate["candidate_id"],
                    "reason": "CONTROLLER_PROGRAM_WITHOUT_DROP_YAW",
                    "rotation_deg": round(rotation, 2),
                },
            )
            return params
        params["rotation_deg"] = round(rotation, 2)
        self.event(
            "PhysicalDropRotationPlanned",
            {
                "run_id": run_id,
                "candidate_id": candidate["candidate_id"],
                "part_yaw_deg": round(part_yaw, 2),
                "target_yaw_deg": float(target),
                "rotation_deg": params["rotation_deg"],
            },
        )
        return params

    @staticmethod
    def _classify_candidates(source_asset, candidates, object_profile):
        expected = object_profile["dimensions_mm"]
        tolerance = object_profile["tolerances_mm"]
        samples = object_profile.get("samples") or []
        if len(expected) != 3 or len(tolerance) != 3 or not samples:
            raise PhysicalRunError("PHYSICAL_OBJECT_PROFILE_INVALID")
        if source_asset.get("capture", {}).get("aligned") is not True:
            raise PhysicalRunError("PHYSICAL_RGBD_NOT_ALIGNED")
        bundle = Path(source_asset["bundle"])
        color_path = bundle / "color.png"
        # A learned sample that was captured with the camera has its own depth
        # bundle next to it.  The part is then located inside the hand-drawn ROI
        # with the detector's own segmentation and cropped with the same margin
        # rule as a live candidate, so both crops hold the part at the same
        # relative size.  Without depth the hand-drawn ROI stays the reference.
        reference_descriptors = []
        reference_signatures = []
        references_used = []
        # What the located samples measured, in the units and through the same
        # code path a live candidate is measured with.  Empty means no sample
        # could be located by depth, and only then do the typed numbers decide.
        sample_size = {"sides": [], "discs": [], "heights": []}
        try:
            with Image.open(color_path) as image:
                image_size = image.size
            for sample in samples:
                asset_id = sample["asset_id"]
                if (
                    not isinstance(asset_id, str)
                    or len(asset_id) != 32
                    or any(char not in "0123456789abcdef" for char in asset_id)
                ):
                    raise PhysicalRunError("PHYSICAL_LEARNED_SAMPLE_UNAVAILABLE")
                sample_path = sample_asset(bundle.parent, asset_id, ".png")
                if sample_path is None:
                    raise PhysicalRunError("PHYSICAL_LEARNED_SAMPLE_UNAVAILABLE")
                roi = list(sample["roi"])
                sample_bundle = sample_asset(bundle.parent, asset_id, ".rgbd")
                located = None
                if sample_bundle is not None:
                    try:
                        located = locate_part(sample_bundle, roi)
                    except (RgbdError, OSError, ValueError, KeyError, TypeError):
                        located = None
                    if located is not None:
                        # A measured sample is a second opinion on the size of
                        # the part, so it counts even when its crop is too small
                        # for a signature and the hand-drawn ROI stays the
                        # reference below.
                        footprint_mm = sorted(
                            1000.0 * float(value) for value in located["footprint_m"]
                        )
                        disc_mm = 1000.0 * float(located["footprint_diameter_m"])
                        height_mm = 1000.0 * float(located["height_m"])
                        if (
                            all(
                                math.isfinite(value) and value > SIZE_EXPECTED_MIN_MM
                                for value in footprint_mm
                            )
                            and math.isfinite(disc_mm)
                            and SIZE_EXPECTED_MIN_MM < disc_mm < SIZE_EXPECTED_MAX_MM
                            and math.isfinite(height_mm)
                            and 0.0 < height_mm < SIZE_EXPECTED_MAX_MM
                        ):
                            sample_size["sides"].append(footprint_mm)
                            sample_size["discs"].append(disc_mm)
                            sample_size["heights"].append(height_mm)
                        try:
                            signature = polar_signature(sample_path, located["roi"], located["mask"])
                        except ValueError:
                            # The located crop is below the smallest size a
                            # signature accepts: keep the hand-drawn ROI.
                            signature = None
                        if signature is not None:
                            roi = located["roi"]
                            reference_signatures.append(signature)
                reference_descriptors.append(descriptor(sample_path, roi))
                references_used.append({
                    "asset_id": asset_id,
                    "depth_bundle": sample_bundle is not None,
                    "located": located is not None,
                    "roi": [round(value, 6) for value in roi],
                    "bbox_px": located["bbox_px"] if located else None,
                    "footprint_m": (
                        [round(value, 6) for value in located["footprint_m"]]
                        if located
                        else None
                    ),
                    "footprint_diameter_m": located["footprint_diameter_m"] if located else None,
                    "height_m": located["height_m"] if located else None,
                })
        except (OSError, KeyError, TypeError, ValueError) as error:
            raise PhysicalRunError("PHYSICAL_LEARNED_SAMPLE_UNAVAILABLE") from error
        if not any(max(abs(value) for value in reference) >= 0.1 for reference in reference_descriptors):
            raise PhysicalRunError("PHYSICAL_LEARNED_SAMPLE_UNUSABLE")
        # The candidate crops use the depth foreground so the comparison can
        # ignore plate and shadow pixels; without depth the crop stays as it is.
        foreground = None
        try:
            region = candidate_region(candidates, image_size)
            if region is not None:
                mapping = foreground_map(bundle, region)
                mask = mapping["foreground"]
                if 0 < int(mask.sum()) < 0.7 * mask.size:
                    foreground = mapping
        except (RgbdError, OSError, ValueError, KeyError, TypeError):
            foreground = None
        matches = []
        details = []
        uncertain_count = 0
        unmatched_count = 0
        clipped_count = 0
        # The expected size is measured from the taught samples whenever the
        # camera located at least one of them by depth; the typed numbers are
        # the fallback for a profile whose samples have no depth bundle, and
        # then they are read exactly as before.
        size_source = "samples" if sample_size["sides"] else "typed"
        if size_source == "samples":
            size_groups = _sample_size_groups(
                [
                    {"footprint_mm": sides, "disc_mm": disc, "height_mm": height}
                    for sides, disc, height in zip(
                        sample_size["sides"], sample_size["discs"], sample_size["heights"]
                    )
                ],
                object_profile.get("size_tolerance_mm"),
            )
        else:
            expected_xy = sorted(
                zip((float(value) for value in expected[:2]), (float(value) for value in tolerance[:2])),
                key=lambda pair: pair[0],
            )
            disc_expected = sum(pair[0] for pair in expected_xy) / 2.0
            disc_tolerance = min(pair[1] for pair in expected_xy)
            size_groups = [{
                "sample_count": 0,
                "expected_footprint_mm": [expected_xy[0][0], expected_xy[1][0]],
                "expected_footprint_disc_mm": disc_expected,
                "expected_height_mm": float(expected[2]),
                "rectangle_mm": [
                    [expected_xy[0][0] - expected_xy[0][1], expected_xy[0][0] + expected_xy[0][1]],
                    [expected_xy[1][0] - expected_xy[1][1], expected_xy[1][0] + expected_xy[1][1]],
                ],
                "disc_mm": [disc_expected - disc_tolerance, disc_expected + disc_tolerance],
                "height_band_mm": [
                    float(expected[2]) - float(tolerance[2]),
                    float(expected[2]) + float(tolerance[2]),
                ],
            }]
        # The candidate is compared with every group of located samples and
        # passes when it fits the band of any one of them: the part may have
        # been taught from two sides, or with a lever swung out, and each
        # reading then describes its own shape instead of one wide band that
        # would also accept a fragment.  With the typed numbers there is
        # exactly one group, so the test is the one used before.  A record
        # starts with the first group's numbers and is rewritten with the group
        # that decided, so the audit shows the band the candidate was really
        # measured against.
        for candidate in candidates:
            record = {
                "candidate_id": candidate.get("candidate_id"),
                "bbox_px": candidate.get("bbox_px"),
                "clipped": bool(candidate.get("clipped")),
                "dimensions_mm": None,
                "footprint_mm": None,
                "footprint_diameter_mm": None,
                "detection_confidence": candidate.get("confidence"),
                # What the candidate was compared with, and whether the
                # comparison came from the taught samples or from the typed
                # numbers, so the audit explains a pass or a failure.
                "size_source": size_source,
                "size_group": None,
                **size_band_fields(size_groups[0]),
                "rectangle_ok": None,
                "disc_ok": None,
                "height_ok": None,
                "size_ok": None,
                "direct_score": None,
                "polar_score": None,
                "score": None,
                "verdict": None,
            }
            details.append(record)
            if candidate.get("clipped"):
                # A part cut by the edge of the detection region has the size of
                # the visible piece, so it is never treated as a learned part.
                clipped_count += 1
                record["verdict"] = "clipped"
                continue
            dimensions = candidate.get("dimensions_m")
            if not isinstance(dimensions, list) or len(dimensions) != 3:
                uncertain_count += 1
                record["verdict"] = "uncertain"
                continue
            try:
                observed = [1000.0 * float(value) for value in dimensions]
            except (TypeError, ValueError):
                uncertain_count += 1
                record["verdict"] = "uncertain"
                continue
            if not all(math.isfinite(value) and value > 0 for value in observed):
                uncertain_count += 1
                record["verdict"] = "uncertain"
                continue
            record["dimensions_mm"] = [round(value, 3) for value in observed]
            # The oriented footprint of T-032 is the rectangle the part really
            # is, so a rectangular part lying at an angle is measured by its own
            # sides and not by the larger axis aligned box. It is used for the
            # rectangle test whenever the detector reports it; without it the
            # axis aligned extents stay the reading, exactly as before.
            footprint = candidate.get("footprint_m")
            observed_xy = sorted(observed[:2])
            if isinstance(footprint, (list, tuple)) and len(footprint) == 2:
                try:
                    sides = [1000.0 * float(value) for value in footprint]
                except (TypeError, ValueError):
                    sides = []
                if len(sides) == 2 and all(
                    math.isfinite(value) and value > 0 for value in sides
                ):
                    record["footprint_mm"] = [round(value, 3) for value in sorted(sides)]
                    observed_xy = sorted(sides)
            # A transparent round part comes out of the depth mask slightly
            # oval, so its filled silhouette is offered as a second, circular
            # reading of the same size: the disc with the same area.
            disc_mm = None
            disc_diameter = candidate.get("footprint_diameter_m")
            if isinstance(disc_diameter, (int, float)) and math.isfinite(disc_diameter):
                disc_mm = 1000.0 * float(disc_diameter)
                record["footprint_diameter_mm"] = round(disc_mm, 3)
            # The candidate is compared with every group of located samples and
            # passes when it fits the band of any one of them: the part may have
            # been taught from two sides, or with a lever swung out, and each
            # reading then describes its own shape instead of one wide band that
            # would also accept a fragment.  With the typed numbers there is
            # exactly one group, so the test is the one used before.
            height_ok = False
            rectangle_ok = False
            disc_ok = False
            matched_group = None
            for index, group in enumerate(size_groups):
                group_height_ok = (
                    group["height_band_mm"][0]
                    <= observed[2]
                    <= group["height_band_mm"][1]
                )
                group_rectangle_ok = all(
                    group["rectangle_mm"][axis][0]
                    <= observed_xy[axis]
                    <= group["rectangle_mm"][axis][1]
                    for axis in range(2)
                )
                group_disc_ok = (
                    disc_mm is not None
                    and group["disc_mm"][0] <= disc_mm <= group["disc_mm"][1]
                )
                if group_height_ok and (group_rectangle_ok or group_disc_ok):
                    height_ok = True
                    rectangle_ok = group_rectangle_ok
                    disc_ok = group_disc_ok
                    matched_group = index
                    # The band the candidate passed is the one the record has
                    # to show; the run's event copies this record verbatim.
                    record.update(size_band_fields(group))
                    break
            record["height_ok"] = height_ok
            record["rectangle_ok"] = rectangle_ok
            record["disc_ok"] = disc_ok
            record["size_ok"] = height_ok and (rectangle_ok or disc_ok)
            if matched_group is not None:
                record["size_group"] = matched_group
            if not record["size_ok"]:
                unmatched_count += 1
                record["verdict"] = "unmatched"
                continue
            bbox = candidate.get("bbox_px")
            if (
                not isinstance(bbox, list)
                or len(bbox) != 4
                or any(type(value) is not int for value in bbox)
                or bbox[0] < 0
                or bbox[1] < 0
                or bbox[2] < 1
                or bbox[3] < 1
                or bbox[0] + bbox[2] > image_size[0]
                or bbox[1] + bbox[3] > image_size[1]
            ):
                raise PhysicalRunError("PHYSICAL_CANDIDATE_IMAGE_INVALID")
            margin = max(2, round(0.1 * max(bbox[2], bbox[3])))
            x0 = max(0, bbox[0] - margin)
            y0 = max(0, bbox[1] - margin)
            x1 = min(image_size[0], bbox[0] + bbox[2] + margin)
            y1 = min(image_size[1], bbox[1] + bbox[3] + margin)
            roi = [x0 / image_size[0], y0 / image_size[1], (x1 - x0) / image_size[0], (y1 - y0) / image_size[1]]
            mask = None
            if foreground is not None:
                origin_x, origin_y = foreground["origin"]
                mask = foreground["foreground"][
                    max(0, y0 - origin_y) : max(0, y1 - origin_y),
                    max(0, x0 - origin_x) : max(0, x1 - origin_x),
                ]
            try:
                appearance = descriptor(color_path, roi)
            except ValueError:
                # The crop is below the smallest size the descriptor accepts.
                # Such a candidate cannot be scored, which is not a match.
                unmatched_count += 1
                record["verdict"] = "unscorable"
                continue
            except OSError as error:
                raise PhysicalRunError("PHYSICAL_CANDIDATE_IMAGE_INVALID") from error
            if max(abs(value) for value in appearance) < 0.1:
                uncertain_count += 1
                record["verdict"] = "uncertain"
                continue
            variants = [appearance]
            if object_profile.get("orientations") == "flat_rotated":
                for turns in (1, 2, 3):
                    variants.append([
                        appearance[(23 - x) * 24 + y] if turns == 1 else
                        appearance[(23 - y) * 24 + (23 - x)] if turns == 2 else
                        appearance[x * 24 + (23 - y)]
                        for y in range(24) for x in range(24)
                    ])
            direct_score = max(
                compare(reference, variant)
                for reference in reference_descriptors
                for variant in variants
            )
            score = direct_score
            record["direct_score"] = round(direct_score, 4)
            if reference_signatures:
                try:
                    signature = polar_signature(color_path, roi, mask)
                except ValueError:
                    signature = None
                if signature is not None:
                    polar_score = max(
                        compare_signatures(reference, signature) for reference in reference_signatures
                    )
                    record["polar_score"] = round(polar_score, 4)
                    score = max(score, polar_score)
            record["score"] = round(score, 4)
            confidence_min = float(object_profile["confidence_min"])
            if score >= confidence_min and candidate.get("confidence", 0) >= confidence_min:
                record["verdict"] = "match"
                matches.append({**candidate, "match_score": round(score, 4)})
            elif score >= confidence_min - 0.1:
                uncertain_count += 1
                record["verdict"] = "uncertain"
            else:
                unmatched_count += 1
                record["verdict"] = "unmatched"
        return {
            "matches": sorted(matches, key=lambda candidate: (-candidate["match_score"], -candidate["confidence"])),
            "uncertain_count": uncertain_count,
            "unmatched_count": unmatched_count,
            "clipped_count": clipped_count,
            # Diagnostics for tools/diagnose_part_preview.py; the run only uses
            # the counts and the matches above.
            "size_source": size_source,
            "size_groups": [
                {"sample_count": group["sample_count"], **size_band_fields(group)}
                for group in size_groups
            ],
            "references": references_used,
            "candidates": details,
        }

    @staticmethod
    def _candidate_remains(selected, candidates):
        selected_position = selected["position_base_m"]
        tolerance = max(0.02, min(selected["dimensions_m"][:2]) * 0.5)
        for candidate in candidates:
            position = candidate["position_base_m"]
            distance = sum(
                (float(position[index]) - float(selected_position[index])) ** 2
                for index in range(3)
            ) ** 0.5
            if distance <= tolerance:
                return True
        return False

    def _boundary(self, run_id, transferred):
        if self.stop_requested.is_set():
            raise PhysicalRunError("STOP_REQUESTED")
        while self.pause_requested.is_set():
            self.event(
                "PhysicalRunPaused",
                {"run_id": run_id, "transferred": transferred},
            )
            if self.stop_requested.wait(0.1):
                raise PhysicalRunError("STOP_REQUESTED")

    def _skill(self, run_id, skill, params=None):
        if self.stop_requested.is_set() and skill not in ("stop", "hold"):
            raise PhysicalRunError("STOP_REQUESTED")
        command_id = str(uuid4())
        self.event(
            "PhysicalSkillRequested",
            {"run_id": run_id, "command_id": command_id, "skill": skill},
        )
        if skill == "pick":
            # From the moment the pick is sent its outcome may be a part on the
            # vacuum cup; only a completed drop clears that.
            self.holding = True
        try:
            result = self.sockets.dispatch(
                skill, params or {}, timeout=120, command_id=command_id
            )
        except RobotLinkError as error:
            raise PhysicalRunError(error.code) from error
        if skill == "drop":
            self.holding = False
        self.event(
            "PhysicalSkillCompleted",
            {"run_id": run_id, "command_id": command_id, "skill": skill},
        )
        return result
