"""Vision tools stage 2 on the server: millimetres and the OK/NG judgment.

Specification: ``docs/VISION_TOOLS.md``, section "Stage 2" (requested by the
user on 2026-11-23).  The worker measures in pixels and applies the color
actions; this module turns edge-pair lengths into millimetres with the depth
and intrinsics of the capture (or a process scale for an image without depth)
and judges every part and the whole result.  Pure functions, no OpenCV.
"""

from __future__ import annotations

import math
import re
from pathlib import Path

import numpy as np

from .lens import bundle_distortion, normalized_ray
from .rgbd import RgbdError, _read_bundle

# Half size of the depth window at the part centre, as point_from_pixel uses.
DEPTH_HALF_WINDOW_PX = 7
DEPTH_MIN_SAMPLES = 10


class DepthScale:
    """Millimetres between two pixels on the plane through the part centre."""

    def __init__(self, bundle: Path):
        self.raw, self.scale_mm, (self.fx, self.fy, self.cx, self.cy) = _read_bundle(Path(bundle))
        self.distortion = bundle_distortion(Path(bundle))

    def depth_mm(self, center_px):
        height, width = self.raw.shape
        u, v = int(round(float(center_px[0]))), int(round(float(center_px[1])))
        if not (0 <= u < width and 0 <= v < height):
            return None
        h = DEPTH_HALF_WINDOW_PX
        window = self.raw[max(0, v - h): v + h + 1, max(0, u - h): u + h + 1]
        values = window[window > 0]
        if values.size < DEPTH_MIN_SAMPLES:
            return None
        return float(np.median(values)) * self.scale_mm

    def length_mm(self, center_px, first_px, second_px):
        z = self.depth_mm(center_px)
        if z is None:
            return None
        points = []
        for u, v in (first_px, second_px):
            x, y = normalized_ray(u, v, self.fx, self.fy, self.cx, self.cy, self.distortion)
            points.append((x * z, y * z))
        return math.dist(points[0], points[1])


def depth_scale(bundle):
    """A DepthScale for a capture bundle, or None for an image without usable depth."""
    if bundle is None or not Path(bundle).is_dir():
        return None
    try:
        return DepthScale(Path(bundle))
    except RgbdError:
        return None


def add_measurements(process, result, scale=None):
    """Add ``measurements`` with ``length_mm`` to every part of a worker result."""
    mm_per_px = process.get("scale_mm_per_px")
    for part in result.get("parts") or []:
        measurements = {}
        for child in part.get("children") or []:
            if child.get("type") != "edge_pair":
                continue
            length_px = child.get("length_px") if child.get("found") else None
            length_mm = None
            if length_px is not None:
                if scale is not None:
                    length_mm = scale.length_mm(part["center_px"], child["edge1_px"], child["edge2_px"])
                if length_mm is None and mm_per_px:
                    length_mm = float(length_px) * float(mm_per_px)
            measurements[child["name"]] = {
                "length_px": None if length_px is None else round(float(length_px), 3),
                "length_mm": None if length_mm is None else round(float(length_mm), 3),
            }
        part["measurements"] = measurements
        # Stage 3: the text each barcode tool read, null when nothing was read.
        part["codes"] = {
            child["name"]: {
                "text": child.get("text") if child.get("found") else None,
                "format": child.get("format") if child.get("found") else None,
            }
            for child in part.get("children") or []
            if child.get("type") in ("barcode_1d", "barcode_2d")
        }
    return result


def judge(process, result):
    """Add ``judgment`` to every part and to the result (docs/VISION_TOOLS.md)."""
    rules = process.get("judgment") or {}
    measured_rules = rules.get("measurements") or []
    code_rules = rules.get("codes") or []
    reader = (process.get("locator") or {}).get("type") == "reader"
    allowed_colors = rules.get("colors")
    color_tools = [tool["name"] for tool in process.get("child_tools") or [] if tool["type"] == "color_sort"]
    valid = 0
    any_ng = False
    for part in result.get("parts") or []:
        reasons = []
        if part.get("invalidated"):
            part["judgment"] = {"ok": False, "reasons": ["INVALIDATED"]}
            continue
        valid += 1
        measurements = part.get("measurements") or {}
        for rule in measured_rules:
            value = (measurements.get(rule["tool"]) or {}).get("length_mm")
            if value is None:
                reasons.append("MEASUREMENT_NOT_FOUND")
            elif not rule["nominal_mm"] - rule["minus_mm"] <= value <= rule["nominal_mm"] + rule["plus_mm"]:
                reasons.append("SIZE_OUT_OF_TOLERANCE")
        if allowed_colors is not None and color_tools:
            matched = [
                child.get("color_id") for child in part.get("children") or []
                if child.get("type") == "color_sort"
            ]
            if not any(color in allowed_colors for color in matched if color is not None):
                reasons.append("WRONG_COLOR")
        codes = part.get("codes") or {}
        for rule in code_rules:
            text = (codes.get(rule["tool"]) or {}).get("text")
            if text is None:
                reasons.append("CODE_NOT_READ")
            elif rule["mode"] == "exact" and text != rule["value"]:
                reasons.append("CODE_MISMATCH")
            elif rule["mode"] == "regex" and re.fullmatch(rule["value"], text) is None:
                reasons.append("CODE_MISMATCH")
        reasons = sorted(set(reasons), key=reasons.index)
        part["judgment"] = {"ok": not reasons, "reasons": reasons}
        any_ng = any_ng or bool(reasons)
    reasons = []
    # A reader process has exactly its one reader part; its count is not judged.
    count = None if reader else rules.get("count")
    if count is not None:
        if valid < count[0]:
            reasons.append("COUNT_LOW")
        if valid > count[1]:
            reasons.append("COUNT_HIGH")
    elif valid == 0:
        reasons.append("NO_PART")
    if any_ng:
        reasons.append("PART_NG")
    result["judgment"] = {"ok": not reasons, "reasons": reasons, "count": valid}
    return result
