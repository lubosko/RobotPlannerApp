"""Bin picking: where a vertical vacuum cup can seal on a part in a pile.

This module is a separate detector for parts that touch each other and may lie
partly on top of each other (T-112).  The classic detector in :mod:`rgbd`
assumes separated parts on one support plane and merges anything closer than a
few millimetres, so it is not changed and not used here; this module imports
only the bundle reader, the calibration check and the lens model.

The camera is eye-in-hand and looks down at the box.  A grip spot is a point
``(x, y)`` in the robot base frame (Z up) at which a vertical bellows cup of
diameter ``D`` can come down and seal.  The cup is a ring, not a disc: its lip
seals on the annulus between ``SEAL_INNER_RATIO * D / 2`` and
``SEAL_OUTER_RATIO * D / 2``.  For the cell's 30 mm cup that is 8.25 to 12 mm,
which stays inside the 29.5 mm button's top face; the outer millimetres of the
ring already run onto the smeared rim, which the 0.8 mm RMS limit still admits
on a flat button and refuses on a tilted or overlapped one.

The depth points of one capture are therefore rasterised into a height map on a
1 mm grid in base XY (the highest measured point per cell).  Every grid cell of
the detection region that is high enough to be on a part is then a candidate
spot, and the cup model is checked on the rings around it:

1. the seal ring carries depth, a plane fitted to it is flat enough and not
   tilted more than allowed;
2. nothing inside the inner radius rises too high above that plane, and when a
   pin is required something near the axis rises at least the minimum (which
   also refuses an upside-down button);
3. nothing in the ring outside the cup rises more than 2 mm above the plane;
4. the spot lies in the detection region; the region only selects spots, it
   never cuts the height map, so the rings are still checked against what lies
   just outside the region.

Spots of one part are grouped and one spot per part is kept, centred on the pin
axis when the part has a pin and on the centre of the passing spots otherwise.
The candidates come out highest lip plane first, because picking from a pile
means taking the top part first.

The run lowers the pick by the tool's ``pick_depth_mm`` from
``position_base_m[2]``, so that Z is the height of the surface the cup lip lands
on - the lip plane fitted to the seal ring, not a support plane plus a part
height.  A tilted part is refused (``max_tilt_deg``) because the controller
revision has no tilted tool.
"""

from __future__ import annotations

import math
import time
from pathlib import Path

import numpy as np

from .lens import bundle_distortion
from .rgbd import _read_bundle, _region_pixels, validate_transform


class BinPickingError(RuntimeError):
    def __init__(self, code: str):
        super().__init__(code)
        self.code = code


# Side of the base-XY height-map cell in millimetres.  A cell keeps the highest
# measured point that falls into it, which is what a cup coming down sees.
GRID_MM = 1.0
# The two radii of the cup's seal ring as fractions of the cup radius.  The lip
# of a bellows cup seals on an inner ring; on the cell's 29.5 mm buttons a ring
# from 8.25 to 12 mm is mostly on the flat top, and the 0.8 mm RMS limit is what
# tolerates the blurred outer millimetres while refusing a tilted button.
SEAL_INNER_RATIO = 0.55
SEAL_OUTER_RATIO = 0.8
# Radius of the pin check as a fraction of the cup radius: the pin is expected
# near the axis, so the cup must find something standing up there.
PIN_RISE_RATIO = 0.35
# Searching for the pin axis when a passing spot is centred goes wider than the
# pin check: a spot on a disc that a neighbour overlaps can pass a few
# millimetres off the axis, and the search has to reach the whole pin to find
# its centre.  The cup still checks the pin at PIN_RISE_RATIO.
PIN_SEARCH_RATIO = 0.6
# The seal ring must carry depth over this share of its area.
LIP_COVERAGE_MIN = 0.8
# RMS of the plane fitted to the seal ring, millimetres.
LIP_RMS_MAX_MM = 0.8
# A point in the ring outside the cup may not rise more than this above the lip.
OUTER_RISE_MAX_MM = 2.0
# A spot must be this far above the box floor.  That keeps the bare floor from
# being a grip spot: a part in this cell is 5 mm or more thick, while the floor
# and its depth noise are below this.  The value is a module constant because
# the card's four parameters do not include it.
#
# The floor is a plane fitted to the lowest surface of the region, not one
# height (T-115, 2026-12-01).  On the cell the box floor rose 7 mm across the
# region in the robot base frame (a 2 degree camera chain tilt that the plate
# markers correct only afterwards), so with the old fifth percentile the upper
# half of the bare floor stood "2 mm above the floor" and the first preview
# chose an empty spot of the floor.
MIN_LIP_HEIGHT_MM = 2.0
# Lower-envelope fit of the floor: each round keeps the cells at most this far
# above the current plane (and never more than the lower half) and fits again.
FLOOR_FIT_ROUNDS = 12
FLOOR_FIT_BAND_MM = 1.0
# Spots closer than this share of the cup diameter belong to one part.
SAME_PART_FACTOR = 0.8
# Two passing spots belong to the same surface only when their lip planes are
# within this many millimetres; otherwise a lower part under the same XY is a
# different part and must not pull the centring of the upper one.
SAME_SURFACE_MM = 2.0
# The cup must land within this distance of the centre the refinement found.  A
# passing grid cell is at most half a cell diagonal (0.7 mm) from a centre that
# lies between cells, so 1 mm allows the grid and still meets the card.
CENTRE_TOLERANCE_MM = 1.0
# Pin cells used to find the pin axis: a cell counts when it rises at least this
# far above the lip plane (and at least half the required pin height).
PIN_CENTRE_RISE_MM = 1.0
# candidate_remains(): the same part lies within this XY distance and this Z
# distance of the picked one.  The old run rule used 20 mm in all three axes,
# which in a pile says a part underneath the picked one is still there.
REMAINS_XY_MM = 5.0
REMAINS_Z_MM = 3.0
# A bare floor is one plane with this RMS on this share of the region's
# measured pixels.
EMPTY_PLANE_RMS_MM = 1.0
EMPTY_PLANE_SHARE = 0.9
# The height map and the ring gathering grow with the square of the cup.  A cup
# above this diameter cannot be a tool of this cell and would only make the
# capture slow, so it is refused rather than evaluated.
MAX_CUP_DIAMETER_MM = 100.0

DEFAULT_PARAMS = {
    "max_tilt_deg": 10.0,
    "inner_rise_max_mm": 2.0,
    "inner_rise_min_mm": 0.0,
    "outer_margin_mm": 5.0,
}
PARAM_RANGES = {
    "max_tilt_deg": (0.0, 30.0),
    "inner_rise_max_mm": (0.0, 40.0),
    "inner_rise_min_mm": (0.0, 40.0),
    "outer_margin_mm": (0.0, 30.0),
}


def _number(value) -> float | None:
    """``value`` as a finite float, or None when it is not a plain number."""

    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    number = float(value)
    return number if math.isfinite(number) else None


def _finite(value, default=0.0) -> float:
    """``value`` as a float, ``default`` when it is not finite.

    A rise with no measured point in its ring is ``-inf`` internally; a result
    that goes out as JSON must not carry that.
    """

    number = float(value)
    return number if math.isfinite(number) else default


def _effective_params(params) -> dict:
    """The four cup-model parameters with their defaults, or ``BIN_PARAMS_INVALID``."""

    if params is None:
        params = {}
    if not isinstance(params, dict):
        raise BinPickingError("BIN_PARAMS_INVALID")
    effective = dict(DEFAULT_PARAMS)
    for key, (low, high) in PARAM_RANGES.items():
        if key not in params:
            continue
        number = _number(params[key])
        if number is None or number < low or number > high:
            raise BinPickingError("BIN_PARAMS_INVALID")
        effective[key] = number
    if effective["inner_rise_min_mm"] > effective["inner_rise_max_mm"]:
        raise BinPickingError("BIN_PARAMS_INVALID")
    return effective


def validate_params(params) -> dict:
    """The effective cup-model parameters, for a server that checks a request
    before it captures anything (T-114); ``BIN_PARAMS_INVALID`` otherwise."""

    return _effective_params(params)


def _cup_diameter(cup_diameter_mm) -> float:
    """The cup diameter in millimetres, or the code that says why it is unusable."""

    number = _number(cup_diameter_mm)
    if number is None or number <= 0:
        raise BinPickingError("BIN_CUP_DIAMETER_REQUIRED")
    if number > MAX_CUP_DIAMETER_MM:
        raise BinPickingError("BIN_CUP_DIAMETER_INVALID")
    return number


def _distort_many(x, y, distortion):
    """The Brown-Conrady forward model of ``lens._distort`` on arrays.

    The same formula with the coefficients read once and the powers multiplied
    instead of raised, which is what makes the iteration fit the time budget.
    """

    k1 = distortion["k1"]
    k2 = distortion["k2"]
    k3 = distortion["k3"]
    k4 = distortion["k4"]
    k5 = distortion["k5"]
    k6 = distortion["k6"]
    p1 = distortion["p1"]
    p2 = distortion["p2"]
    r2 = x * x + y * y
    r4 = r2 * r2
    r6 = r4 * r2
    radial = (1.0 + k1 * r2 + k2 * r4 + k3 * r6) / (
        1.0 + k4 * r2 + k5 * r4 + k6 * r6
    )
    cross = x * y
    xd = x * radial + 2.0 * p1 * cross + p2 * (r2 + 2.0 * x * x)
    yd = y * radial + p1 * (r2 + 2.0 * y * y) + 2.0 * p2 * cross
    return xd, yd


def _undistorted_rays(u, v, fx, fy, cx, cy, distortion):
    """Inverse lens model for arrays of pixels, as ``lens.normalized_ray``.

    The same fixed-point iteration and the same fallback to the pinhole value
    when it does not converge, but on arrays: a 1280 x 720 capture has about a
    million points and a Python loop over them would not fit the time budget.
    The iteration stops as soon as every point is within 1e-7, which for the
    Gemini's small coefficients happens after a handful of rounds instead of
    the fixed twenty.
    """

    xd = (np.asarray(u, dtype=float) - cx) / fx
    yd = (np.asarray(v, dtype=float) - cy) / fy
    if not distortion:
        return xd, yd
    x, y = xd.copy(), yd.copy()
    for _ in range(20):
        px, py = _distort_many(x, y, distortion)
        step_x = px - xd
        step_y = py - yd
        x -= step_x
        y -= step_y
        if max(float(np.max(np.abs(step_x))), float(np.max(np.abs(step_y)))) < 1e-7:
            break
    px, py = _distort_many(x, y, distortion)
    bad = ~(np.isfinite(x) & np.isfinite(y)) | (np.hypot(px - xd, py - yd) > 1e-6)
    if bool(np.any(bad)):
        x = np.where(bad, xd, x)
        y = np.where(bad, yd, y)
    return x, y


def _region_median_depth_mm(raw, scale_mm, window) -> float:
    """Median measured depth of a pixel window, 0.0 when it has no measurement."""

    x0, y0, x1, y1 = window
    values = raw[y0:y1, x0:x1]
    measured = values[values > 0]
    if measured.size == 0:
        return 0.0
    return float(np.median(measured)) * float(scale_mm)


def _crop(region_window, width, height, reach_mm, depth_mm, fx, fy):
    """The region grown by ``reach_mm`` at ``depth_mm`` and clamped to the image.

    A spacing of one pixel at that depth is ``depth_mm / f`` millimetres; the
    growth is computed per axis with that axis's focal length.  A zero depth
    falls back to the whole image, because the growth cannot be converted.
    """

    x0, y0, x1, y1 = region_window
    if depth_mm <= 0:
        return 0, 0, width, height
    grow_x = int(math.ceil(reach_mm * fx / depth_mm))
    grow_y = int(math.ceil(reach_mm * fy / depth_mm))
    return (
        max(0, x0 - grow_x),
        max(0, y0 - grow_y),
        min(width, x1 + grow_x),
        min(height, y1 + grow_y),
    )


def _disc_offsets(r_max_mm, r_min_mm=0.0):
    """Integer grid offsets of an annulus, in cells of ``GRID_MM``.

    The offsets are relative to a cell centre, so the distance from
    ``(dx, dy)`` to the centre is ``sqrt(dx**2 + dy**2) * GRID_MM``.
    """

    radius = int(math.floor(r_max_mm / GRID_MM)) + 1
    dy, dx = np.mgrid[-radius:radius + 1, -radius:radius + 1]
    distance = np.hypot(dx, dy) * GRID_MM
    keep = (distance >= r_min_mm) & (distance <= r_max_mm + 1e-9)
    return dx[keep].astype(np.int32), dy[keep].astype(np.int32)


def _rasterise(x_mm, y_mm, z_mm, u, v, depth_mm, inside_region):
    """Height map of the base-frame points on a ``GRID_MM`` grid.

    Returns ``(origin_x_mm, origin_y_mm, height, count, cell_u, cell_v,
    cell_depth, present, cell_in_region)``.  ``height`` holds the highest Z per
    cell and NaN where no point fell into it; ``present`` is true where a cell
    has a measurement and ``cell_in_region`` is true when the majority of the
    cell's points lie in the detection region.  The cell pixel and depth means
    are used for the cup circle drawn on the image.
    """

    origin_x = math.floor(float(np.min(x_mm)))
    origin_y = math.floor(float(np.min(y_mm)))
    columns = int(math.floor(float(np.max(x_mm)) - origin_x)) + 1
    rows = int(math.floor(float(np.max(y_mm)) - origin_y)) + 1
    ix = np.floor(x_mm - origin_x).astype(np.int64)
    iy = np.floor(y_mm - origin_y).astype(np.int64)
    index = iy * columns + ix
    size = rows * columns
    count = np.bincount(index, minlength=size).astype(np.int64)
    # ``maximum.at`` propagates NaN, so the cells start at -inf and become NaN
    # (no measurement) afterwards.
    height = np.full(size, -np.inf, dtype=float)
    np.maximum.at(height, index, z_mm)
    height[~np.isfinite(height)] = np.nan
    height = height.reshape(rows, columns)
    count = count.reshape(rows, columns)
    sum_u = np.bincount(index, weights=u, minlength=size).reshape(rows, columns)
    sum_v = np.bincount(index, weights=v, minlength=size).reshape(rows, columns)
    sum_depth = np.bincount(index, weights=depth_mm, minlength=size).reshape(rows, columns)
    in_region = np.bincount(
        index[inside_region], minlength=size
    ).reshape(rows, columns)
    safe = np.maximum(count, 1)
    return (
        origin_x,
        origin_y,
        height,
        count,
        sum_u / safe,
        sum_v / safe,
        sum_depth / safe,
        count > 0,
        in_region * 2 >= np.maximum(count, 1),
    )


def _padded(height, pad):
    """The height map surrounded by cells without a measurement."""

    rows, columns = height.shape
    padded = np.zeros((rows + 2 * pad, columns + 2 * pad), dtype=float)
    padded[pad:pad + rows, pad:pad + columns] = np.where(
        np.isfinite(height), height, 0.0
    )
    present = np.zeros_like(padded, dtype=bool)
    present[pad:pad + rows, pad:pad + columns] = np.isfinite(height)
    return padded, present


def _plane_sums(height, present, cx, cy, offsets):
    """Sums of the plane fit over the annulus around each spot.

    The plane is ``z = c + a * dx + b * dy`` with ``dx, dy`` the integer cell
    offsets in millimetres, so the sums are those of a least-squares fit with
    the cell centre at the origin.  Only cells that carry depth take part.
    """

    dx, dy = offsets
    size = len(cx)
    count = np.zeros(size, dtype=np.int64)
    sums = {name: np.zeros(size, dtype=float) for name in
            ("sz", "szz", "sx", "sy", "sxx", "sxy", "syy", "sxz", "syz")}
    for offset_x, offset_y in zip(dx, dy):
        ox, oy = int(offset_x), int(offset_y)
        hits = present[cy + oy, cx + ox]
        values = height[cy + oy, cx + ox]
        count += hits
        sums["sz"] += values
        sums["szz"] += values * values
        sums["sx"] += hits * ox
        sums["sy"] += hits * oy
        sums["sxx"] += hits * (ox * ox)
        sums["sxy"] += hits * (ox * oy)
        sums["syy"] += hits * (oy * oy)
        sums["sxz"] += values * ox
        sums["syz"] += values * oy
    sums["count"] = count
    return sums


def _plane_fit(sums):
    """Plane coefficients ``(a, b, c)``, RMS and tilt of every fit in ``sums``.

    The normal equations are solved for all spots at once; a singular system (a
    ring with too few or collinear points) is solved one by one so a single bad
    spot cannot drop the whole capture.
    """

    count = sums["count"].astype(float)
    sx, sy, sz = sums["sx"], sums["sy"], sums["sz"]
    size = len(count)
    matrix = np.empty((size, 3, 3), dtype=float)
    matrix[:, 0, 0] = sums["sxx"]
    matrix[:, 0, 1] = sums["sxy"]
    matrix[:, 0, 2] = sx
    matrix[:, 1, 0] = sums["sxy"]
    matrix[:, 1, 1] = sums["syy"]
    matrix[:, 1, 2] = sy
    matrix[:, 2, 0] = sx
    matrix[:, 2, 1] = sy
    matrix[:, 2, 2] = count
    vector = np.column_stack((sums["sxz"], sums["syz"], sz))
    coefficients = np.zeros((size, 3), dtype=float)
    valid = count >= 3
    if np.any(valid):
        try:
            coefficients[valid] = np.linalg.solve(
                matrix[valid], vector[valid][:, :, np.newaxis]
            )[:, :, 0]
        except np.linalg.LinAlgError:
            for index in np.nonzero(valid)[0]:
                try:
                    coefficients[index] = np.linalg.solve(
                        matrix[index], vector[index]
                    )
                except np.linalg.LinAlgError:
                    valid[index] = False
        valid &= np.isfinite(coefficients).all(axis=1)
    residual = sums["szz"] - (
        coefficients[:, 0] * sums["sxz"]
        + coefficients[:, 1] * sums["syz"]
        + coefficients[:, 2] * sz
    )
    rms = np.sqrt(np.maximum(residual, 0.0) / np.maximum(count, 1.0))
    tilt = np.degrees(np.arctan(np.hypot(coefficients[:, 0], coefficients[:, 1])))
    return coefficients, rms, tilt, valid


def _max_rise(height, present, cx, cy, coefficients, offsets):
    """Highest point above the plane of each spot inside an annulus."""

    a, b, c = coefficients[:, 0], coefficients[:, 1], coefficients[:, 2]
    best = np.full(len(cx), -np.inf, dtype=float)
    dx, dy = offsets
    for offset_x, offset_y in zip(dx, dy):
        ox, oy = int(offset_x), int(offset_y)
        hits = present[cy + oy, cx + ox]
        values = height[cy + oy, cx + ox]
        rise = values - (c + a * ox + b * oy)
        best = np.maximum(best, np.where(hits, rise, -np.inf))
    return best


def _spot_metrics(height, present, ix, iy, offsets, params):
    """The full cup model at one grid spot, or ``(None, reason)``.

    ``ix`` and ``iy`` are arrays with one element, so the same vectorised
    helpers as the batch evaluation are used and a refined spot is checked by
    exactly the rules the grid spots went through.
    """

    ring_offsets, inner_offsets, pin_offsets, outer_offsets = offsets
    sums = _plane_sums(height, present, ix, iy, ring_offsets)
    total = len(ring_offsets[0])
    coverage = float(sums["count"][0]) / total
    if coverage < LIP_COVERAGE_MIN:
        return None, "lip_coverage"
    coefficients, rms, tilt, valid = _plane_fit(sums)
    if not bool(valid[0]):
        return None, "lip_rms"
    if float(rms[0]) > LIP_RMS_MAX_MM:
        return None, "lip_rms"
    if float(tilt[0]) > params["max_tilt_deg"]:
        return None, "tilt"
    inner = _max_rise(height, present, ix, iy, coefficients, inner_offsets)
    pin = _max_rise(height, present, ix, iy, coefficients, pin_offsets)
    if float(inner[0]) > params["inner_rise_max_mm"]:
        return None, "inner_rise"
    if params["inner_rise_min_mm"] > 0 and float(pin[0]) < params["inner_rise_min_mm"]:
        return None, "pin_missing"
    outer = _max_rise(height, present, ix, iy, coefficients, outer_offsets)
    if float(outer[0]) > OUTER_RISE_MAX_MM:
        return None, "outer_rise"
    return {
        "ix": int(ix[0]),
        "iy": int(iy[0]),
        "a": float(coefficients[0, 0]),
        "b": float(coefficients[0, 1]),
        "lip_z_mm": float(coefficients[0, 2]),
        "rms_mm": float(rms[0]),
        "tilt_deg": float(tilt[0]),
        "coverage": coverage,
        "inner_rise_mm": float(inner[0]),
        "outer_rise_mm": float(outer[0]),
    }, None


def _pin_centre(height, present, ix, iy, coefficients, pin_offsets, threshold):
    """Base-XY cell centroid of the points that stand up like a pin.

    The points are the cells in the passed search annulus around the spot that
    rise at least ``threshold`` above the spot's lip plane.  None when no cell
    does, which is the case for an upside-down button.  The search moves to its
    own centroid for a few rounds: a passing spot on a part that a neighbour
    overlaps can be several millimetres off the axis, and one round from there
    would see only part of the pin and stop short of its centre.
    """

    a, b, c = (float(value) for value in coefficients)
    dx, dy = pin_offsets
    centre_x, centre_y = float(ix), float(iy)
    for _ in range(4):
        origin_x, origin_y = float(round(centre_x)), float(round(centre_y))
        sum_x = sum_y = count = 0.0
        for offset_x, offset_y in zip(dx, dy):
            gx = int(origin_x) + int(offset_x)
            gy = int(origin_y) + int(offset_y)
            if not bool(present[gy, gx]):
                continue
            rise = float(height[gy, gx]) - (
                c + a * (gx - ix) + b * (gy - iy)
            )
            if rise >= threshold:
                sum_x += gx
                sum_y += gy
                count += 1.0
        if count == 0:
            return None
        next_x, next_y = sum_x / count, sum_y / count
        if math.hypot(next_x - centre_x, next_y - centre_y) < 0.2:
            return next_x, next_y
        centre_x, centre_y = next_x, next_y
    return centre_x, centre_y


def _floor_plane(height, measured_region, origin_x, origin_y):
    """Coefficients (a, b, c) of the box floor z = a*x + b*y + c, millimetres.

    A least-squares plane through every measured region cell lies between the
    floor and the part tops.  Each round keeps the cells that are not above the
    plane by more than ``FLOOR_FIT_BAND_MM`` (and at most the lower half of
    them) and fits again, so the plane sinks onto the lowest surface the region
    shows.  When the parts cover the whole floor, that lowest surface is the
    bottom layer of parts, which then counts as floor and is not picked.
    """

    iy, ix = np.nonzero(measured_region)
    x = origin_x + ix + GRID_MM / 2.0
    y = origin_y + iy + GRID_MM / 2.0
    z = height[iy, ix]
    design = np.column_stack((x, y, np.ones_like(x)))
    keep = np.ones(z.shape, dtype=bool)
    coefficients = np.array([0.0, 0.0, float(np.median(z))])
    for _ in range(FLOOR_FIT_ROUNDS):
        if int(np.count_nonzero(keep)) < 3:
            break
        coefficients = np.linalg.lstsq(design[keep], z[keep], rcond=None)[0]
        residual = z - design @ coefficients
        limit = min(FLOOR_FIT_BAND_MM, float(np.percentile(residual, 50.0)))
        next_keep = residual <= limit
        if np.array_equal(next_keep, keep):
            break
        keep = next_keep
    return coefficients


def _floor_height(coefficients, origin_x, origin_y, shape):
    """The floor plane's Z at every cell centre of a height map of ``shape``."""

    rows, columns = shape
    y = origin_y + np.arange(rows, dtype=float)[:, None] + GRID_MM / 2.0
    x = origin_x + np.arange(columns, dtype=float)[None, :] + GRID_MM / 2.0
    return coefficients[0] * x + coefficients[1] * y + coefficients[2]


def _region_plane(height, pixel_count, in_region, origin_x, origin_y):
    """Whether the depth in the region is one flat plane (a bare box floor).

    The plane is fitted to the measured cells of the region, and the share is
    weighted by the number of measured pixels of each cell: the card asks for
    the share of the region's pixels, and a 1 mm cell near the camera holds
    more pixels than one far from it.
    """

    region = in_region
    measured = region & np.isfinite(height)
    if int(np.count_nonzero(measured)) < 10:
        return False
    iy, ix = np.nonzero(measured)
    x = origin_x + ix + GRID_MM / 2.0
    y = origin_y + iy + GRID_MM / 2.0
    design = np.column_stack((x, y, np.ones_like(x)))
    coefficients = np.linalg.lstsq(design, height[iy, ix], rcond=None)[0]
    residual = np.abs(design @ coefficients - height[iy, ix])
    weights = pixel_count[iy, ix].astype(float)
    total = float(np.sum(weights))
    if total <= 0:
        return False
    flat = float(np.sum(weights[residual < EMPTY_PLANE_RMS_MM]))
    return flat >= EMPTY_PLANE_SHARE * total


def candidate_remains(selected: dict, candidates: list[dict]) -> bool:
    """True when a candidate still occupies the picked part's place.

    The run checks after a pick whether the part has left the scene.  In a pile
    the part underneath lies at the same XY but lower, so a candidate counts as
    the picked part only when it is within 5 mm in XY and within 3 mm in Z of
    it.  The old run rule used 20 mm in all three axes.
    """

    position = selected["position_base_m"]
    for candidate in candidates:
        other = candidate["position_base_m"]
        distance = math.hypot(
            float(other[0]) - float(position[0]), float(other[1]) - float(position[1])
        )
        if distance > REMAINS_XY_MM / 1000.0:
            continue
        if abs(float(other[2]) - float(position[2])) * 1000.0 > REMAINS_Z_MM:
            continue
        return True
    return False


def _empty_result(parameters, started, rejected=None):
    """A result with no candidates, used when the region holds no depth."""

    return {
        "candidates": [],
        "uncertain": False,
        "empty_confirmed": False,
        "rejected": rejected or {
            "lip_coverage": 0,
            "lip_rms": 0,
            "tilt": 0,
            "inner_rise": 0,
            "pin_missing": 0,
            "outer_rise": 0,
            "suppressed": 0,
            "evaluated": 0,
        },
        "parameters": parameters,
        "timing_ms": round((time.perf_counter() - started) * 1000.0, 1),
    }


def detect_bin_parts(
    bundle: Path,
    calibration: dict,
    region,
    cup_diameter_mm: float,
    params: dict | None = None,
) -> dict:
    """Grip spots of one RGB-D capture, best first, from highest lip plane down.

    ``bundle`` is one ``.rgbd`` folder, ``calibration`` is
    ``{"camera_to_base": 4x4}`` as for :func:`rgbd.detect_parts`, ``region`` is
    ``[x, y, w, h]`` in image fractions (None uses the detector's default
    window), ``cup_diameter_mm`` is the vacuum cup and ``params`` overrides the
    defaults of ``DEFAULT_PARAMS``.

    Every candidate is a plain JSON-serialisable dict.  ``position_base_m[2]``
    is the lip plane at the spot, which is the surface the cup lands on;
    ``dimensions_m[2]`` is how far that plane is above the floor plane at the
    spot (the lowest surface of the region, :func:`_floor_plane`).  ``rejected`` counts the first reason each evaluated grid spot
    failed (and the spots dropped as another spot of the same part);
    ``evaluated`` is how many grid spots were checked.  ``empty_confirmed`` is
    true only when there is no candidate and the region's depth is one flat
    plane with an RMS under 1 mm on at least 90 % of the region, i.e. a bare box
    floor - a pile is never a reason to stop, ``uncertain`` is always false.
    """

    started = time.perf_counter()
    cup_mm = _cup_diameter(cup_diameter_mm)
    effective = _effective_params(params)
    transform = validate_transform(calibration["camera_to_base"])
    bundle = Path(bundle)
    # Bundle errors are the rgbd codes, as for every other detector.
    raw, scale_mm, (fx, fy, cx, cy) = _read_bundle(bundle)
    image_height, image_width = raw.shape
    if region is None:
        region = [0.05, 0.05, 0.9, 0.9]
    region = [float(value) for value in region]
    region_window = _region_pixels(region, image_width, image_height)
    distortion = bundle_distortion(bundle)
    parameters = {
        **effective,
        "cup_diameter_mm": cup_mm,
        "grid_mm": GRID_MM,
        "seal_inner_ratio": SEAL_INNER_RATIO,
        "seal_outer_ratio": SEAL_OUTER_RATIO,
        "minimum_lip_height_mm": MIN_LIP_HEIGHT_MM,
    }

    depth_reference_mm = _region_median_depth_mm(raw, scale_mm, region_window)
    if depth_reference_mm <= 0:
        # No depth in the region: no spot can be checked, and a region without
        # a measurement is not an empty scene.
        return _empty_result(parameters, started)
    reach_mm = cup_mm / 2.0 + effective["outer_margin_mm"] + 2.0 * GRID_MM
    window = _crop(
        region_window, image_width, image_height, reach_mm, depth_reference_mm, fx, fy
    )
    x0, y0, x1, y1 = window
    depth_window = raw[y0:y1, x0:x1]
    valid = depth_window > 0
    rows, columns = np.nonzero(valid)
    if rows.size == 0:
        return _empty_result(parameters, started)
    pixel_u = columns.astype(float) + x0
    pixel_v = rows.astype(float) + y0
    depth_mm = depth_window[rows, columns].astype(float) * scale_mm
    ray_x, ray_y = _undistorted_rays(pixel_u, pixel_v, fx, fy, cx, cy, distortion)
    depth_m = depth_mm / 1000.0
    camera = np.column_stack(
        (ray_x * depth_m, ray_y * depth_m, depth_m, np.ones_like(depth_m))
    )
    base = camera @ transform.T
    base_x_mm = base[:, 0] * 1000.0
    base_y_mm = base[:, 1] * 1000.0
    base_z_mm = base[:, 2] * 1000.0
    inside_region = (
        (pixel_u >= region_window[0])
        & (pixel_u < region_window[2])
        & (pixel_v >= region_window[1])
        & (pixel_v < region_window[3])
    )
    (
        origin_x,
        origin_y,
        height,
        pixel_count,
        cell_u,
        cell_v,
        cell_depth,
        present,
        cell_in_region,
    ) = _rasterise(
        base_x_mm, base_y_mm, base_z_mm, pixel_u, pixel_v, depth_mm, inside_region
    )

    # The region's own depth decides what "the floor" is and whether the region
    # is a bare floor.  The apron outside the region is in the height map only
    # so the rings of spots near the region border see it.
    measured_region = cell_in_region & present
    if not bool(np.any(measured_region)):
        return _empty_result(parameters, started)
    floor = _floor_height(
        _floor_plane(height, measured_region, origin_x, origin_y),
        origin_x, origin_y, height.shape,
    )
    empty_confirmed = _region_plane(
        height, pixel_count, cell_in_region, origin_x, origin_y
    )

    pad = int(math.ceil(reach_mm / GRID_MM)) + 1
    height_pad, present_pad = _padded(height, pad)
    cup_radius_mm = cup_mm / 2.0
    ring_in = SEAL_INNER_RATIO * cup_radius_mm
    ring_out = SEAL_OUTER_RATIO * cup_radius_mm
    pin_radius_mm = PIN_RISE_RATIO * cup_radius_mm
    ring_offsets = _disc_offsets(ring_out, ring_in)
    inner_offsets = _disc_offsets(ring_in)
    pin_offsets = _disc_offsets(pin_radius_mm)
    pin_search_offsets = _disc_offsets(PIN_SEARCH_RATIO * cup_radius_mm)
    outer_offsets = _disc_offsets(cup_radius_mm + effective["outer_margin_mm"], cup_radius_mm)
    offsets = (ring_offsets, inner_offsets, pin_offsets, outer_offsets)

    rejected = {
        "lip_coverage": 0,
        "lip_rms": 0,
        "tilt": 0,
        "inner_rise": 0,
        "pin_missing": 0,
        "outer_rise": 0,
        "suppressed": 0,
        "evaluated": 0,
    }
    # A spot is evaluated only on a measured cell that is inside the region and
    # high enough to be part of a part rather than the box floor.
    candidate = measured_region & (height >= floor + MIN_LIP_HEIGHT_MM)
    spot_iy, spot_ix = np.nonzero(candidate)
    rejected["evaluated"] = int(spot_iy.size)
    if spot_iy.size == 0:
        result = _empty_result(parameters, started, rejected)
        result["empty_confirmed"] = bool(empty_confirmed)
        return result
    spot_ix = spot_ix + pad
    spot_iy = spot_iy + pad

    # Stage 1: the seal ring.  Coverage first (cheap), then the plane fit.
    total_ring = len(ring_offsets[0])
    sums = _plane_sums(height_pad, present_pad, spot_ix, spot_iy, ring_offsets)
    coverage = sums["count"].astype(float) / total_ring
    covered = coverage >= LIP_COVERAGE_MIN
    rejected["lip_coverage"] = int(np.count_nonzero(~covered))
    spot_ix, spot_iy = spot_ix[covered], spot_iy[covered]
    sums = {name: values[covered] for name, values in sums.items()}
    coefficients, rms, tilt, valid = _plane_fit(sums)
    rejected["lip_rms"] = int(np.count_nonzero(~valid))
    keep = valid.copy()
    too_rough = keep & (rms > LIP_RMS_MAX_MM)
    rejected["lip_rms"] += int(np.count_nonzero(too_rough))
    keep &= ~too_rough
    too_tilted = keep & (tilt > effective["max_tilt_deg"])
    rejected["tilt"] = int(np.count_nonzero(too_tilted))
    keep &= ~too_tilted
    spot_ix, spot_iy = spot_ix[keep], spot_iy[keep]
    coefficients, rms, tilt = coefficients[keep], rms[keep], tilt[keep]
    coverage = coverage[covered][keep]

    # Stage 2: inside the cup.  The pin check only runs when a pin is required.
    inner = _max_rise(height_pad, present_pad, spot_ix, spot_iy, coefficients, inner_offsets)
    pin = _max_rise(height_pad, present_pad, spot_ix, spot_iy, coefficients, pin_offsets)
    too_high = inner > effective["inner_rise_max_mm"]
    rejected["inner_rise"] = int(np.count_nonzero(too_high))
    keep = ~too_high
    if effective["inner_rise_min_mm"] > 0:
        missing = keep & (pin < effective["inner_rise_min_mm"])
        rejected["pin_missing"] = int(np.count_nonzero(missing))
        keep &= ~missing
    spot_ix, spot_iy = spot_ix[keep], spot_iy[keep]
    coefficients, rms, tilt = coefficients[keep], rms[keep], tilt[keep]
    coverage, inner = coverage[keep], inner[keep]

    # Stage 3: outside the cup.  A neighbour or a box wall lying higher refuses
    # the spot; a lower surface under the overhanging cup does not.
    outer = _max_rise(
        height_pad, present_pad, spot_ix, spot_iy, coefficients, outer_offsets
    )
    too_close = outer > OUTER_RISE_MAX_MM
    rejected["outer_rise"] = int(np.count_nonzero(too_close))
    keep = ~too_close
    spot_ix, spot_iy = spot_ix[keep], spot_iy[keep]
    coefficients, rms, tilt = coefficients[keep], rms[keep], tilt[keep]
    coverage, inner, outer = coverage[keep], inner[keep], outer[keep]
    if spot_ix.size == 0:
        result = _empty_result(parameters, started, rejected)
        result["empty_confirmed"] = bool(empty_confirmed)
        return result

    lip_z = coefficients[:, 2]
    cell_x = origin_x + spot_ix - pad + GRID_MM / 2.0
    cell_y = origin_y + spot_iy - pad + GRID_MM / 2.0

    # One spot per part: the best (lowest RMS) spot is kept, every spot closer
    # than 0.8 D in XY is dropped, as the card asks - the part underneath the
    # picked one is found again after the pick and the next capture.  Passing
    # spots of the same surface near the kept one centre it.
    order = np.argsort(rms, kind="stable")
    suppressed = np.zeros(spot_ix.size, dtype=bool)
    kept = []
    group_of = {}
    for index in order:
        if suppressed[index]:
            continue
        kept.append(int(index))
        near = (
            np.hypot(cell_x - cell_x[index], cell_y - cell_y[index])
            < SAME_PART_FACTOR * cup_mm
        )
        same = near & (np.abs(lip_z - lip_z[index]) <= SAME_SURFACE_MM)
        group_of[int(index)] = np.nonzero(same & ~suppressed)[0]
        suppressed |= near
        suppressed[index] = True
    rejected["suppressed"] = int(np.count_nonzero(suppressed)) - len(kept)

    pin_threshold = max(PIN_CENTRE_RISE_MM, 0.5 * effective["inner_rise_min_mm"])
    candidates = []
    for index in kept:
        members = group_of[index]
        centre = _pin_centre(
            height_pad,
            present_pad,
            int(spot_ix[index]),
            int(spot_iy[index]),
            (coefficients[index, 0], coefficients[index, 1], coefficients[index, 2]),
            pin_search_offsets,
            pin_threshold,
        )
        if centre is None:
            # No pin to centre on: the centre of the passing grid spots of this
            # part, as the card allows.
            centre = (
                float(np.mean(spot_ix[members])) - pad,
                float(np.mean(spot_iy[members])) - pad,
            )
        else:
            centre = (centre[0] - pad, centre[1] - pad)
        wanted_x = origin_x + centre[0] + GRID_MM / 2.0
        wanted_y = origin_y + centre[1] + GRID_MM / 2.0
        gaps = np.hypot(cell_x[members] - wanted_x, cell_y[members] - wanted_y)
        position = int(members[int(np.argmin(gaps))])
        if float(np.min(gaps)) > CENTRE_TOLERANCE_MM:
            # The cup cannot seal near the part's centre (for example the pin
            # axis fell into a depth hole, or a neighbour is over the ring
            # there).  Refuse the part; an off-centre grid spot would land the
            # cup away from the pin axis the card asks for.
            refined_ix = min(max(int(round(centre[0])), 0), height.shape[1] - 1)
            refined_iy = min(max(int(round(centre[1])), 0), height.shape[0] - 1)
            _, reason = _spot_metrics(
                height_pad,
                present_pad,
                np.array([refined_ix + pad]),
                np.array([refined_iy + pad]),
                offsets,
                effective,
            )
            rejected[reason or "lip_coverage"] += 1
            continue
        metrics = {
            "ix": int(spot_ix[position] - pad),
            "iy": int(spot_iy[position] - pad),
            "a": float(coefficients[position, 0]),
            "b": float(coefficients[position, 1]),
            "lip_z_mm": float(lip_z[position]),
            "rms_mm": float(rms[position]),
            "tilt_deg": float(tilt[position]),
            "coverage": float(coverage[position]),
            "inner_rise_mm": float(inner[position]),
            "outer_rise_mm": float(outer[position]),
        }
        ix, iy = metrics["ix"], metrics["iy"]
        lip = metrics["lip_z_mm"]
        rms_share = metrics["rms_mm"] / LIP_RMS_MAX_MM
        tilt_share = (
            metrics["tilt_deg"] / effective["max_tilt_deg"]
            if effective["max_tilt_deg"] > 0
            else 0.0
        )
        confidence = min(1.0, max(0.0, 1.0 - 0.6 * rms_share - 0.4 * tilt_share))
        depth_at_cell = float(cell_depth[iy, ix])
        radius_x = (cup_mm / 2.0) * fx / depth_at_cell if depth_at_cell > 0 else 0.0
        radius_y = (cup_mm / 2.0) * fy / depth_at_cell if depth_at_cell > 0 else 0.0
        candidates.append(
            {
                "candidate_id": "",
                "position_base_m": [
                    round((origin_x + ix + GRID_MM / 2.0) / 1000.0, 6),
                    round((origin_y + iy + GRID_MM / 2.0) / 1000.0, 6),
                    round(lip / 1000.0, 6),
                ],
                "orientation_xyzw": [0.0, 0.0, 0.0, 1.0],
                "orientation_meaningful": False,
                "confidence": round(confidence, 4),
                "dimensions_m": [
                    round(cup_mm / 1000.0, 6),
                    round(cup_mm / 1000.0, 6),
                    round(max(0.0, (lip - float(floor[iy, ix]))) / 1000.0, 6),
                ],
                "clipped": False,
                "centroid_px": [
                    round(float(cell_u[iy, ix]), 3),
                    round(float(cell_v[iy, ix]), 3),
                ],
                "bbox_px": [
                    int(round(float(cell_u[iy, ix]) - radius_x)),
                    int(round(float(cell_v[iy, ix]) - radius_y)),
                    int(round(2.0 * radius_x)),
                    int(round(2.0 * radius_y)),
                ],
                "tilt_deg": round(metrics["tilt_deg"], 2),
                "lip_rms_mm": round(metrics["rms_mm"], 3),
                "lip_coverage": round(metrics["coverage"], 3),
                "inner_rise_mm": round(_finite(metrics["inner_rise_mm"]), 2),
                "outer_rise_mm": round(_finite(metrics["outer_rise_mm"]), 2),
            }
        )

    # Highest lip plane first; heights within one millimetre are ordered by the
    # lower RMS, which is the better seal.
    by_height = sorted(candidates, key=lambda entry: -entry["position_base_m"][2])
    candidates = []
    start = 0
    while start < len(by_height):
        top_z = by_height[start]["position_base_m"][2]
        end = start
        while end < len(by_height) and by_height[end]["position_base_m"][2] >= top_z - 0.001:
            end += 1
        candidates.extend(sorted(by_height[start:end], key=lambda entry: entry["lip_rms_mm"]))
        start = end
    for number, entry in enumerate(candidates, 1):
        entry["candidate_id"] = f"bin-{number}"

    return {
        "candidates": candidates,
        "uncertain": False,
        "empty_confirmed": bool(empty_confirmed) and not candidates,
        "rejected": rejected,
        "parameters": parameters,
        "timing_ms": round((time.perf_counter() - started) * 1000.0, 1),
    }
