"""Find a red laser line in a colour image and turn it into 3-D points.

A red line laser (class 2, 630-660 nm) sits on the robot flange beside the
colour camera, tilted against the tool axis and always on.  Camera and laser
are fixed to the flange, so once the laser plane is known in the camera frame
every line pixel is one 3-D point on the surface the line lies on.

This module is numpy only: the server virtual environment has no OpenCV.  The
dot grid that supplies the surfaces for the plane calibration is detected by
``charuco_worker.py`` in the camera interpreter.

Pixels are ``[u, v]`` with u to the right and v down; lengths are metres and
angles radians, as in ``rgbd.py``.  Input images are ``H x W x 3`` uint8 in RGB
order.  Returned vectors and points are float64 numpy arrays.
"""

from __future__ import annotations

import math

import numpy as np


class LaserError(Exception):
    """A laser measurement that cannot be made; ``code`` names the reason."""

    def __init__(self, code):
        super().__init__(code)
        self.code = code


# Local background of the line signal along one scan line.  The samples lie on
# both sides of the pixel, outside the stripe, and their high percentile is the
# brightness of the surface, not of the dark printed dots: a dot row of a FANUC
# grid can cover nearly half the line, so a median would follow the dots and
# turn every dot edge into a false peak.  A percentile above the dots also
# ignores broad orange or yellow objects, which cannot be mistaken for a stripe.
BACKGROUND_OFFSETS = tuple(range(-40, -5, 4)) + tuple(range(6, 41, 4))
BACKGROUND_PERCENTILE = 75.0
# A laser stripe is narrow.  A candidate whose half-height run is shorter than
# the first value is a speckle spike or an edge, and one longer than the second
# is a broad object or a shadow boundary rather than the stripe.
MIN_STRIPE_WIDTH = 2
# Close to the plate (the approach pose, about 260 mm from the camera) the
# stripe is 10 to 14 px wide at half height in a 1280 px image (cell,
# 2026-11-26); the first limit of 8 px dropped the real stripe and kept faint
# reflections beside the plate.  A broad object is still several times wider.
MAX_STRIPE_WIDTH = 18
# The sub-pixel centroid takes the pixels above half the peak height around it.
CENTROID_HALF = 12
# At most this many peaks per scan line, separated by at least this many pixels,
# are kept as path candidates.
MAX_CANDIDATES = 6
CANDIDATE_SEPARATION = 3
# A path may jump across a gap of at most this many scan lines (the stripe
# disappears on a black dot), paying GAP_COST for every missing scan line.
MAX_GAP = 24
GAP_COST = 4.0
# Every other jump pays for the distance crossed: steps of a part edge are
# allowed, an unrelated bright object far away is not worthwhile.
POSITION_COST = 1.0
# Consecutive path points whose positions differ by more than this are split
# into separate runs; a run shorter than MIN_RUN_POINTS is a detour, not the
# stripe, and is dropped (its points are never replaced by interpolation).
RUN_JUMP = 4.0
MIN_RUN_POINTS = 6
# The stripe is red: a candidate must also stand out in redness alone.  A thin
# white bar of a printed marker between black squares scores in the red
# channel but not here (seen on the cell, 2026-11-26).
MIN_REDNESS_CONTRAST = 15.0
# Largest step of the stripe between neighbouring scan lines, as a share of the
# scan line length (80 px at 1280 px).  A part edge at the approach pose stays
# well inside it; a jump to another object is not followed, the path leaves a
# gap instead (cell, 2026-11-26: rows over a black grid dot jumped 300 px onto
# a plate marker and back).
MAX_STEP_SHARE = 80.0 / 1280.0
# A chosen point must reach this share of the path's median contrast; the
# caller's ``min_contrast`` remains the floor.
ADAPTIVE_CONTRAST_SHARE = 0.3
# A peak this far from the chosen one and at least half as high, inside a band
# around the path, is a second line (a reflection) and is counted, not merged.
SECOND_SEPARATION = 10
SECOND_BAND_SHARE = 60.0 / 1280.0
SECOND_HEIGHT_SHARE = 0.5
# A line needs this many valid scan lines and this share of the scanned ones.
MIN_VALID_SCANLINES = 20
MIN_VALID_FRACTION = 0.10
# Plane fits below this many points, or flatter than this share of the largest
# singular value, are refused as degenerate.
MIN_PLANE_POINTS = 50
COLLINEAR_SHARE = 1e-2
# Floor of the robust residual scale, in metres. Points within three times
# this of the plane are never rejected: line centres at different heights
# carry small systematic biases of their own, and a finer floor dropped whole
# heights and left a single line (orchestrator review of T-101, 2026-11-26).
RESIDUAL_FLOOR_M = 5e-5


def detect_line(rgb, region=None, orientation="auto", min_contrast=25.0):
    """Find the laser line centre per image row or column.

    ``region`` is ``[x, y, w, h]`` in fractions of the image, the format the
    detection region uses, or ``None`` for the whole image.  ``orientation`` is
    ``"auto"``, ``"vertical"`` or ``"horizontal"``; ``"auto"`` runs both scans
    and keeps the one whose best continuous path has the larger summed
    contrast over the share of scan lines it covers.

    Every scan line offers up to a few thin stripe-like peaks, and a dynamic
    program follows one continuous path through them.  A scan line counts only
    when the path has a real peak there; scan lines where the line is hidden
    (a black dot) or too faint are left out of ``points_px`` and are never
    interpolated.  ``peak`` holds the contrast of every returned point.

    A separated peak at least half as high inside a band around the path is
    counted in ``second_line_fraction`` but is never averaged into the centre.
    ``found`` is false with ``error == "LASER_LINE_NOT_FOUND"`` when too few
    scan lines see the line; a wrong image array raises
    ``LaserError("LASER_IMAGE_INVALID")``.
    """

    image = np.asarray(rgb)
    if image.ndim != 3 or image.shape[2] != 3 or image.dtype != np.uint8:
        raise LaserError("LASER_IMAGE_INVALID")
    height, width = image.shape[:2]
    if height < 2 or width < 2:
        raise LaserError("LASER_IMAGE_INVALID")
    x0, y0, x1, y1 = _region_window(region, width, height)
    red = image[:, :, 0].astype(np.float64)
    green = image[:, :, 1].astype(np.float64)
    blue = image[:, :, 2].astype(np.float64)
    redness = red - 0.5 * (green + blue)
    contrast = float(min_contrast)
    if orientation == "vertical":
        chosen = _scan_direction(red, redness, x0, y0, x1, y1, True, contrast)
    elif orientation == "horizontal":
        chosen = _scan_direction(red, redness, x0, y0, x1, y1, False, contrast)
    elif orientation == "auto":
        vertical = _scan_direction(red, redness, x0, y0, x1, y1, True, contrast)
        horizontal = _scan_direction(red, redness, x0, y0, x1, y1, False, contrast)
        chosen = (
            vertical
            if vertical["_quality"] >= horizontal["_quality"]
            else horizontal
        )
    else:
        raise LaserError("LASER_IMAGE_INVALID")
    result = dict(chosen)
    result.pop("_quality", None)
    return result


def _region_window(region, width, height):
    """Pixel window ``x0, y0, x1, y1`` of a normalised region, end exclusive."""

    if region is None:
        return 0, 0, width, height
    try:
        values = [float(value) for value in region]
    except (TypeError, ValueError) as error:
        raise LaserError("LASER_IMAGE_INVALID") from error
    if len(values) != 4 or not all(math.isfinite(value) for value in values):
        raise LaserError("LASER_IMAGE_INVALID")
    x, y, w, h = values
    if (
        w <= 0.0
        or h <= 0.0
        or x < 0.0
        or y < 0.0
        or x + w > 1.0 + 1e-9
        or y + h > 1.0 + 1e-9
    ):
        raise LaserError("LASER_IMAGE_INVALID")
    x0 = max(0, int(x * width))
    y0 = max(0, int(y * height))
    x1 = min(width, int((x + w) * width))
    y1 = min(height, int((y + h) * height))
    if x1 - x0 < 2 or y1 - y0 < 2:
        raise LaserError("LASER_IMAGE_INVALID")
    return x0, y0, x1, y1


def _scan_direction(red, redness, x0, y0, x1, y1, vertical, min_contrast):
    """Follow the line when scanning rows (vertical) or columns.

    Every scan line offers a few stripe-like candidates; a dynamic program
    picks the chain that maximises the summed contrast minus the jumps between
    scan lines, so an orange object or a dot edge cannot pull single rows away
    from a continuous stripe.  The path may skip scan lines where the stripe is
    hidden and may step at a part edge, but it never invents a point over a
    gap.  The best path's own contrast, not the number of peaks in the image,
    decides which direction is used in ``auto`` mode.
    """

    if vertical:
        scanlines = y1 - y0
        scan_red = red[y0:y1, x0:x1]
        scan_redness = redness[y0:y1, x0:x1]
    else:
        scanlines = x1 - x0
        scan_red = red[y0:y1, x0:x1].T
        scan_redness = redness[y0:y1, x0:x1].T
    candidates = []
    for index in range(scanlines):
        redness_signal = scan_redness[index] - _local_background(scan_redness[index])
        signal = (scan_red[index] - _local_background(scan_red[index])) + redness_signal
        candidates.append(_scan_candidates(signal, min_contrast, redness_signal))
    max_step = max(8.0, MAX_STEP_SHARE * scan_red.shape[1])
    chosen = _best_path(candidates, max_step)
    if chosen:
        # The contrast floor is relative to the strongest path: a bright image
        # keeps weak detail below the stripe, while a dim one is not rejected.
        scores = np.asarray([candidate["score"] for _, candidate in chosen])
        threshold = max(
            min_contrast, ADAPTIVE_CONTRAST_SHARE * float(np.median(scores))
        )
        chosen = [
            (scanline, candidate)
            for scanline, candidate in chosen
            if candidate["score"] >= threshold
        ]
        # A short detour onto an unrelated object is not the stripe.
        chosen = _long_runs(chosen)
    points = []
    peaks = []
    widths = []
    for scanline, candidate in chosen:
        if vertical:
            points.append([x0 + candidate["position"], y0 + scanline])
        else:
            points.append([x0 + scanline, y0 + candidate["position"]])
        peaks.append(candidate["score"])
        widths.append(candidate["width"])
    band = max(15.0, SECOND_BAND_SHARE * max(red.shape[1], red.shape[0]))
    second_lines = sum(
        1
        for scanline, candidate in chosen
        if _has_second_line(candidates[scanline], candidate, band)
    )
    valid = len(chosen)
    needed = max(MIN_VALID_SCANLINES, MIN_VALID_FRACTION * scanlines)
    found = valid >= needed
    coverage = float(valid) / float(scanlines) if scanlines else 0.0
    return {
        "found": bool(found),
        "orientation": "vertical" if vertical else "horizontal",
        "points_px": np.asarray(points, dtype=np.float64).reshape(-1, 2),
        "peak": np.asarray(peaks, dtype=np.float64),
        "width_px": float(np.mean(widths)) if widths else 0.0,
        "scanlines": int(scanlines),
        "valid": int(valid),
        "second_line_fraction": (
            float(second_lines) / float(valid) if valid else 0.0
        ),
        "error": None if found else "LASER_LINE_NOT_FOUND",
        "_quality": float(np.sum(peaks)) * coverage,
    }


def _local_background(line):
    """Brightness of the surface around every point of one scan line.

    A high percentile of samples on both sides of the pixel is the plate
    brightness: a laser stripe a few pixels wide cannot raise it, a printed
    black dot sinks below it (a dot row may cover nearly half the scan line,
    which defeats a median), and the interior of a broad orange object lies
    under its own percentile instead of forming a peak.
    """

    length = line.size
    if length <= 1:
        return line.astype(np.float64).copy()
    samples = line[_background_indices(length)]
    return np.percentile(samples, BACKGROUND_PERCENTILE, axis=0)


# Sample positions depend only on the scan line length, so they are built once
# per length: two channels on every row of every detection reuse them.
_BACKGROUND_INDICES = {}


def _background_indices(length):
    indices = _BACKGROUND_INDICES.get(length)
    if indices is None:
        base = np.arange(length, dtype=np.int64)
        offsets = np.asarray(BACKGROUND_OFFSETS, dtype=np.int64)[:, None]
        indices = np.clip(base[None, :] + offsets, 0, length - 1)
        if len(_BACKGROUND_INDICES) >= 8:
            _BACKGROUND_INDICES.clear()
        _BACKGROUND_INDICES[length] = indices
    return indices


def _scan_candidates(signal, min_contrast, redness=None):
    """Stripe-like peaks of one scan line, strongest first."""

    middle = signal[1:-1]
    above = (
        (middle >= signal[:-2])
        & (middle > signal[2:])
        & (middle >= min_contrast)
    )
    indices = np.flatnonzero(above) + 1
    if indices.size == 0:
        return []
    order = indices[np.argsort(-signal[indices], kind="stable")]
    kept = []
    for index in order:
        index = int(index)
        if any(abs(index - other) < CANDIDATE_SEPARATION for other in kept):
            continue
        kept.append(index)
        if len(kept) >= MAX_CANDIDATES:
            break
    candidates = []
    for index in kept:
        candidate = _stripe_peak(signal, index)
        if candidate is None:
            continue
        if redness is not None:
            centre = int(round(candidate["position"]))
            lo, hi = max(0, centre - 1), min(redness.size, centre + 2)
            if float(np.max(redness[lo:hi])) < MIN_REDNESS_CONTRAST:
                continue
        candidates.append(candidate)
    return candidates


def _stripe_peak(signal, peak_index):
    """Sub-pixel centre, contrast and half-height width of one peak.

    The signal combines the background-subtracted red channel and the
    background-subtracted redness, so the same threshold works on white, grey
    and yellow backgrounds where the line looks pink, red or orange.  A peak
    whose half-height run is not a thin stripe is an object edge, not the line.
    """

    peak = float(signal[peak_index])
    if not math.isfinite(peak) or peak <= 0.0:
        return None
    half = 0.5 * peak
    left = peak_index
    while (
        left > 0
        and peak_index - left < CENTROID_HALF
        and signal[left - 1] > half
    ):
        left -= 1
    right = peak_index
    while (
        right < signal.size - 1
        and right - peak_index < CENTROID_HALF
        and signal[right + 1] > half
    ):
        right += 1
    width = right - left + 1
    if width < MIN_STRIPE_WIDTH or width > MAX_STRIPE_WIDTH:
        return None
    # The weight is the intensity above the half-height line, not the raw
    # intensity: a hard cut-off at half the peak pulls the centre towards the
    # side with one more pixel when the line centre falls between two pixels.
    window = signal[left : right + 1]
    weights = window - half
    positions = np.arange(left, right + 1, dtype=np.float64)
    position = float(np.sum(positions * weights) / np.sum(weights))
    return {"position": position, "score": peak, "width": float(width)}


def _best_path(lines, max_step=float("inf")):
    """Best chain of one candidate per scan line, by dynamic programming.

    The value of a chain is the summed contrast minus a cost for every skipped
    scan line and for the distance between neighbouring points.  The distance
    cost is linear, so a step of a part edge is followed when the stripe
    continues on the other side, while a jump to an unrelated object far away
    does not pay for itself.
    """

    totals = []
    back = []
    best_total = float("-inf")
    best_end = None
    for scanline, candidates in enumerate(lines):
        row_totals = []
        row_back = []
        for candidate in candidates:
            best_previous = 0.0
            previous = None
            for earlier in range(max(0, scanline - MAX_GAP), scanline):
                gap_cost = GAP_COST * (scanline - earlier - 1)
                for index, total in enumerate(totals[earlier]):
                    step = abs(
                        candidate["position"] - lines[earlier][index]["position"]
                    )
                    if step > max_step:
                        continue
                    value = total - gap_cost - POSITION_COST * step
                    if value > best_previous:
                        best_previous = value
                        previous = (earlier, index)
            row_totals.append(best_previous + candidate["score"])
            row_back.append(previous)
        totals.append(row_totals)
        back.append(row_back)
        for index, total in enumerate(row_totals):
            if total > best_total:
                best_total = total
                best_end = (scanline, index)
    path = []
    while best_end is not None:
        scanline, index = best_end
        path.append((scanline, lines[scanline][index]))
        best_end = back[scanline][index]
    path.reverse()
    return path


def _long_runs(path):
    """Drop runs of the path that are too short to be the stripe.

    A run breaks where the line position jumps by more than ``RUN_JUMP``, for
    example onto an object edge.  A genuine step at a part edge leaves two long
    runs and is kept; a detour of a few scan lines is not.
    """

    runs = []
    current = []
    for item in path:
        if current and abs(item[1]["position"] - current[-1][1]["position"]) > RUN_JUMP:
            runs.append(current)
            current = []
        current.append(item)
    if current:
        runs.append(current)
    return [
        item
        for run in runs
        if len(run) >= MIN_RUN_POINTS
        for item in run
    ]


def _has_second_line(candidates, chosen, band):
    """Whether another stripe-like peak sits near the chosen one."""

    separation = max(SECOND_SEPARATION, 1.5 * chosen["width"])
    for candidate in candidates:
        if candidate is chosen:
            continue
        distance = abs(candidate["position"] - chosen["position"])
        if distance < separation or distance > band:
            continue
        if candidate["score"] >= SECOND_HEIGHT_SHARE * chosen["score"]:
            return True
    return False


def pixel_rays(points_px, intrinsic, distortion):
    """Unit camera-frame rays of pixels, undoing the Brown-Conrady lens model.

    ``intrinsic`` holds ``fx, fy, cx, cy``.  ``distortion`` is the OpenCV order
    ``k1, k2, p1, p2, k3`` and may be all zero; the six-coefficient radial
    denominator of ``BROWN_CONRADY_K6`` is accepted as the eight-value order
    ``k1, k2, p1, p2, k3, k4, k5, k6``.  The model is inverted by fixed-point
    iteration in numpy, about as OpenCV's ``undistortPoints`` does it.
    """

    pixels = np.asarray(points_px, dtype=np.float64).reshape(-1, 2)
    fx, fy, cx, cy = _intrinsic_values(intrinsic)
    coefficients = _distortion_values(distortion)
    xd = (pixels[:, 0] - cx) / fx
    yd = (pixels[:, 1] - cy) / fy
    x = xd.copy()
    y = yd.copy()
    for _ in range(20):
        distorted_x, distorted_y = _distort(x, y, coefficients)
        x = x - (distorted_x - xd)
        y = y - (distorted_y - yd)
    rays = np.stack((x, y, np.ones_like(x)), axis=1)
    norms = np.linalg.norm(rays, axis=1, keepdims=True)
    return rays / norms


def project_points(points_c, intrinsic, distortion):
    """Pixels of camera-frame points; points at or behind the camera are NaN."""

    points = np.asarray(points_c, dtype=np.float64).reshape(-1, 3)
    fx, fy, cx, cy = _intrinsic_values(intrinsic)
    coefficients = _distortion_values(distortion)
    result = np.full((points.shape[0], 2), np.nan, dtype=np.float64)
    depth = points[:, 2]
    front = depth > 0.0
    if not np.any(front):
        return result
    x = points[front, 0] / depth[front]
    y = points[front, 1] / depth[front]
    distorted_x, distorted_y = _distort(x, y, coefficients)
    result[front, 0] = fx * distorted_x + cx
    result[front, 1] = fy * distorted_y + cy
    return result


def intersect_plane(rays, plane):
    """Points where camera-frame rays meet a plane; parallel rays give NaN."""
    directions = np.asarray(rays, dtype=np.float64).reshape(-1, 3)
    values = _plane_values(plane)
    normal = values[:3]
    distance = values[3]
    denominator = directions @ normal
    points = np.full(directions.shape, np.nan, dtype=np.float64)
    usable = np.abs(denominator) > 1e-9
    if np.any(usable):
        scale = distance / denominator[usable]
        points[usable] = directions[usable] * scale[:, None]
    return points


def target_plane(camera_to_target):
    """The ``z = 0`` plane of a target pose as ``[nx, ny, nz, d]``.

    ``camera_to_target`` is a 4 x 4 target-frame-to-camera transform, the
    ``camera_to_target`` of a ``CharucoObservation.v1`` or a dot grid
    observation.  The normal is oriented so that ``d >= 0``.
    """

    transform = np.asarray(camera_to_target, dtype=np.float64)
    if transform.shape != (4, 4) or not np.all(np.isfinite(transform)):
        raise LaserError("LASER_PLANE_DEGENERATE")
    normal = transform[:3, 2]
    length = float(np.linalg.norm(normal))
    if not math.isfinite(length) or length < 1e-9:
        raise LaserError("LASER_PLANE_DEGENERATE")
    normal = normal / length
    distance = float(normal @ transform[:3, 3])
    if distance < 0.0:
        normal = -normal
        distance = -distance
    return np.array([normal[0], normal[1], normal[2], distance], dtype=np.float64)


def fit_plane(points, iterations=3, reject_sigma=3.0):
    """Least-squares plane with iterative outlier rejection.

    The plane is fitted by SVD, its normal oriented so that ``d >= 0``, and
    points further than ``reject_sigma`` robust standard deviations are
    dropped.  Fewer than 50 remaining points, or a cloud that is (nearly)
    collinear - which is what a line measured at one single height gives -
    raises ``LaserError("LASER_PLANE_DEGENERATE")``.
    """

    cloud = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    cloud = cloud[np.all(np.isfinite(cloud), axis=1)]
    inliers = cloud
    for _ in range(max(1, int(iterations))):
        if inliers.shape[0] < MIN_PLANE_POINTS:
            raise LaserError("LASER_PLANE_DEGENERATE")
        centroid = inliers.mean(axis=0)
        _, singular, vectors = np.linalg.svd(inliers - centroid, full_matrices=False)
        if singular[0] <= 1e-12:
            raise LaserError("LASER_PLANE_DEGENERATE")
        if (
            singular[1] < COLLINEAR_SHARE * singular[0]
            and singular[2] < COLLINEAR_SHARE * singular[0]
        ):
            raise LaserError("LASER_PLANE_DEGENERATE")
        normal = vectors[2]
        residual = np.abs((inliers - centroid) @ normal)
        median = float(np.median(residual))
        sigma = 1.4826 * float(np.median(np.abs(residual - median)))
        sigma = max(sigma, RESIDUAL_FLOOR_M)
        keep = residual <= reject_sigma * sigma
        if np.all(keep):
            break
        inliers = inliers[keep]
    if inliers.shape[0] < MIN_PLANE_POINTS:
        raise LaserError("LASER_PLANE_DEGENERATE")
    centroid = inliers.mean(axis=0)
    _, singular, vectors = np.linalg.svd(inliers - centroid, full_matrices=False)
    if singular[0] <= 1e-12:
        raise LaserError("LASER_PLANE_DEGENERATE")
    if (
        singular[1] < COLLINEAR_SHARE * singular[0]
        and singular[2] < COLLINEAR_SHARE * singular[0]
    ):
        raise LaserError("LASER_PLANE_DEGENERATE")
    normal = vectors[2]
    distance = float(normal @ centroid)
    if distance < 0.0:
        normal = -normal
        distance = -distance
    residual = np.abs((inliers - centroid) @ normal)
    rms = float(np.sqrt(np.mean(residual * residual)))
    return {
        "plane": np.array(
            [normal[0], normal[1], normal[2], distance], dtype=np.float64
        ),
        "rms_m": rms,
        "count": int(inliers.shape[0]),
        "rejected": int(cloud.shape[0] - inliers.shape[0]),
    }


def triangulate(points_px, intrinsic, distortion, plane):
    """Camera-frame points of pixels on a known laser plane."""
    return intersect_plane(
        pixel_rays(points_px, intrinsic, distortion), plane
    )


def split_segments(points_px, jump_px=4.0, min_length=10):
    """Index runs of consecutive scan lines with a steady line position.

    The scan direction is inferred from the spread of the points, so both a
    vertical and a horizontal line work.  A step larger than ``jump_px`` - the
    line on a part top displaced against the line on the plate - starts a new
    run.  Runs shorter than ``min_length`` are left out.
    """

    points = np.asarray(points_px, dtype=np.float64).reshape(-1, 2)
    count = points.shape[0]
    if count < 2:
        return []
    spread = points.max(axis=0) - points.min(axis=0)
    positions = points[:, 0] if spread[1] >= spread[0] else points[:, 1]
    segments = []
    start = 0
    for index in range(1, count):
        if abs(float(positions[index] - positions[index - 1])) >= float(jump_px):
            if index - start >= int(min_length):
                segments.append(list(range(start, index)))
            start = index
    if count - start >= int(min_length):
        segments.append(list(range(start, count)))
    return segments


def axis_surface_offset(plane, surface_point, axis):
    """Signed distance from a surface point to the laser line on that surface.

    The surface goes through ``surface_point`` and is perpendicular to the
    unit ``axis`` (the tool axis in the camera frame).  The result is measured
    on that surface, across ``axis``, from the point to the line where the
    laser plane meets the surface:

        (n . P - d) / sqrt(1 - (n . a)^2)

    It is how far the laser line runs beside the cup axis at the height of the
    surface point, in metres.  An axis parallel to the plane normal leaves no
    line direction and raises ``LaserError("LASER_PLANE_DEGENERATE")``.
    """

    values = _plane_values(plane)
    normal = values[:3]
    distance = values[3]
    direction = np.asarray(axis, dtype=np.float64).reshape(3)
    direction_length = float(np.linalg.norm(direction))
    if not math.isfinite(direction_length) or direction_length < 1e-9:
        raise LaserError("LASER_PLANE_DEGENERATE")
    direction = direction / direction_length
    point = np.asarray(surface_point, dtype=np.float64).reshape(3)
    cosine = float(normal @ direction)
    denominator = 1.0 - cosine * cosine
    if denominator <= 1e-12:
        raise LaserError("LASER_PLANE_DEGENERATE")
    return float((normal @ point - distance) / math.sqrt(denominator))


def _intrinsic_values(intrinsic):
    try:
        fx = float(intrinsic["fx"])
        fy = float(intrinsic["fy"])
        cx = float(intrinsic["cx"])
        cy = float(intrinsic["cy"])
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError("Intrinsic values fx, fy, cx and cy are required") from error
    if not all(math.isfinite(value) for value in (fx, fy, cx, cy)):
        raise ValueError("Intrinsic values must be finite")
    if fx == 0.0 or fy == 0.0:
        raise ValueError("Focal lengths must be non-zero")
    return fx, fy, cx, cy


def _distortion_values(distortion):
    """The eight Brown-Conrady coefficients in OpenCV order, zero padded."""

    if distortion is None:
        return np.zeros(8, dtype=np.float64)
    values = np.asarray(distortion, dtype=np.float64).reshape(-1)
    coefficients = np.zeros(8, dtype=np.float64)
    count = min(values.size, coefficients.size)
    coefficients[:count] = values[:count]
    if not np.all(np.isfinite(coefficients)):
        raise ValueError("Distortion coefficients must be finite")
    return coefficients


def _distort(x, y, coefficients):
    """Apply the Brown-Conrady model in OpenCV coefficient order."""

    k1, k2, p1, p2, k3, k4, k5, k6 = coefficients
    r2 = x * x + y * y
    numerator = 1.0 + k1 * r2 + k2 * r2 * r2 + k3 * r2 * r2 * r2
    denominator = 1.0 + k4 * r2 + k5 * r2 * r2 + k6 * r2 * r2 * r2
    radial = numerator / denominator
    distorted_x = x * radial + 2.0 * p1 * x * y + p2 * (r2 + 2.0 * x * x)
    distorted_y = y * radial + p1 * (r2 + 2.0 * y * y) + 2.0 * p2 * x * y
    return distorted_x, distorted_y


def _plane_values(plane):
    values = np.asarray(plane, dtype=np.float64).reshape(-1)
    if values.size != 4 or not np.all(np.isfinite(values)):
        raise ValueError("A plane is [nx, ny, nz, d] with finite values")
    normal = values[:3]
    length = float(np.linalg.norm(normal))
    if not math.isfinite(length) or length < 1e-12:
        raise ValueError("A plane normal must be non-zero")
    return np.array(
        [
            normal[0] / length,
            normal[1] / length,
            normal[2] / length,
            values[3] / length,
        ],
        dtype=np.float64,
    )
