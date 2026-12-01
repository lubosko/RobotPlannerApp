"""Deterministic RGB-D part detection for separated, planar workpieces."""

from __future__ import annotations

from dataclasses import dataclass, asdict, field
import json
import math
from pathlib import Path

import numpy as np

from .bundle import load_depth, read_report
from .lens import bundle_distortion, normalized_ray


class RgbdError(RuntimeError):
    def __init__(self, code: str):
        super().__init__(code)
        self.code = code


@dataclass(frozen=True)
class PartCandidate:
    candidate_id: str
    centroid_px: list[float]
    bbox_px: list[int]
    position_camera_m: list[float]
    position_base_m: list[float]
    orientation_xyzw: list[float]
    dimensions_m: list[float]
    point_count: int
    confidence: float
    # True when the component touches the image border or the border of the
    # grown analysis window, so its measured size is the size of the visible
    # piece and never the whole part.  A part lying across the detection region
    # border but seen whole in the grown window is not clipped (T-044).
    clipped: bool = False
    # Equivalent diameter of the silhouette with its enclosed depth holes filled.
    # The axis aligned extents above are dominated by depth noise on clear parts.
    footprint_diameter_m: float = 0.0
    # The two side lengths of the minimum area enclosing rectangle of the
    # object's filled silhouette, longer first, in metres at the candidate's
    # depth.  Unlike ``dimensions_m`` this does not grow when a rectangular part
    # lies at an angle to the image axes (T-032).
    footprint_m: list[float] = field(default_factory=list)
    # Direction of the long side of that rectangle in the image frame, radians.
    footprint_angle_rad: float = 0.0
    # False when the footprint is nearly square (a round or square part): the
    # long side is then a noise direction and ``orientation_xyzw`` keeps the
    # principal axis of the pixels, which is what the detector always returned.
    orientation_meaningful: bool = True
    # Area of the filled silhouette in pixels, and the share of it that carries
    # a depth measurement.  The ratio separates a part with large openings from
    # a solid one.
    filled_area_px: int = 0
    depth_ratio: float = 0.0
    # The four corners of the minimum area rectangle in image pixels, in order
    # around it, so the region picker can draw the outline of the part instead
    # of an axis aligned box that is much larger for a part lying at an angle
    # (T-049).  Computed from the same fit as ``footprint_m``; empty when the
    # fit is degenerate.
    outline_px: list[list[float]] = field(default_factory=list)
    # The part's visible silhouette in image pixels: the convex hull of
    # ``outline_px`` and that outline projected to the plate (T-050).  A tall
    # part off the image centre shows a side wall between its top and the base,
    # and the wall belongs to the part; the picker keeps drawing the top
    # ``outline_px``, this larger polygon is what the fragment rule reads.
    silhouette_px: list[list[float]] = field(default_factory=list)
    # True when the measurements above (footprint, centre, pick point, height,
    # diameter) were taken on the object's top-face pixels only, because the
    # object is tall enough to show the camera a side wall (T-052).  False when
    # they were taken on every measured pixel, as before.
    top_face_only: bool = False

    def value(self):
        return asdict(self)


def _matrix(value, rows, columns):
    array = np.asarray(value, dtype=float)
    if array.shape != (rows, columns) or not np.isfinite(array).all():
        raise RgbdError("CALIBRATION_MATRIX_INVALID")
    return array


def validate_transform(value):
    transform = _matrix(value, 4, 4)
    if not np.allclose(transform[3], [0, 0, 0, 1], atol=1e-6):
        raise RgbdError("CALIBRATION_MATRIX_INVALID")
    rotation = transform[:3, :3]
    if not np.allclose(rotation @ rotation.T, np.eye(3), atol=2e-3):
        raise RgbdError("CALIBRATION_ROTATION_INVALID")
    if not math.isclose(float(np.linalg.det(rotation)), 1.0, abs_tol=2e-3):
        raise RgbdError("CALIBRATION_ROTATION_INVALID")
    return transform


def _support_plane(values_m, valid, x0, y0, fx, fy, cx, cy):
    """Fit the dominant camera-space plane without assuming constant depth."""
    rows, columns = np.nonzero(valid)
    if len(rows) < 100:
        raise RgbdError("RGBD_SUPPORT_PLANE_UNCERTAIN")
    step = max(1, len(rows) // 6000)
    rows, columns = rows[::step], columns[::step]
    z = values_m[rows, columns]
    points = np.column_stack(
        (((columns + x0 - cx) / fx) * z, ((rows + y0 - cy) / fy) * z, z)
    )
    rng = np.random.default_rng(17)
    best = np.zeros(len(points), dtype=bool)
    for _ in range(100):
        indices = rng.choice(len(points), size=3, replace=False)
        first, second, third = points[indices]
        normal = np.cross(second - first, third - first)
        norm = float(np.linalg.norm(normal))
        if norm < 1e-9:
            continue
        normal /= norm
        inliers = np.abs((points - first) @ normal) < 0.004
        if int(np.count_nonzero(inliers)) > int(np.count_nonzero(best)):
            best = inliers
    if float(np.mean(best)) < 0.55:
        raise RgbdError("RGBD_SUPPORT_PLANE_UNCERTAIN")
    support = points[best]
    center = np.mean(support, axis=0)
    _, _, vectors = np.linalg.svd(support - center, full_matrices=False)
    normal = vectors[-1]
    if float(normal @ center) > 0:
        normal = -normal
    offset = -float(normal @ center)
    residual = np.abs(points @ normal + offset)
    final_inliers = residual < 0.005
    if float(np.mean(final_inliers)) < 0.55:
        raise RgbdError("RGBD_SUPPORT_PLANE_UNCERTAIN")
    noise_m = float(np.quantile(residual[final_inliers], 0.95))
    return np.r_[normal, offset], float(np.median(support[:, 2])), noise_m


def _read_bundle(bundle: Path):
    """Depth, millimetres per stored unit and pinhole intrinsics of one bundle.

    Both bundle formats are read through ``bundle.py``: a ``uint16`` map comes
    back unchanged, a ``float32`` map in millimetres with NaN, infinities and
    negative values already replaced by 0, so ``raw > 0`` marks measured pixels
    and ``raw * scale_mm`` is millimetres for both.  The error codes and the
    returned tuple are unchanged from the pre-v2 reader, so every existing
    bundle keeps its result.
    """

    try:
        report = read_report(bundle)
        raw, scale_mm = load_depth(bundle, report)
    except (OSError, ValueError, json.JSONDecodeError) as error:
        raise RgbdError("RGBD_BUNDLE_INVALID") from error
    if raw.ndim != 2 or not np.any(raw > 0):
        raise RgbdError("RGBD_DEPTH_EMPTY")
    if not 0 < scale_mm < 100:
        raise RgbdError("RGBD_DEPTH_SCALE_INVALID")
    intrinsics = report.get("projection_intrinsic") or (
        (report.get("intrinsics") or {}).get("depth_intrinsic") or {}
    )
    try:
        fx, fy = float(intrinsics["fx"]), float(intrinsics["fy"])
        cx, cy = float(intrinsics["cx"]), float(intrinsics["cy"])
    except (KeyError, TypeError, ValueError) as error:
        raise RgbdError("RGBD_INTRINSICS_MISSING") from error
    if min(fx, fy) <= 0:
        raise RgbdError("RGBD_INTRINSICS_INVALID")
    return raw, scale_mm, (fx, fy, cx, cy)


# The detection region selects parts, it does not cut them (T-044).  The
# segmentation runs on the region grown by this many millimetres at the plate,
# clamped to the image, and a part counts when the centre of its footprint lies
# inside the region.  The cell's longest part is the 96 mm box, so half of it
# plus a little is enough to see a straddling part whole.  The margin is a
# parameter of ``detect_parts``; ``foreground_map`` only grows when asked, so
# its other callers keep their exact window.
DETECTION_REGION_MARGIN_MM = 60.0
# The plane of the drawn region replaces the plane of the grown window when its
# noise is below this share of the grown window's noise (2026-10-22, chips:
# 1.3 mm against 4.4 mm; crowded caps 1825078a: 2.2 mm against 1.7 mm).
REGION_PLANE_NOISE_SHARE = 0.8


def _region_pixels(region, width, height):
    if (
        len(region) != 4
        or any(not isinstance(value, (int, float)) for value in region)
        or min(region) < 0
        or region[0] + region[2] > 1
        or region[1] + region[3] > 1
    ):
        raise RgbdError("DETECTION_REGION_INVALID")
    x0, y0 = int(region[0] * width), int(region[1] * height)
    x1, y1 = int((region[0] + region[2]) * width), int((region[1] + region[3]) * height)
    return x0, y0, x1, y1


def _validate_margin_mm(margin_mm) -> float:
    if (
        isinstance(margin_mm, bool)
        or not isinstance(margin_mm, (int, float))
        or not math.isfinite(float(margin_mm))
        or margin_mm < 0
    ):
        raise RgbdError("DETECTION_MARGIN_INVALID")
    return float(margin_mm)


def _plate_depth_m(raw, scale_mm, window) -> float:
    """Median of the measured depth in a window, for converting a margin to pixels.

    The plate is the majority of the detection region, so its median is a
    usable plate depth even before the plane is fitted.  Zero means the window
    holds no measurement and the margin cannot be converted.
    """

    x0, y0, x1, y1 = window
    values = raw[y0:y1, x0:x1]
    measured = values[values > 0]
    if measured.size == 0:
        return 0.0
    return float(np.median(measured)) * float(scale_mm) / 1000.0


def _grown_window(region, width, height, margin_mm, depth_m, fx, fy):
    """The pixel window the segmentation runs on: the region plus a margin.

    The margin is in millimetres at ``depth_m`` and is converted separately for
    each axis with that axis's focal length, then clamped to the image.  Returns
    the ``(x0, y0, x1, y1)`` window and the ``(margin_x, margin_y)`` it came
    from, in pixels before clamping.
    """

    x0, y0, x1, y1 = _region_pixels(region, width, height)
    if margin_mm <= 0 or depth_m <= 0:
        return (x0, y0, x1, y1), (0.0, 0.0)
    margin_x = margin_mm / 1000.0 * float(fx) / depth_m
    margin_y = margin_mm / 1000.0 * float(fy) / depth_m
    return (
        max(0, int(math.floor(x0 - margin_x))),
        max(0, int(math.floor(y0 - margin_y))),
        min(width, int(math.ceil(x1 + margin_x))),
        min(height, int(math.ceil(y1 + margin_y))),
    ), (margin_x, margin_y)


def _segment_window(
    raw,
    scale_mm,
    fx,
    fy,
    cx,
    cy,
    window,
    minimum_height_mm,
    plane=None,
):
    """Segment one pixel window, optionally against a plane fitted elsewhere.

    ``plane`` is ``(normal_and_offset, plate_depth_m, noise_m)`` from a previous
    fit; the caller uses it when the grown window lets the RANSAC plane fail
    where the plain region succeeded.
    """

    x0, y0, x1, y1 = window
    valid = raw[y0:y1, x0:x1] > 0
    values_m = raw[y0:y1, x0:x1].astype(float) * scale_mm / 1000.0
    if float(np.mean(valid)) < 0.35:
        raise RgbdError("RGBD_DEPTH_QUALITY_LOW")
    if plane is None:
        plane, plane_depth_m, noise_m = _support_plane(
            values_m, valid, x0, y0, fx, fy, cx, cy
        )
    else:
        plane, plane_depth_m, noise_m = plane
    rows, columns = np.indices(values_m.shape)
    camera_x = ((columns + x0 - cx) / fx) * values_m
    camera_y = ((rows + y0 - cy) / fy) * values_m
    signed_height_m = (
        camera_x * plane[0] + camera_y * plane[1] + values_m * plane[2] + plane[3]
    )
    # An invalid depth pixel has no measured height.  The majority filter may
    # keep such a pixel alive because its neighbours are foreground, so the
    # valid mask is applied again: a pixel without depth is never a part.
    foreground = valid & _majority_filter(
        valid & (signed_height_m > max(float(minimum_height_mm) / 1000.0, 3.0 * noise_m))
    )
    return {
        "origin": [x0, y0],
        "raw": raw,
        "scale_mm": scale_mm,
        "fx": fx,
        "fy": fy,
        "cx": cx,
        "cy": cy,
        "values_m": values_m,
        "valid": valid,
        "signed_height_m": signed_height_m,
        "foreground": foreground,
        "plane": plane,
        "plane_depth_m": plane_depth_m,
        "noise_m": noise_m,
    }


def foreground_map(
    bundle: Path,
    region: list[float] | None = None,
    minimum_height_mm: float = 4.0,
    margin_mm: float = 0.0,
) -> dict:
    """Segment one bundle exactly as the detector does and return the foreground mask.

    The mask lets the appearance comparison ignore everything that is not the
    part.  A learned sample and a live candidate are then cropped with the same
    rule, so both crops contain the part and nothing else.

    ``margin_mm`` grows the segmented window by that many millimetres at the
    plate, clamped to the image (T-044); ``detect_parts`` asks for its default
    margin, the other callers leave it at zero and keep their window.  The
    plane is fitted on the grown window and on the plain region, and the fit
    with the lower noise segments the grown window (2026-10-22); a plane from
    the plain region is reported in ``plane_fallback`` and ``plane_region``.
    The caller's ``region`` is
    returned unchanged in ``region``; ``window`` is the pixel window that was
    actually segmented.
    """

    raw, scale_mm, (fx, fy, cx, cy) = _read_bundle(bundle)
    height, width = raw.shape
    region = [float(value) for value in region] if region is not None else [0.05, 0.05, 0.9, 0.9]
    margin_mm = _validate_margin_mm(margin_mm)
    plain = _region_pixels(region, width, height)
    window, margin_px = _grown_window(
        region, width, height, margin_mm, _plate_depth_m(raw, scale_mm, plain), fx, fy
    )
    grown = tuple(window) != tuple(plain)
    plane_fallback = False
    if grown and margin_mm > 0:
        # Two planes are fitted, on the region the operator drew on the plate
        # and on the grown window, and the one with the lower noise segments
        # the grown window (2026-10-22).  Before, the grown window always came
        # first: with the camera 19.4 cm above the plate the 60 mm margin
        # covered almost the whole image including the plate's raised frame,
        # the plane noise rose from 1.3 mm to 4.4 mm, the foreground threshold
        # (three times the noise) to 13 mm, and the 9 mm disc of a chip
        # vanished, leaving its 13.5 mm boss as the part.  A region crowded
        # with parts is the opposite case (1825078a: 2.2 mm in the region,
        # 1.7 mm grown), so neither window wins always.  ``plane_fallback``
        # keeps its meaning: the plane came from the plain region.
        fits = {}
        for name, pixels in (("grown", window), ("region", plain)):
            try:
                fits[name] = _segment_window(
                    raw, scale_mm, fx, fy, cx, cy, pixels, minimum_height_mm
                )
            except RgbdError as error:
                if error.code != "RGBD_SUPPORT_PLANE_UNCERTAIN":
                    raise
        if not fits:
            raise RgbdError("RGBD_SUPPORT_PLANE_UNCERTAIN")
        # The grown window stays the default, as before; the region's plane
        # takes over only when it is clearly calmer, so two equally good fits
        # do not flip the result on a rounding difference.
        chosen = "grown" if "grown" in fits else "region"
        if (
            "grown" in fits
            and "region" in fits
            and fits["region"]["noise_m"] < REGION_PLANE_NOISE_SHARE * fits["grown"]["noise_m"]
        ):
            chosen = "region"
        if chosen == "grown":
            mapping = fits["grown"]
        else:
            fitted = fits["region"]
            mapping = _segment_window(
                raw,
                scale_mm,
                fx,
                fy,
                cx,
                cy,
                window,
                minimum_height_mm,
                plane=(fitted["plane"], fitted["plane_depth_m"], fitted["noise_m"]),
            )
            plane_fallback = True
    else:
        mapping = _segment_window(
            raw, scale_mm, fx, fy, cx, cy, window, minimum_height_mm
        )
    mapping.update(
        {
            "region": region,
            "window": [int(value) for value in window],
            "margin_mm": margin_mm,
            "margin_px": [float(margin_px[0]), float(margin_px[1])],
            "plane_fallback": plane_fallback,
            "plane_region": "grown" if grown and not plane_fallback else "region",
        }
    )
    return mapping


def _filled_footprint(pixels):
    """Boolean silhouette of one component with its enclosed holes filled.

    The result is indexed in the component's own bounding box, so
    ``pixels[:, 0].min()`` and ``pixels[:, 1].min()`` give its origin.  A clear
    plastic part returns no depth over parts of its top face, which punches
    holes into the silhouette.  Those holes are not part outline, so the
    equivalent diameter and the enclosing rectangle are measured on the filled
    silhouette.
    """
    y0, x0 = int(pixels[:, 0].min()), int(pixels[:, 1].min())
    height = int(pixels[:, 0].max()) - y0 + 1
    width = int(pixels[:, 1].max()) - x0 + 1
    # One pixel of background around the component, so the flood always has an
    # outside to start from even when the component fills its own bounding box.
    own = np.zeros((height + 2, width + 2), dtype=bool)
    own[pixels[:, 0] - y0 + 1, pixels[:, 1] - x0 + 1] = True
    outside = ~own
    stack = [(0, 0)]
    while stack:
        y, x = stack.pop()
        if not outside[y, x]:
            continue
        outside[y, x] = False
        for next_y, next_x in ((y - 1, x), (y + 1, x), (y, x - 1), (y, x + 1)):
            if 0 <= next_y < height + 2 and 0 <= next_x < width + 2 and outside[next_y, next_x]:
                stack.append((next_y, next_x))
    # What the flood could not reach is a hole inside the component.
    return (own | outside)[1:-1, 1:-1]


def _filled_area(pixels) -> int:
    """Area of one component with its enclosed holes filled."""
    return int(np.count_nonzero(_filled_footprint(pixels)))


def _diameter_from_area(area, z, fx, fy) -> float:
    """Diameter of the disc with the same area, in metres."""
    if area <= 0:
        return 0.0
    return 2.0 * math.sqrt(area / math.pi) * z * 2.0 / (fx + fy)


def _equivalent_diameter_m(pixels, z, fx, fy) -> float:
    """Diameter of the disc with the same filled area, in metres."""
    return _diameter_from_area(_filled_area(pixels), z, fx, fy)


def _convex_hull(points):
    """Vertices of the convex hull of ``points`` in counter-clockwise order.

    Andrew's monotone chain; collinear points are dropped, which is what the
    rotating calipers below need.
    """
    unique = sorted(set(map(tuple, np.round(points, 9).tolist())))
    if len(unique) <= 2:
        return np.asarray(unique, dtype=float)

    def cross(origin, first, second):
        return (first[0] - origin[0]) * (second[1] - origin[1]) - (
            first[1] - origin[1]
        ) * (second[0] - origin[0])

    lower = []
    for point in unique:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], point) <= 0:
            lower.pop()
        lower.append(point)
    upper = []
    for point in reversed(unique):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], point) <= 0:
            upper.pop()
        upper.append(point)
    return np.asarray(lower[:-1] + upper[:-1], dtype=float)


def _minimum_area_rectangle(pixels, z, fx, fy):
    """Minimum area enclosing rectangle of pixel coordinates, in metres.

    ``pixels`` are ``[y, x]`` pairs in the image frame.  The two axes are scaled
    to metres at depth ``z`` before the rectangle is fitted, so the sides and
    the angle are the metric ones, not the pixel ones.  Returns
    ``(long_m, short_m, angle_rad, centre_x_px, centre_y_px)`` where ``angle_rad``
    is the direction of the long side in the image frame and the centre is a
    pixel position, so the caller can project the grasp point at the part's
    depth.  ``_fitted_rectangle`` adds the pixel corners of the same rectangle.
    """
    long_m, short_m, angle, centre_x, centre_y, _ = _fitted_rectangle(
        pixels, z, fx, fy
    )
    return long_m, short_m, angle, centre_x, centre_y


def _fitted_rectangle(pixels, z, fx, fy):
    """Minimum area enclosing rectangle of pixel coordinates, with its corners.

    The body of ``_minimum_area_rectangle``.  Returns the same five values and,
    as a sixth, the four corners of the rectangle in image pixels, in order
    around it.  The corners come from the same metric fit by mapping them back
    with ``fx``, ``fy`` and ``z``, exactly as the centre is mapped back, so the
    caller draws the fitted rectangle instead of fitting another one (T-049).
    The list is empty when the fit is degenerate.
    """
    xs = pixels[:, 1].astype(float)
    ys = pixels[:, 0].astype(float)
    mean_x = float(xs.mean())
    mean_y = float(ys.mean())
    scale_x = z / fx
    scale_y = z / fy
    metric = np.column_stack(((xs - mean_x) * scale_x, (ys - mean_y) * scale_y))
    hull = _convex_hull(metric)
    if len(hull) < 2:
        return 0.0, 0.0, 0.0, mean_x, mean_y, []
    best = None
    for index in range(len(hull)):
        edge = hull[(index + 1) % len(hull)] - hull[index]
        norm = float(np.linalg.norm(edge))
        if norm < 1e-12:
            continue
        axis = edge / norm
        normal = np.array([-axis[1], axis[0]])
        along = hull @ axis
        across = hull @ normal
        width = float(along.max() - along.min())
        height = float(across.max() - across.min())
        area = width * height
        if best is None or area < best[0] - 1e-12:
            centre = axis * (0.5 * (along.max() + along.min())) + normal * (
                0.5 * (across.max() + across.min())
            )
            best = (area, width, height, centre, axis)
    _, width, height, centre, axis = best
    if height > width:
        width, height = height, width
        # The long side turned by a quarter turn; both describe the same line.
        axis = np.array([-axis[1], axis[0]])
    normal = np.array([-axis[1], axis[0]])
    half_long = 0.5 * width
    half_short = 0.5 * height
    outline = []
    for long_sign, short_sign in ((1, 1), (1, -1), (-1, -1), (-1, 1)):
        corner = (
            centre
            + axis * (long_sign * half_long)
            + normal * (short_sign * half_short)
        )
        outline.append(
            (
                mean_x + float(corner[0]) / scale_x,
                mean_y + float(corner[1]) / scale_y,
            )
        )
    # A metric direction (dx, dy) is the pixel direction (dx * fx, dy * fy) / z.
    angle = math.atan2(float(axis[1]) * fy, float(axis[0]) * fx)
    centre_x = mean_x + float(centre[0]) / scale_x
    centre_y = mean_y + float(centre[1]) / scale_y
    return float(width), float(height), angle, centre_x, centre_y, outline


def _outline_value(outline):
    """Outline corners as plain JSON values, rounded to 0.1 px (T-049)."""

    return [[round(float(u), 1), round(float(v), 1)] for u, v in outline]


def _project_outline_to_plate(outline, z_top, plane_depth_m, cx, cy):
    """The outline's base on the plate, in image pixels (T-050).

    A top point at camera depth ``z_top`` and pixel ``(u, v)`` stands above the
    plate point with the same camera-space ``x`` and ``y``, which projects to
    ``c + (p - c) * z_top / D`` for ``D = plane_depth_m`` and the principal
    point ``c = (cx, cy)``.  A tall part off the image centre therefore shows
    its visible side wall between this base and the top outline.
    """

    if plane_depth_m <= 0:
        return [[float(u), float(v)] for u, v in outline]
    factor = float(z_top) / float(plane_depth_m)
    return [
        [float(cx) + (float(u) - float(cx)) * factor, float(cy) + (float(v) - float(cy)) * factor]
        for u, v in outline
    ]


def _silhouette_value(outline, z_top, plane_depth_m, cx, cy):
    """The part's silhouette as plain JSON values, rounded to 0.1 px (T-050).

    The silhouette is the convex hull of the top outline and its projection to
    the plate, so it covers the visible side walls as well as the top face.  A
    degenerate outline returns an empty list, exactly like ``outline_px``.
    """

    if len(outline) < 3:
        return []
    points = np.asarray(
        [[float(u), float(v)] for u, v in outline]
        + _project_outline_to_plate(outline, z_top, plane_depth_m, cx, cy),
        dtype=float,
    )
    hull = _convex_hull(points)
    if len(hull) < 3:
        return []
    return _outline_value(hull)


def _outline_mask(shape, silhouettes, origin):
    """Mask of the union of convex silhouette polygons, in the analysis window.

    ``silhouettes`` are the vertices of every object's visible silhouette in
    image pixels, in order around it, and ``origin`` is the ``(x0, y0)`` corner
    of the analysis window the mask covers.  A point inside a convex polygon
    lies on the same side of every edge, so four array comparisons rasterise a
    rectangle without a new dependency.  The polygons are the parts' tops plus
    the side walls they show (T-050); a leftover blob that lies inside one of
    them is a piece of that part (T-049).
    """

    x0, y0 = origin
    height, width = shape
    mask = np.zeros(shape, dtype=bool)
    for silhouette in silhouettes:
        if len(silhouette) < 3:
            continue
        points = [(float(u) - x0, float(v) - y0) for u, v in silhouette]
        left = max(0, int(math.floor(min(u for u, _ in points))))
        right = min(width, int(math.ceil(max(u for u, _ in points))) + 1)
        top = max(0, int(math.floor(min(v for _, v in points))))
        bottom = min(height, int(math.ceil(max(v for _, v in points))) + 1)
        if right <= left or bottom <= top:
            continue
        columns, rows = np.meshgrid(
            np.arange(left, right, dtype=float),
            np.arange(top, bottom, dtype=float),
        )
        sides = []
        for index in range(len(points)):
            ax, ay = points[index]
            bx, by = points[(index + 1) % len(points)]
            sides.append((columns - ax) * (by - ay) - (rows - ay) * (bx - ax))
        sides = np.stack(sides, axis=0)
        inside = np.all(sides >= 0.0, axis=0) | np.all(sides <= 0.0, axis=0)
        mask[top:bottom, left:right] |= inside
    return mask


def _label_mask(mask):
    """Four-connected labelling: integer labels and the number of components."""
    height, width = mask.shape
    labels = np.zeros((height, width), dtype=np.int32)
    count = 0
    for y, x in np.argwhere(mask):
        if labels[y, x]:
            continue
        count += 1
        labels[y, x] = count
        stack = [(int(y), int(x))]
        while stack:
            current_y, current_x = stack.pop()
            for next_y, next_x in (
                (current_y - 1, current_x),
                (current_y + 1, current_x),
                (current_y, current_x - 1),
                (current_y, current_x + 1),
            ):
                if (
                    0 <= next_y < height
                    and 0 <= next_x < width
                    and mask[next_y, next_x]
                    and not labels[next_y, next_x]
                ):
                    labels[next_y, next_x] = count
                    stack.append((next_y, next_x))
    return labels, count


def _label_pixels(labels, count):
    """Pixel arrays grouped by label, in the order the labels were assigned."""
    if count == 0:
        return []
    flat = labels.ravel()
    order = np.argsort(flat, kind="stable")
    sorted_labels = flat[order]
    starts = np.searchsorted(sorted_labels, np.arange(1, count + 1), side="left")
    ends = np.searchsorted(sorted_labels, np.arange(1, count + 1), side="right")
    groups = []
    for start, end in zip(starts, ends):
        if end <= start:
            groups.append(np.zeros((0, 2), dtype=int))
            continue
        groups.append(np.column_stack(np.unravel_index(order[start:end], labels.shape)))
    return groups


# A blob the candidate search dropped is "a thing" when it is at least this
# wide.  Depth noise at the cell's plate distance produced blobs up to 3.9 mm
# across in the two exported captures of T-018, so 6 mm is the smallest body
# that stays clearly above the noise.  It is also far below the cell's 30 mm
# vacuum cup (core.py, ``vacuum_cup_diameter_mm``): a fragment that small can
# never be a pick target, but it is large enough to be a solid object lying in
# the detection region, so the scene is refused instead of called empty.
UNCERTAIN_BLOB_DIAMETER_MM = 6.0
# Leftovers that together cover this share of the detection region are a
# cluttered plate, not depth noise.  One percent of the cell's 512 x 418 region
# is about 654 mm2, close to the footprint of the 30 mm vacuum cup.
UNCERTAIN_UNASSIGNED_AREA_FRACTION = 0.01
# The region picker draws at most this many leftover blobs (T-047).  The largest
# ones are what make the scene uncertain; a long list of depth specks would hide
# them and says nothing the operator can act on.
UNASSIGNED_BLOBS_REPORTED = 20
# A leftover blob this close to a detected object is a piece of that object, not
# a thing lying on the plate (T-048).  On 2026-10-20 the region picker trial on
# the cell showed three matte cardboard boxes on a clean felt plate with many
# small blobs 7 to 18.5 mm high, almost all on or right next to the boxes: mixed
# depth pixels at a box edge and the crumpled top of one box broke into small
# pieces.  The largest was 108 px = 45 mm2 at 18.5 mm, over the 67 px 6 mm blob
# limit, and made the scene uncertain.  The user decided that a blob within
# 5 mm of a detected object counts as part of that object; a blob farther away
# keeps stopping the run.  Growing the objects by this distance excuses the
# pieces without changing how a candidate itself is measured.
FRAGMENT_DISTANCE_MM = 5.0
# A part at least this tall shows the camera a side wall when it lies away from
# the image centre, so the pixels of the wall are not its top face and must not
# take part in its footprint (T-052).  Below this height the wall is a few
# pixels at the same depth as the top and separating it changes nothing useful,
# so every measured pixel is kept exactly as before.  25 mm is well above the
# tallest part the flat-workpiece path was designed for and well below the
# 60 mm cardboard boxes of T-051.
TALL_PART_MIN_MM = 25.0
# The top face is the band of measured pixels within this distance of the
# object's highest point: at least TOP_BAND_FLOOR_MM, or TOP_BAND_SHARE of that
# height.  A 60 mm box uses 6 mm, which holds its top face and leaves the side
# wall (which runs from the plate to the top) outside.  The floor keeps depth
# noise on a shorter tall part from splitting the top face.
TOP_BAND_FLOOR_MM = 5.0
TOP_BAND_SHARE = 0.10


def _fragment_radius_pixels(depth_m, fx, fy) -> int:
    """Object growth in pixels that covers ``FRAGMENT_DISTANCE_MM``.

    The distance is converted at the plate with the mean of the two focal
    lengths, exactly as ``_gap_radius_pixels`` converts its limit.  The result
    is rounded up so the grown mask never falls short of the user's 5 mm, and is
    at least one pixel so a residue blob that only touches an object
    diagonally stays a fragment, which is the rule the old one-pixel growth
    expressed.
    """

    if depth_m <= 0 or fx <= 0 or fy <= 0:
        return 1
    pixel_mm = depth_m * 1000.0 * 2.0 / (fx + fy)
    if pixel_mm <= 0:
        return 1
    return max(1, int(math.ceil(FRAGMENT_DISTANCE_MM / pixel_mm)))


def _blob_limit_pixels(depth_m, fx, fy) -> int:
    """Pixels covered by a disc of ``UNCERTAIN_BLOB_DIAMETER_MM`` at ``depth_m``.

    The number comes from the measured depth and the intrinsics, so the limit
    follows the plate distance instead of being a fixed pixel count.
    """

    if depth_m <= 0 or fx <= 0 or fy <= 0:
        return 1
    pixel_area_mm2 = (depth_m * 1000.0 / fx) * (depth_m * 1000.0 / fy)
    area_mm2 = math.pi / 4.0 * UNCERTAIN_BLOB_DIAMETER_MM**2
    return max(1, int(round(area_mm2 / pixel_area_mm2)))


# Gaps in the depth silhouette narrower than this at the plate are openings and
# missing depth inside one part, not the space between two parts (T-032).  The
# smallest gap measured between two neighbouring parts in the exported
# regression captures is 12 px = 6.4 mm (1825078a, the closest pair), so the
# closing must stay below it and the limit sits just under that bound.  At the
# cell's 382 mm plate one pixel is 0.55 mm, which puts the closing radius at
# 5 px and closes gaps up to 10 px = 5.5 mm.  Two parts lying closer than that
# merge; the combined candidate then fails the taught size and is never a match,
# which is the safe outcome.  Raising this joins wider openings but also joins
# parts the operator meant to pick separately.
FOOTPRINT_GAP_LIMIT_MM = 5.0
# A footprint whose long side is less than this multiple of its short side has
# no usable direction: the long side is then a noise direction, so the yaw keeps
# the principal axis of the pixels and the result says so.
FOOTPRINT_ROUND_RATIO = 1.15


def _gap_radius_pixels(depth_m, fx, fy) -> int:
    """Closing radius in pixels that turns ``FOOTPRINT_GAP_LIMIT_MM`` into gaps.

    A closing with radius ``r`` joins two silhouettes whose gap is at most
    ``2 * r`` pixels.  The radius comes from the measured plate depth and the
    intrinsics, so the limit follows the plate distance instead of being a fixed
    pixel count.  Zero means the pixel is wider than the limit and no gap is
    closed.
    """

    if depth_m <= 0 or fx <= 0 or fy <= 0:
        return 0
    pixel_mm = depth_m * 1000.0 * 2.0 / (fx + fy)
    if pixel_mm <= 0:
        return 0
    return max(0, int(round(FOOTPRINT_GAP_LIMIT_MM / 2.0 / pixel_mm)))


def _close_gaps(mask, radius):
    """Binary closing with a square element: dilate, then erode.

    Every silhouette of ``mask`` survives, and two that lie within ``2*radius``
    pixels of each other become one component.
    """

    if radius <= 0:
        return mask.copy()
    grown = mask
    for _ in range(radius):
        grown = _dilated(grown)
    # Erosion is the complement of the dilation of the complement.
    inverse = ~grown
    for _ in range(radius):
        inverse = _dilated(inverse)
    return ~inverse


def _object_blobs(foreground_labels, foreground_count, minimum_pixels, radius):
    """Object label for every foreground blob, joining part fragments.

    Only blobs that already reach ``minimum_pixels`` take part: a fragment below
    the detector's own floor for a part is depth noise or a speck, and the
    uncertainty rule of T-018 has to keep reading exactly the blobs it read
    before.  Returns ``(blob_object, object_count)``; object label 0 means the
    blob is residue.
    """

    blob_object = np.zeros(foreground_count + 1, dtype=int)
    if foreground_count == 0:
        return blob_object, 0
    sizes = np.bincount(foreground_labels.ravel(), minlength=foreground_count + 1)
    large = sizes >= minimum_pixels
    large[0] = False
    if not bool(large.any()):
        return blob_object, 0
    large_mask = large[foreground_labels]
    object_labels, object_count = _label_mask(_close_gaps(large_mask, radius))
    rows, columns = np.nonzero(large_mask)
    blob_object[foreground_labels[rows, columns]] = object_labels[rows, columns]
    return blob_object, object_count


def _group_objects(blob_pixels, blob_object, object_count):
    """Measured pixels of every object, in the order the objects were labelled."""

    groups = [[] for _ in range(object_count + 1)]
    for index, pixels in enumerate(blob_pixels, 1):
        target = int(blob_object[index])
        if target:
            groups[target].append(pixels)
    return [np.concatenate(group) for group in groups[1:] if group]


def _top_face_pixels(pixels, heights_m, minimum_pixels):
    """The pixels of one object that belong to its top face (T-052).

    ``pixels`` are ``[row, column]`` pairs of one object and ``heights_m`` the
    matching signed heights above the support plane, in metres.  A tall part
    away from the image centre shows the camera a side wall as well as its top
    face; the wall is part of the part (the silhouette rule of T-050 reads it)
    but it is not the footprint, and a rectangle fitted to it is wider with its
    centre pulled toward the wall.

    The top height is the 95th percentile of the object's heights, so a few
    noisy pixels above the surface do not decide it.  An object lower than
    ``TALL_PART_MIN_MM`` is returned unchanged: it shows no wall worth
    separating and every result has to stay as it was.  Otherwise only pixels
    within ``max(TOP_BAND_FLOOR_MM, TOP_BAND_SHARE * top)`` of the top are
    returned, unless that band holds too few pixels to describe a part.  A top
    face that is most of the visible object can fall into that case, and a
    narrow top with a wide wall always does; the object is then measured on
    every pixel, exactly as before.

    Returns ``(pixels, top_face_only)``.  ``pixels`` is a new array when the
    band was used and the caller's own array otherwise.
    """

    if len(pixels) == 0:
        return pixels, False
    heights_mm = np.asarray(heights_m, dtype=float) * 1000.0
    top_mm = float(np.percentile(heights_mm, 95.0))
    if top_mm < TALL_PART_MIN_MM:
        return pixels, False
    band_mm = max(TOP_BAND_FLOOR_MM, TOP_BAND_SHARE * top_mm)
    selected = heights_mm >= top_mm - band_mm
    count = int(np.count_nonzero(selected))
    # Fewer pixels than half the object floor would be a sliver, and less than
    # 30 % of the object means the band caught a rim, not a top face.  Both
    # fall back to the whole object so the part is never measured on too little.
    if count < 0.5 * minimum_pixels or count < 0.30 * len(pixels):
        return pixels, False
    return pixels[selected], True


def _outside_object_entry(
    xs, ys, centre_u, centre_v, long_m, short_m, outline, silhouette
) -> dict:
    """Result entry of one object the region does not select (T-047).

    ``xs`` and ``ys`` are the measured pixels in image coordinates, so the box is
    in the same frame as ``PartCandidate.bbox_px`` and the picker can draw it
    over the captured image.  ``outline`` is the fitted rectangle's four corners
    in image pixels (T-049), so the picker can draw the object as it lies, not
    as a box around it; ``silhouette`` is the same top plus its projection to
    the plate (T-050), which the fragment rule reads.  The values are rounded
    exactly like a candidate's, because the whole result goes out as JSON.
    """

    return {
        "bbox_px": [
            int(xs.min()),
            int(ys.min()),
            int(xs.max() - xs.min() + 1),
            int(ys.max() - ys.min() + 1),
        ],
        "centroid_px": [round(float(centre_u), 3), round(float(centre_v), 3)],
        "footprint_m": [round(float(long_m), 6), round(float(short_m), 6)],
        "outline_px": _outline_value(outline),
        "silhouette_px": silhouette,
    }


def _unassigned_blob_entry(
    pixels, origin, signed_height_m, plane_depth_m, fx, fy, limit_pixels
) -> dict:
    """Result entry of one leftover blob inside the region (T-047).

    ``pixels`` are ``[row, column]`` pairs in the segmentation window, so the box
    is shifted by ``origin`` to image pixels.  The area uses the same plate depth
    and focal lengths as ``_blob_limit_pixels``: a pixel spans
    ``depth / fx`` by ``depth / fy`` at the plate.  The height is the tallest
    measured pixel of the blob above the fitted plane, and ``over_limit`` is the
    same comparison the uncertainty rule makes.  Every value is a plain Python
    type so the result survives ``json.dumps``.
    """

    x0, y0 = origin
    rows = pixels[:, 0]
    columns = pixels[:, 1]
    count = int(len(pixels))
    pixel_area_mm2 = (plane_depth_m * 1000.0 / fx) * (plane_depth_m * 1000.0 / fy)
    height_mm = float(np.max(signed_height_m[rows, columns])) * 1000.0
    return {
        "bbox_px": [
            int(columns.min()) + x0,
            int(rows.min()) + y0,
            int(columns.max() - columns.min() + 1),
            int(rows.max() - rows.min() + 1),
        ],
        "pixels": count,
        "area_mm2": round(count * pixel_area_mm2, 3),
        "max_height_mm": round(height_mm, 3),
        "over_limit": bool(count >= limit_pixels),
    }


def detect_parts(
    bundle: Path,
    calibration: dict,
    region: list[float] | None = None,
    minimum_height_mm: float = 4.0,
    minimum_pixels: int = 180,
    margin_mm: float = DETECTION_REGION_MARGIN_MM,
) -> dict:
    """Find non-touching objects above a support plane.

    This first production path deliberately rejects ambiguous scenes. It is
    intended for separated, approximately flat workpieces in a taught region.

    The region selects parts by their centre (T-044): the segmentation runs on
    the region grown by ``margin_mm`` millimetres at the plate, so a part that
    straddles the region border is measured whole, and a part counts when the
    centre of its oriented footprint, which is also its pick point, lies inside
    the region.  A part centred outside it is left out of ``candidates`` and
    counted in ``outside_region_count``; it neither makes the scene uncertain
    nor prevents ``empty_confirmed``.  ``clipped`` now means only that the part
    touches the image border or the border of the grown window, i.e. it was not
    seen whole, not that it crosses the region border.

    ``outside_objects`` says where the skipped objects are (T-047): one box, pick
    point and footprint per object, in image pixels, so the region picker can
    draw them.  ``unassigned_blobs`` says the same for the leftover blobs that
    make the scene uncertain, largest first and at most 20 of them, with their
    area and their tallest pixel above the plate.  Neither list changes which
    objects count or when the scene is uncertain.  Since T-049 every candidate
    and every outside object also carries ``outline_px``: the four corners of
    the fitted minimum area rectangle in image pixels, in order around it, so
    the picker draws the part's outline instead of a box around it.  Since T-050
    they also carry ``silhouette_px``, the convex hull of that outline and its
    projection to the plate: a tall part off the image centre shows a visible
    side wall between its top and base, and the wall is part of the part.

    Since T-052 the footprint, the centre (pick point and region test), the
    diameter, the depth and the height of a tall part are measured on its top
    face only.  When the 95th percentile of an object's height reaches
    ``TALL_PART_MIN_MM``, the measured pixels become the band within
    ``max(TOP_BAND_FLOOR_MM, TOP_BAND_SHARE * top)`` of that height, so the
    visible wall no longer widens the rectangle or pulls its centre toward
    itself.  A part below that height, or one whose band holds too few pixels
    to be a top face, keeps every measured pixel exactly as before;
    ``top_face_only`` says which happened.  ``point_count``, ``bbox_px``,
    ``clipped``, ``confidence`` and the axis-aligned ``dimensions_m`` still
    describe every pixel of the object, wall included.

    ``fragment_count`` and ``fragment_pixels`` count the residue blobs excused
    as pieces of a detected object: those inside the object's visible
    silhouette (T-050, which includes the top outline of T-049) or within
    ``FRAGMENT_DISTANCE_MM`` of it (T-048).  Such blobs are not leftovers, are
    not drawn in ``unassigned_blobs`` and do not make the scene uncertain.
    ``fragment_inside_outline_count`` is the share excused by the silhouette
    alone, so a trial shows which rule did the work.
    """

    mapping = foreground_map(bundle, region, minimum_height_mm, margin_mm)
    camera_to_base = validate_transform(calibration["camera_to_base"])
    x0, y0 = mapping["origin"]
    fx, fy, cx, cy = mapping["fx"], mapping["fy"], mapping["cx"], mapping["cy"]
    raw, scale_mm = mapping["raw"], mapping["scale_mm"]
    valid, values_m = mapping["valid"], mapping["values_m"]
    plane, plane_depth_m = mapping["plane"], mapping["plane_depth_m"]
    signed_height_m, foreground = mapping["signed_height_m"], mapping["foreground"]
    region = mapping["region"]
    image_height, image_width = raw.shape
    # The selection window: the caller's region, unchanged.  The analysis window
    # ``x0, y0, x1, y1`` is the grown one the segmentation ran on, and it is
    # always a superset of the region.
    rx0, ry0, rx1, ry1 = _region_pixels(region, image_width, image_height)
    x1, y1 = x0 + valid.shape[1], y0 + valid.shape[0]
    region_mask = np.zeros(foreground.shape, dtype=bool)
    region_mask[ry0 - y0 : ry1 - y0, rx0 - x0 : rx1 - x0] = True
    # Every foreground blob is segmented once.  The blobs at or above
    # ``minimum_pixels`` are grouped into objects: gaps narrower than the limit
    # are closed first, so the openings of a part do not split it into several
    # candidates.  The blobs below the floor stay residue, exactly as before.
    foreground_labels, foreground_count = _label_mask(foreground)
    blob_pixels = _label_pixels(foreground_labels, foreground_count)
    gap_radius = _gap_radius_pixels(plane_depth_m, fx, fy)
    blob_object, object_count = _object_blobs(
        foreground_labels, foreground_count, minimum_pixels, gap_radius
    )
    components = _group_objects(blob_pixels, blob_object, object_count)
    residue = [
        pixels
        for index, pixels in enumerate(blob_pixels, 1)
        if not int(blob_object[index])
    ]
    candidates = []
    outside_region_count = 0
    outside_objects = []
    object_silhouettes = []
    for index, pixels in enumerate(components, 1):
        ys = pixels[:, 0] + y0
        xs = pixels[:, 1] + x0
        # A tall part away from the image centre shows the camera one side wall
        # as well as its top face.  The wall belongs to the part but it is not
        # its footprint: a rectangle fitted to it is wider, and its centre,
        # which is the pick point and the region test, slides toward the wall.
        # The top face is measured on its own; a part under TALL_PART_MIN_MM
        # keeps every pixel and its result is unchanged (T-052).
        heights = signed_height_m[ys - y0, xs - x0]
        measured, top_face_only = _top_face_pixels(
            pixels, heights, minimum_pixels
        )
        measured_ys = measured[:, 0] + y0
        measured_xs = measured[:, 1] + x0
        zs = raw[measured_ys, measured_xs].astype(float) * scale_mm / 1000.0
        z = float(np.median(zs))
        # The filled silhouette carries the part's outline: openings in a clear
        # or thin surface are not outline and must not pull the centre or the
        # size to one side.
        filled = _filled_footprint(measured)
        filled_y, filled_x = np.nonzero(filled)
        filled_y = filled_y + int(measured_ys.min())
        filled_x = filled_x + int(measured_xs.min())
        filled_pixels = np.column_stack((filled_y, filled_x))
        filled_area = int(len(filled_y))
        long_m, short_m, angle, centre_u, centre_v, outline = _fitted_rectangle(
            filled_pixels, z, fx, fy
        )
        silhouette = _silhouette_value(outline, z, plane_depth_m, cx, cy)
        object_silhouettes.append(silhouette)
        # The pick point is the centre of the footprint; that centre decides
        # whether the part is one of the region's parts.  It is measured on the
        # grown window, so a part lying across the region border is judged by
        # its whole footprint and not by the slice the region happened to keep.
        u, v = float(centre_u), float(centre_v)
        if not (rx0 <= u < rx1 and ry0 <= v < ry1):
            # Still an object, just not one this region selects; keep its
            # candidate id for the audit and keep it out of the uncertainty
            # rule, because it is not a leftover.  T-047 also keeps where it is,
            # so the operator can see which object the count means.  T-049 adds
            # its outline, so the picker draws the object as it lies.
            outside_region_count += 1
            outside_objects.append(
                _outside_object_entry(
                    xs, ys, u, v, long_m, short_m, outline, silhouette
                )
            )
            continue
        ratio = long_m / short_m if short_m > 0 else 0.0
        if ratio < FOOTPRINT_ROUND_RATIO:
            # Nearly round: the long side is a noise direction, so keep the
            # principal axis of the pixels, which is what the detector always
            # returned, and say that the direction carries no information.
            centred = np.column_stack((xs - float(np.mean(xs)), ys - float(np.mean(ys))))
            covariance = centred.T @ centred / max(1, len(centred))
            values, vectors = np.linalg.eigh(covariance)
            major = vectors[:, int(np.argmax(values))]
            yaw = math.atan2(float(major[1]), float(major[0]))
            orientation_meaningful = False
        else:
            yaw = angle
            orientation_meaningful = True
        # The user decided on 2026-10-12 that the grasp is the centre of the
        # part, so the point comes from the centre of the enclosing rectangle at
        # the depth of the part's top surface, not from the mean of the measured
        # pixels, which openings and missing depth pull to one side.
        camera = np.array([(u - cx) * z / fx, (v - cy) * z / fy, z, 1.0])
        base = camera_to_base @ camera
        quaternion = [0.0, 0.0, math.sin(yaw / 2), math.cos(yaw / 2)]
        extent_x = (float(xs.max() - xs.min() + 1) * z / fx)
        extent_y = (float(ys.max() - ys.min() + 1) * z / fy)
        # The height is the median of the measured pixels, which are the top
        # face's when the band was used, so the wall cannot pull it down.
        measured_heights = signed_height_m[measured_ys - y0, measured_xs - x0]
        object_height = max(0.0, float(np.median(measured_heights)))
        area_score = min(1.0, len(pixels) / max(minimum_pixels * 4, 1))
        # Only the border of the analysis window counts: inside the image that
        # border is the image border or the grown window's own border, so a
        # part touching it was not seen whole.
        edge_margin = min(xs.min() - x0, x1 - 1 - xs.max(), ys.min() - y0, y1 - 1 - ys.max())
        confidence = min(0.99, 0.55 + 0.3 * area_score + (0.14 if edge_margin > 3 else 0.0))
        candidates.append(
            PartCandidate(
                candidate_id=f"candidate-{index}",
                centroid_px=[round(u, 3), round(v, 3)],
                bbox_px=[int(xs.min()), int(ys.min()), int(xs.max() - xs.min() + 1), int(ys.max() - ys.min() + 1)],
                position_camera_m=[round(float(value), 6) for value in camera[:3]],
                position_base_m=[round(float(value), 6) for value in base[:3]],
                orientation_xyzw=[round(value, 8) for value in quaternion],
                dimensions_m=[round(extent_x, 6), round(extent_y, 6), round(object_height, 6)],
                point_count=len(pixels),
                confidence=round(confidence, 4),
                # A plain bool: the result goes out as JSON (teaching detect).
                clipped=bool(edge_margin <= 0),
                footprint_diameter_m=round(_diameter_from_area(filled_area, z, fx, fy), 6),
                footprint_m=[round(long_m, 6), round(short_m, 6)],
                footprint_angle_rad=round(angle, 6),
                orientation_meaningful=orientation_meaningful,
                filled_area_px=filled_area,
                depth_ratio=round(len(measured) / filled_area, 6) if filled_area else 0.0,
                outline_px=_outline_value(outline),
                silhouette_px=silhouette,
                top_face_only=top_face_only,
            )
        )
    candidates.sort(key=lambda candidate: (-candidate.confidence, candidate.position_base_m[1], candidate.position_base_m[0]))
    # The scene the user sees is the region.  Foreground outside it, and an
    # object centred outside it, are not leftovers on the plate and do not make
    # the result uncertain.
    region_foreground = int(np.count_nonzero(foreground & region_mask))
    assigned_pixels = sum(
        int(np.count_nonzero(region_mask[pixels[:, 0], pixels[:, 1]]))
        for pixels in components
    )
    unassigned_pixels = region_foreground - assigned_pixels
    # A small blob that touches or lies close to a candidate is a piece of that
    # candidate's own depth edge and not a separate object, so it does not count
    # against the scene (T-048).  The majority filter already joins most of these
    # into the candidate component; growing the objects by FRAGMENT_DISTANCE_MM
    # covers the mixed pixels at an edge and the pieces of a crumpled top that
    # the filter leaves just outside.  The growth is square (repeated
    # ``_dilated``, i.e. eight-connected Chebyshev distance): it reuses the
    # helper that expressed the old one-pixel rule and needs no new dependency,
    # and it is cheaper than building a disc for every pixel.  Its corners reach
    # up to sqrt(2) * 5 mm ~ 7 mm, so a blob there is excused too; the 6 mm blob
    # limit and every other rule stay as they are.  A dropped (outside-region)
    # object counts as an object here too: its ragged edge is not a leftover
    # either.
    #
    # A blob inside an object's visible silhouette is a piece of that object
    # whatever its distance (T-049, widened to the silhouette by T-050).  On
    # 2026-10-20 a 59 mm2 blob at 25.3 mm sat in the middle of a crumpled box
    # with a dent, farther than 5 mm from the box's measured pixels because the
    # dent leaves a wide ring without usable depth.  The outline covers that
    # ring, so the rule reads the polygon, not the distance.  A tall box off the
    # image centre also shows a side wall between its top and the base projected
    # to the plate; on the same day the deepest leftover of the 577062ff export
    # lay in that strip, over the 67 px blob limit, and the top outline alone
    # missed it.  ``silhouette_px`` covers both, so the rule reads that larger
    # polygon.  It runs before the 5 mm test and is counted separately in
    # ``fragment_inside_outline_count`` so a trial shows which rule excused how
    # many blobs.
    fragment_count = 0
    fragment_pixels = 0
    fragment_inside_outline_count = 0
    free_residue = residue
    if components:
        candidate_mask = np.zeros_like(foreground)
        for pixels in components:
            candidate_mask[pixels[:, 0], pixels[:, 1]] = True
        near_object = candidate_mask
        for _ in range(_fragment_radius_pixels(plane_depth_m, fx, fy)):
            near_object = _dilated(near_object)
        silhouette_mask = _outline_mask(
            foreground.shape, object_silhouettes, (x0, y0)
        )
        free_residue = []
        for pixels in residue:
            rows = pixels[:, 0]
            columns = pixels[:, 1]
            inside_outline = int(np.count_nonzero(silhouette_mask[rows, columns]))
            if 2 * inside_outline >= len(pixels):
                fragment_inside_outline_count += 1
                fragment_count += 1
                fragment_pixels += int(len(pixels))
            elif bool(near_object[rows, columns].any()):
                fragment_count += 1
                fragment_pixels += int(len(pixels))
            else:
                free_residue.append(pixels)
    inside_residue = []
    for pixels in free_residue:
        inside = pixels[region_mask[pixels[:, 0], pixels[:, 1]]]
        if len(inside):
            inside_residue.append(inside)
    scene_pixels = sum(len(pixels) for pixels in inside_residue)
    largest_blob_pixels = max((len(pixels) for pixels in inside_residue), default=0)
    blob_limit_pixels = _blob_limit_pixels(plane_depth_m, fx, fy)
    region_pixels = int(np.count_nonzero(region_mask))
    area_limit_pixels = max(
        1, int(round(UNCERTAIN_UNASSIGNED_AREA_FRACTION * region_pixels))
    )
    uncertain = largest_blob_pixels >= blob_limit_pixels or scene_pixels >= area_limit_pixels
    # The leftovers the uncertainty rule read, largest first, with where they are
    # and how big and tall they are, so the operator sees what the counts mean
    # (T-047).  Only the part inside the region is drawn, exactly what the rule
    # counts.
    unassigned_blobs = [
        _unassigned_blob_entry(
            pixels, (x0, y0), signed_height_m, plane_depth_m, fx, fy, blob_limit_pixels
        )
        for pixels in sorted(inside_residue, key=len, reverse=True)[
            :UNASSIGNED_BLOBS_REPORTED
        ]
    ]
    analysis_region = [
        x0 / image_width,
        y0 / image_height,
        (x1 - x0) / image_width,
        (y1 - y0) / image_height,
    ]
    return {
        "schema": "DetectionResult.v1",
        "plane_depth_m": round(plane_depth_m, 6),
        "region": region,
        "analysis_region": [round(float(value), 6) for value in analysis_region],
        "region_margin_px": [round(value, 3) for value in mapping["margin_px"]],
        "region_margin_mm": mapping["margin_mm"],
        "plane_region": mapping["plane_region"],
        "plane_fallback": bool(mapping["plane_fallback"]),
        "candidates": [candidate.value() for candidate in candidates],
        "outside_region_count": outside_region_count,
        "outside_objects": outside_objects,
        "empty_confirmed": len(candidates) == 0 and not uncertain,
        "uncertain": uncertain,
        "unassigned_foreground_pixels": unassigned_pixels,
        "unassigned_scene_pixels": scene_pixels,
        "largest_unassigned_blob_pixels": largest_blob_pixels,
        "unassigned_blobs": unassigned_blobs,
        "fragment_count": fragment_count,
        "fragment_pixels": fragment_pixels,
        "fragment_inside_outline_count": fragment_inside_outline_count,
        "unassigned_blob_limit_pixels": blob_limit_pixels,
        "unassigned_area_limit_pixels": area_limit_pixels,
        "foreground_pixels": region_foreground,
        "depth_valid_fraction": round(float(np.mean(valid[region_mask])), 5),
        "clipped_count": sum(1 for candidate in candidates if candidate.clipped),
    }


def propose_obb_labels(
    bundle: Path,
    region: list[float],
    minimum_height_mm: float = 4.0,
    margin_mm: float = DETECTION_REGION_MARGIN_MM,
) -> list[dict]:
    """Oriented rectangle of every object ``detect_parts`` would find (T-039).

    The dataset for the AI vision model is labelled with YOLO OBB lines in a
    colour image already cropped to the detection region.  Drawing those
    rectangles by hand is what this function removes: the depth segmentation
    that finds a part for the classic method produces the same rectangle for
    the label, so the operator only confirms or corrects it.

    ``region`` is the same normalised ``[x, y, w, h]`` window ``detect_parts``
    takes.  The returned pixels are in the *crop*: the region's origin is
    subtracted, so ``corners_px`` divided by the crop size is exactly the
    normalised YOLO line.  The crop is the unchanged detection region, the same
    pixels ``DatasetStore.add_capture`` stores; the grown window is used for
    segmentation only and never moves the crop origin.  Every key is:

    ``corners_px``
        The four pixel corners of the enclosing rectangle, in order around it
        (long side first), ``[x, y]`` each.
    ``center_px``
        The centre of that rectangle, in the crop's pixels.
    ``size_px``
        ``[long side, short side]`` of the rectangle in pixels.  For a part
        that is nearly round the long side is a noise direction, exactly as
        ``PartCandidate.orientation_meaningful`` warns; the rectangle is still
        the smallest one that encloses the filled silhouette.
    ``angle_rad``
        Direction of the long side in the crop's image frame (x right, y down),
        the same reading as ``PartCandidate.footprint_angle_rad``.
    ``clipped``
        True when the object touches the image border or the border of the
        grown window, so it was not seen whole; such an object is reported and
        flagged instead of dropped, because the operator has to decide whether
        the visible piece is the whole part.  Touching the region border alone
        is not clipping (T-044).

    The selection follows ``detect_parts`` (T-044): the segmentation runs on
    the region grown by ``margin_mm`` millimetres at the plate, and only objects
    whose filled footprint centre lies inside the region are proposals.  Their
    rectangle is measured whole, so a part lying across the region border can
    have corners outside the stored crop; the operator sees that in the crop and
    ``clipped`` stays False, because the part itself was seen whole.

    The rectangle is fitted in pixels on the filled silhouette, with the same
    hole filling the detector uses, so a clear part's missing depth does not
    deform it.  The segmentation, its minimum pixel count and the gap closing
    are the ones ``detect_parts`` runs; this function needs no calibration
    because it never leaves the image.
    """

    mapping = foreground_map(bundle, region, minimum_height_mm, margin_mm)
    image_height, image_width = mapping["raw"].shape
    # Output coordinates are relative to the unchanged region crop, not to the
    # grown window that was segmented.
    rx0, ry0, rx1, ry1 = _region_pixels(mapping["region"], image_width, image_height)
    x0, y0 = mapping["origin"]
    x1 = x0 + mapping["valid"].shape[1]
    y1 = y0 + mapping["valid"].shape[0]
    foreground_labels, foreground_count = _label_mask(mapping["foreground"])
    blob_pixels = _label_pixels(foreground_labels, foreground_count)
    gap_radius = _gap_radius_pixels(
        mapping["plane_depth_m"], mapping["fx"], mapping["fy"]
    )
    # 180 is ``detect_parts``' own floor for a part, so a proposal exists for
    # exactly the objects it reports as candidates and for no others.
    blob_object, object_count = _object_blobs(
        foreground_labels, foreground_count, 180, gap_radius
    )
    proposals = []
    for pixels in _group_objects(blob_pixels, blob_object, object_count):
        ys, xs = pixels[:, 0] + y0, pixels[:, 1] + x0
        # The label is the rectangle ``detect_parts`` measures, so a tall part
        # is labelled on its top face too (T-052).
        measured, _ = _top_face_pixels(
            pixels, mapping["signed_height_m"][pixels[:, 0], pixels[:, 1]], 180
        )
        filled = _filled_footprint(measured)
        filled_y, filled_x = np.nonzero(filled)
        filled_y = filled_y + int(measured[:, 0].min()) + y0
        filled_x = filled_x + int(measured[:, 1].min()) + x0
        # A depth of 1 m with both focal lengths at 1 px makes the scaling
        # inside the fit an identity, so the sides, the centre and the angle
        # come out in pixels of the image instead of in metres.
        long_px, short_px, angle, centre_u, centre_v = _minimum_area_rectangle(
            np.column_stack((filled_y, filled_x)), 1.0, 1.0, 1.0
        )
        # Same selection as ``detect_parts``: the footprint centre decides.
        if not (rx0 <= centre_u < rx1 and ry0 <= centre_v < ry1):
            continue
        edge_margin = min(
            int(xs.min()) - x0,
            x1 - 1 - int(xs.max()),
            int(ys.min()) - y0,
            y1 - 1 - int(ys.max()),
        )
        along = np.array([math.cos(angle), math.sin(angle)])
        across = np.array([-math.sin(angle), math.cos(angle)])
        centre = np.array([centre_u, centre_v])
        half_long = long_px / 2.0
        half_short = short_px / 2.0
        corners = (
            centre + along * half_long + across * half_short,
            centre + along * half_long - across * half_short,
            centre - along * half_long - across * half_short,
            centre - along * half_long + across * half_short,
        )
        proposals.append(
            {
                "corners_px": [
                    [round(float(u) - rx0, 3), round(float(v) - ry0, 3)]
                    for u, v in corners
                ],
                "center_px": [round(float(centre_u) - rx0, 3), round(float(centre_v) - ry0, 3)],
                "size_px": [round(float(long_px), 3), round(float(short_px), 3)],
                "angle_rad": round(float(angle), 6),
                "clipped": bool(edge_margin <= 0),
            }
        )
    return proposals


# Side of the square window ``point_from_pixel`` reads around a clicked pixel.
# Nine pixels span about 13 mm on the cell's aligned colour stream at one metre
# (fx = 690.76 px in the recorded bundle reports), so the window stays on the
# 40 x 40 mm top face of the taught part even when the click lands off centre,
# and it is still smaller than the 30 mm vacuum cup the point is aimed with.
# It is also wide enough to step over the small depth holes a clear or shiny
# surface leaves: at the worst detected candidate of the two recorded captures
# of T-024, a 9 x 9 window still held 74 of its 81 samples.
DEFAULT_PIXEL_WINDOW_PX = 9
# A window with depth in fewer than a quarter of its pixels has no trustworthy
# median: the click landed mostly in a depth hole, so the caller is told to pick
# another pixel instead of receiving a point from a handful of noisy samples.
# The worst real window above held 91 %, so a quarter leaves room for a genuine
# hole pattern while refusing a click that missed the surface.
MINIMUM_WINDOW_VALID_FRACTION = 0.25


def point_from_pixel(
    bundle: Path,
    calibration: dict,
    pixel,
    window_px: int = DEFAULT_PIXEL_WINDOW_PX,
) -> dict:
    """The robot base point under one pixel of an aligned RGB-D bundle.

    ``pixel`` is ``[u, v]`` in the pixels of the colour image the depth is
    aligned to, the same frame as ``PartCandidate.centroid_px``.  The depth is
    the median of the valid samples of a square window of ``window_px`` pixels
    around the rounded pixel, clipped at the image border, so a click on a small
    depth hole still returns a point.  ``depth_spread_m`` is the 5th to 95th
    percentile range of those samples: a caller can warn when it is large,
    because then the window straddles an edge, for example the rim of a box, and
    the median blends two surfaces.

    Raises ``RgbdError`` with ``PIXEL_OUT_OF_IMAGE`` for a pixel that is not a
    pair of finite numbers inside the image, ``RGBD_WINDOW_INVALID`` for a
    window that is not a positive odd number of pixels, and
    ``DEPTH_NOT_AVAILABLE_AT_PIXEL`` when the window holds too little valid
    depth.  Metres are rounded to 6 decimals, as ``detect_parts`` does.
    """

    raw, scale_mm, (fx, fy, cx, cy) = _read_bundle(bundle)
    camera_to_base = validate_transform(calibration["camera_to_base"])
    height, width = raw.shape
    if (
        not isinstance(pixel, (list, tuple))
        or len(pixel) != 2
        or any(
            isinstance(value, bool) or not isinstance(value, (int, float))
            for value in pixel
        )
    ):
        raise RgbdError("PIXEL_OUT_OF_IMAGE")
    u, v = float(pixel[0]), float(pixel[1])
    if not (math.isfinite(u) and math.isfinite(v)) or not (
        0.0 <= u <= width - 1 and 0.0 <= v <= height - 1
    ):
        raise RgbdError("PIXEL_OUT_OF_IMAGE")
    if (
        isinstance(window_px, bool)
        or not isinstance(window_px, int)
        or window_px < 1
        or window_px % 2 == 0
    ):
        raise RgbdError("RGBD_WINDOW_INVALID")
    ui, vi = int(round(u)), int(round(v))
    half = window_px // 2
    patch = raw[
        max(0, vi - half) : min(height, vi + half + 1),
        max(0, ui - half) : min(width, ui + half + 1),
    ]
    values_m = patch[patch > 0].astype(float) * scale_mm / 1000.0
    minimum_samples = max(
        1, int(math.ceil(MINIMUM_WINDOW_VALID_FRACTION * window_px * window_px))
    )
    if values_m.size < minimum_samples:
        raise RgbdError("DEPTH_NOT_AVAILABLE_AT_PIXEL")
    depth_m = float(np.median(values_m))
    low, high = np.percentile(values_m, [5.0, 95.0])
    # The colour lens distorts; the ray through the pixel is undistorted with
    # the coefficients the camera reported for this capture (lens.py).
    ray_x, ray_y = normalized_ray(ui, vi, fx, fy, cx, cy, bundle_distortion(bundle))
    camera = np.array([ray_x * depth_m, ray_y * depth_m, depth_m, 1.0])
    base = camera_to_base @ camera
    return {
        "schema": "PointFromPixel.v1",
        "pixel_px": [ui, vi],
        "window_px": window_px,
        "valid_samples": int(values_m.size),
        "depth_m": round(depth_m, 6),
        "depth_spread_m": round(float(high - low), 6),
        "position_camera_m": [round(float(value), 6) for value in camera[:3]],
        "position_base_m": [round(float(value), 6) for value in base[:3]],
    }


def locate_part(
    bundle: Path,
    roi: list[float] | None = None,
    minimum_height_mm: float = 4.0,
    minimum_pixels: int | None = None,
    margin: float = 0.1,
) -> dict | None:
    """Find the workpiece inside a taught ROI with the detector's segmentation.

    The returned crop follows the same margin rule the detector uses for a live
    candidate, so a learned sample crop and a candidate crop contain the part at
    the same relative size.  ``height_m`` is the height of the part above the
    fitted support plane, measured the way ``detect_parts`` measures a
    candidate's height.  Since T-052 the footprint, the equivalent diameter, the
    depth, the height and ``depth_ratio`` are measured on the top face by the
    same helper the detector uses, so a tall part's visible side wall does not
    make its sample bigger than a candidate of the same part.  ``top_face_only``
    says whether that rule selected the pixels or every measured pixel was used.
    The crop and ``mask`` still cover the whole visible part, wall included,
    because they describe its appearance.  Returns None when the ROI holds no
    object; raises RgbdError when the ROI cannot be segmented at all, so the
    caller can fall back to the hand-drawn ROI.
    """

    roi = [float(value) for value in roi] if roi is not None else [0.0, 0.0, 1.0, 1.0]
    # The support plane is fitted on a window around the taught ROI, not on the
    # ROI itself: a tight ROI around a clear part can be dominated by the part,
    # and then the plane and its noise estimate are wrong and nothing at all is
    # foreground.  Only the component search is limited to the ROI.
    pad_x = roi[2] / 2.0
    pad_y = roi[3] / 2.0
    # The window is cut at the image border: a sample taught near the edge of
    # the picture must still be located.
    left, top = max(0.0, roi[0] - pad_x), max(0.0, roi[1] - pad_y)
    right = min(1.0, roi[0] + roi[2] + pad_x)
    bottom = min(1.0, roi[1] + roi[3] + pad_y)
    outer = [left, top, right - left, bottom - top]
    mapping = foreground_map(bundle, outer, minimum_height_mm)
    image_height, image_width = mapping["raw"].shape
    rx0, ry0, rx1, ry1 = _region_pixels(roi, image_width, image_height)
    origin_x, origin_y = mapping["origin"]
    foreground = mapping["foreground"][
        max(0, ry0 - origin_y) : max(0, ry1 - origin_y),
        max(0, rx0 - origin_x) : max(0, rx1 - origin_x),
    ]
    values_m = mapping["values_m"][
        max(0, ry0 - origin_y) : max(0, ry1 - origin_y),
        max(0, rx0 - origin_x) : max(0, rx1 - origin_x),
    ]
    height, width = foreground.shape
    if minimum_pixels is None:
        minimum_pixels = max(40, int(0.01 * foreground.size))
    # The same segmentation the detector uses: gaps narrower than the limit are
    # closed, so a holder with openings is located as one object and the crop is
    # the part, not the largest of its pieces.
    gap_radius = _gap_radius_pixels(mapping["plane_depth_m"], mapping["fx"], mapping["fy"])
    foreground_labels, foreground_count = _label_mask(foreground)
    blob_pixels = _label_pixels(foreground_labels, foreground_count)
    blob_object, object_count = _object_blobs(
        foreground_labels, foreground_count, minimum_pixels, gap_radius
    )
    objects = _group_objects(blob_pixels, blob_object, object_count)
    if not objects:
        return None
    pixels = max(objects, key=len)
    ys, xs = pixels[:, 0], pixels[:, 1]
    # ``pixels`` are local to the ROI crop, while ``signed_height_m`` covers the
    # padded mapping window, so the ROI crop's corner inside that window is the
    # shift.
    offset_x = rx0 - origin_x
    offset_y = ry0 - origin_y
    # The same top-face rule and helper as ``detect_parts`` (T-052), so the size
    # and the height a sample reports are the size and the height a candidate of
    # the same part reports.  The classic method compares them directly.
    heights = mapping["signed_height_m"][ys + offset_y, xs + offset_x]
    measured, top_face_only = _top_face_pixels(pixels, heights, minimum_pixels)
    measured_ys, measured_xs = measured[:, 0], measured[:, 1]
    z = float(np.median(values_m[measured_ys, measured_xs]))
    # The crop and the mask keep every visible pixel of the part, wall included,
    # exactly as a candidate's foreground mask covers it; only the numbers the
    # classic method compares are measured on the top face.
    filled = _filled_footprint(pixels)
    filled_y, filled_x = np.nonzero(filled)
    filled_y = filled_y + int(ys.min())
    filled_x = filled_x + int(xs.min())
    edge_margin = min(
        int(filled_x.min()),
        width - 1 - int(filled_x.max()),
        int(filled_y.min()),
        height - 1 - int(filled_y.max()),
    )
    step = max(2, round(margin * max(int(filled_x.max() - filled_x.min()) + 1, int(filled_y.max() - filled_y.min()) + 1)))
    left = max(0, int(filled_x.min()) - step)
    top = max(0, int(filled_y.min()) - step)
    right = min(width, int(filled_x.max()) + 1 + step)
    bottom = min(height, int(filled_y.max()) + 1 + step)
    mask = np.zeros((bottom - top, right - left), dtype=bool)
    mask[filled_y - top, filled_x - left] = True
    x0, y0 = rx0, ry0
    top_filled = _filled_footprint(measured)
    top_filled_y, top_filled_x = np.nonzero(top_filled)
    top_filled_y = top_filled_y + int(measured_ys.min())
    top_filled_x = top_filled_x + int(measured_xs.min())
    long_m, short_m, _, _, _ = _minimum_area_rectangle(
        np.column_stack((top_filled_y, top_filled_x)), z, mapping["fx"], mapping["fy"]
    )
    # The height of the part above the support plane, read exactly as a live
    # candidate reads it: the median of the signed plane distance of the
    # measured pixels (see ``detect_parts``), not of the filled silhouette, so
    # a clear top face that returns no depth does not pull it down.  The
    # expected size of a part is measured from its own samples (T-037), so the
    # sample has to report the same height a candidate reports.
    object_height_m = float(
        np.median(
            mapping["signed_height_m"][
                measured_ys + offset_y, measured_xs + offset_x
            ]
        )
    )
    return {
        "bbox_px": [x0 + left, y0 + top, right - left, bottom - top],
        "roi": [
            (x0 + left) / image_width,
            (y0 + top) / image_height,
            (right - left) / image_width,
            (bottom - top) / image_height,
        ],
        "mask": mask,
        "point_count": int(len(pixels)),
        "clipped": edge_margin <= 0,
        "depth_m": round(z, 6),
        "height_m": round(object_height_m, 6),
        "footprint_diameter_m": round(
            _diameter_from_area(len(top_filled_y), z, mapping["fx"], mapping["fy"]), 6
        ),
        "footprint_m": [round(long_m, 6), round(short_m, 6)],
        "depth_ratio": round(len(measured) / len(top_filled_y), 6) if len(top_filled_y) else 0.0,
        "top_face_only": top_face_only,
    }


def sample_asset(folder: Path, asset_id: str, suffix: str):
    """A learned sample file in the live asset folder or in an exported capture.

    The live data directory names it ``<asset_id>.png``; an export made by
    tools/diagnose_part_preview.py prefixes it with ``sample-``.
    """

    for candidate in (folder / f"{asset_id}{suffix}", folder / f"sample-{asset_id}{suffix}"):
        if candidate.exists():
            return candidate
    return None


def candidate_region(candidates, image_size):
    """Detection window that covers the candidates with enough plate around them.

    The appearance mask needs a support plane fitted from the plate, exactly as
    the detector fits it.  The detection region is not passed to the matcher, so
    it is rebuilt from the candidate boxes with a wide margin.
    """

    boxes = []
    for candidate in candidates:
        box = candidate.get("bbox_px")
        if (
            isinstance(box, list)
            and len(box) == 4
            and all(type(value) is int for value in box)
            and box[2] > 0
            and box[3] > 0
        ):
            boxes.append(box)
    if not boxes:
        return None
    width, height = image_size
    left = min(box[0] for box in boxes)
    top = min(box[1] for box in boxes)
    right = max(box[0] + box[2] for box in boxes)
    bottom = max(box[1] + box[3] for box in boxes)
    margin = max(20, (max(right - left, bottom - top) + 1) // 2)
    left = max(0, left - margin)
    top = max(0, top - margin)
    right = min(width, right + margin)
    bottom = min(height, bottom + margin)
    if right - left < 8 or bottom - top < 8:
        return None
    return [left / width, top / height, (right - left) / width, (bottom - top) / height]


def _majority_filter(mask):
    padded = np.pad(mask.astype(np.uint8), 1)
    count = np.zeros_like(mask, dtype=np.uint8)
    for dy in range(3):
        for dx in range(3):
            count += padded[dy : dy + mask.shape[0], dx : dx + mask.shape[1]]
    return count >= 4


def _dilated(mask):
    """One pixel of eight-connected growth around ``mask``.

    ``_components`` links pixels by their four neighbours, so a fragment that
    only touches a component diagonally is a separate blob.  Growing the
    candidate by one pixel in all eight directions treats both as touching.
    """

    height, width = mask.shape
    padded = np.pad(mask, 1)
    grown = np.zeros_like(mask)
    for dy in range(3):
        for dx in range(3):
            grown |= padded[dy : dy + height, dx : dx + width]
    return grown


def _components(mask, minimum_pixels):
    height, width = mask.shape
    visited = np.zeros_like(mask, dtype=bool)
    result = []
    for y, x in np.argwhere(mask):
        if visited[y, x]:
            continue
        stack = [(int(y), int(x))]
        visited[y, x] = True
        pixels = []
        while stack:
            current_y, current_x = stack.pop()
            pixels.append((current_y, current_x))
            for next_y, next_x in (
                (current_y - 1, current_x),
                (current_y + 1, current_x),
                (current_y, current_x - 1),
                (current_y, current_x + 1),
            ):
                if (
                    0 <= next_y < height
                    and 0 <= next_x < width
                    and mask[next_y, next_x]
                    and not visited[next_y, next_x]
                ):
                    visited[next_y, next_x] = True
                    stack.append((next_y, next_x))
        if len(pixels) >= minimum_pixels:
            result.append(np.asarray(pixels, dtype=int))
    return result


def verify_new_object(
    before_bundle: Path,
    after_bundle: Path,
    region: list[float],
    minimum_height_mm: float = 8.0,
    minimum_pixels: int = 500,
) -> dict:
    """Compare two aligned views of the same place after a release."""
    try:
        before_report = read_report(before_bundle)
        after_report = read_report(after_bundle)
        before, before_scale = load_depth(before_bundle, before_report)
        after, after_scale = load_depth(after_bundle, after_report)
    except (OSError, ValueError, KeyError, TypeError) as error:
        raise RgbdError("RGBD_BUNDLE_INVALID") from error
    if (
        before.shape != after.shape
        or before.ndim != 2
        or not 0 < before_scale < 100
        or not 0 < after_scale < 100
        or not isinstance(region, list)
        or len(region) != 4
        or any(type(value) not in (int, float) or not 0 <= value <= 1 for value in region)
        or region[0] + region[2] > 1
        or region[1] + region[3] > 1
    ):
        raise RgbdError("RGBD_COMPARISON_INVALID")
    height, width = before.shape
    x0, y0 = int(region[0] * width), int(region[1] * height)
    x1, y1 = int((region[0] + region[2]) * width), int((region[1] + region[3]) * height)
    first, second = before[y0:y1, x0:x1], after[y0:y1, x0:x1]
    valid = (first > 0) & (second > 0)
    valid_fraction = float(np.mean(valid)) if valid.size else 0.0
    if valid_fraction < 0.7:
        raise RgbdError("RGBD_DEPTH_QUALITY_LOW")
    delta_mm = first.astype(float) * before_scale - second.astype(float) * after_scale
    baseline_mm = float(np.median(delta_mm[valid]))
    new_pixels = valid & (delta_mm - baseline_mm > minimum_height_mm)
    components = _components(_majority_filter(new_pixels), minimum_pixels)
    return {
        "verified": bool(components),
        "new_object_pixels": max((len(component) for component in components), default=0),
        "depth_valid_fraction": round(valid_fraction, 5),
        "baseline_shift_mm": round(baseline_mm, 3),
    }
