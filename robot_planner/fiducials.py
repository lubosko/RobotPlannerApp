"""Plate correction from the ArUco reference markers glued to the plate.

The markers are fixed to the plate, so the distance between where a capture puts
them and where they were taught measures the error of the plate pose at the
inspection pose.  The fit is a rigid motion in the plate plane (rotation about
base Z plus a translation) together with a mean Z difference; applying it moves
a point measured in the same capture onto the taught frame.

The module is pure Python and numpy: OpenCV lives only in the camera runtime,
while the fit and the correction run in the server.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from .rgbd import RgbdError, point_from_pixel


class FiducialError(RuntimeError):
    def __init__(self, code: str):
        super().__init__(code)
        self.code = code


def _point(value):
    """One base point as a finite float array of three values."""

    try:
        point = np.asarray(value, dtype=float)
    except (TypeError, ValueError) as error:
        raise FiducialError("FIDUCIALS_INVALID") from error
    if point.shape != (3,) or not np.isfinite(point).all():
        raise FiducialError("FIDUCIALS_INVALID")
    return point


def marker_base_points(bundle: Path, markers, camera_to_base) -> dict[int, list[float]]:
    """Base points (m) of the detected marker centres in one RGB-D bundle.

    ``markers`` is the ``markers`` list of the worker result: dictionaries with
    ``id`` and ``centre_px``.  Each centre goes through
    :func:`robot_planner.rgbd.point_from_pixel`, which reads the median depth of
    a window around it and undistorts the colour lens.  A marker whose centre
    has no usable depth is left out instead of being guessed, because a guessed
    point would shift the fit.
    """

    points = {}
    for marker in markers:
        try:
            observation = point_from_pixel(
                Path(bundle),
                {"camera_to_base": camera_to_base},
                marker["centre_px"],
            )
        except RgbdError as error:
            if error.code != "DEPTH_NOT_AVAILABLE_AT_PIXEL":
                raise
            continue
        points[int(marker["id"])] = [
            float(value) for value in observation["position_base_m"]
        ]
    return points


def fit_plate_correction(measured, taught) -> dict:
    """Least-squares rigid plate motion that maps measured marker points onto taught ones.

    Only the ids present in both mappings take part; at least three of them are
    needed, otherwise the rotation is not determined and ``FiducialError`` with
    ``FIDUCIALS_TOO_FEW`` is raised.

    The fit rotates the measured points about their mean in the XY plane, so
    that the taught points are matched, and then translates the mean measured
    point onto the mean taught point.  ``rotation_deg`` is that rotation,
    ``translation_m`` is the translation applied after it, and ``z_offset_m`` is
    the mean taught Z minus the mean measured Z.  ``centre_m`` records the
    mean measured XY point the rotation is taken about, so
    :func:`apply_plate_correction` reproduces the fit exactly.  ``before_m`` is
    measured minus taught per marker; ``residuals_m`` is corrected minus taught
    after the fit, and ``max_residual_m`` is the largest 3D norm of those
    residuals.  All values are plain floats and JSON-safe.
    """

    common = sorted(set(measured) & set(taught))
    if len(common) < 3:
        raise FiducialError("FIDUCIALS_TOO_FEW")
    measured_points = np.asarray([_point(measured[marker_id]) for marker_id in common])
    taught_points = np.asarray([_point(taught[marker_id]) for marker_id in common])
    measured_centre = measured_points.mean(axis=0)
    taught_centre = taught_points.mean(axis=0)
    covariance = (
        (measured_points[:, :2] - measured_centre[:2]).T
        @ (taught_points[:, :2] - taught_centre[:2])
    )
    angle = math.atan2(
        float(covariance[0, 1] - covariance[1, 0]),
        float(covariance[0, 0] + covariance[1, 1]),
    )
    cosine, sine = math.cos(angle), math.sin(angle)
    rotation = np.array([[cosine, -sine], [sine, cosine]])
    translation = taught_centre[:2] - measured_centre[:2]
    # Height: a plane through the markers, not one number (2026-10-24: the
    # plate is tilted against the camera, so after a single mean offset the
    # markers still disagreed by +3.9 / -4.2 mm).  dz = a + b*(x-cx) + c*(y-cy)
    # over the measured XY, least squares; three markers fit it exactly.
    offsets = measured_points[:, :2] - measured_centre[:2]
    design = np.column_stack([np.ones(len(common)), offsets[:, 0], offsets[:, 1]])
    plane, *_ = np.linalg.lstsq(design, taught_points[:, 2] - measured_points[:, 2], rcond=None)
    z_offset = float(plane[0])

    corrected_xy = (
        (measured_points[:, :2] - measured_centre[:2]) @ rotation.T
        + measured_centre[:2]
        + translation
    )
    corrected = np.column_stack([corrected_xy, measured_points[:, 2] + design @ plane])
    residuals = corrected - taught_points
    before = measured_points - taught_points

    return {
        "ids": [int(marker_id) for marker_id in common],
        "centre_m": [float(measured_centre[0]), float(measured_centre[1])],
        "rotation_deg": float(math.degrees(angle)),
        "translation_m": [float(translation[0]), float(translation[1])],
        "z_offset_m": z_offset,
        "z_plane": [float(value) for value in plane],
        "residuals_m": {
            int(marker_id): [float(value) for value in residuals[row]]
            for row, marker_id in enumerate(common)
        },
        "max_residual_m": float(np.linalg.norm(residuals, axis=1).max()),
        "max_residual_xy_m": float(np.linalg.norm(residuals[:, :2], axis=1).max()),
        "max_residual_z_m": float(np.abs(residuals[:, 2]).max()),
        "before_m": {
            int(marker_id): [float(value) for value in before[row]]
            for row, marker_id in enumerate(common)
        },
    }


def apply_plate_correction(point_m, correction) -> list[float]:
    """Move one measured base point onto the taught plate frame.

    The point turns about ``correction["centre_m"]``, the mean XY point of the
    measured markers used in the fit, by ``rotation_deg``; then
    ``translation_m`` is added.  Z gets the height plane ``z_plane`` evaluated
    at the point's measured XY (``z_offset_m`` alone for an older result
    without a plane).  The result is the point in the frame of the taught
    marker positions, in metres.
    """

    point = _point(point_m)
    centre = _point(
        [float(correction["centre_m"][0]), float(correction["centre_m"][1]), 0.0]
    )
    angle = math.radians(float(correction["rotation_deg"]))
    cosine, sine = math.cos(angle), math.sin(angle)
    x = float(point[0]) - float(centre[0])
    y = float(point[1]) - float(centre[1])
    translation = correction["translation_m"]
    plane = correction.get("z_plane") or [float(correction["z_offset_m"]), 0.0, 0.0]
    dz = float(plane[0]) + float(plane[1]) * x + float(plane[2]) * y
    return [
        float(centre[0]) + cosine * x - sine * y + float(translation[0]),
        float(centre[1]) + sine * x + cosine * y + float(translation[1]),
        float(point[2]) + dz,
    ]
