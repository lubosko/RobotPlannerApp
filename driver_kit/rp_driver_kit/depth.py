# SPDX-License-Identifier: Apache-2.0
"""Depth reduction and pinhole reprojection, with no vendor dependencies."""

import numpy as np


def reduce_depth_median(frames, minimum_samples):
    """Lower median of nonzero samples; preserve the original integer behavior."""
    arrays = [np.asarray(frame) for frame in frames]
    if not arrays:
        raise ValueError("At least one depth frame is required")
    shape = arrays[0].shape
    if arrays[0].ndim != 2 or any(array.shape != shape for array in arrays):
        raise ValueError("Depth frames must be two-dimensional and share one shape")
    if not 1 <= minimum_samples <= len(arrays):
        raise ValueError("minimum_samples must be between 1 and the number of frames")
    depth = np.stack(arrays).astype(np.int32)
    missing = depth == 0
    # Missing samples sort after every valid uint16 measurement.
    ordered = np.where(missing, np.iinfo(np.int32).max, depth)
    ordered.sort(axis=0)
    counts = np.count_nonzero(~missing, axis=0)
    index = np.clip((counts - 1) // 2, 0, len(arrays) - 1)
    median = np.take_along_axis(ordered, index[np.newaxis, :, :], axis=0)[0]
    reduced = np.where(counts >= minimum_samples, median, 0)
    return reduced.astype(arrays[0].dtype)


def reduce_depth_median_float32(frames, minimum_samples):
    """Lower median in millimetres; zero and NaN are missing, output uses NaN."""
    arrays = [np.asarray(frame) for frame in frames]
    if not arrays or any(a.dtype != np.float32 or a.ndim != 2 or a.shape != arrays[0].shape for a in arrays):
        raise ValueError("Expected equally shaped two-dimensional float32 frames")
    if not 1 <= minimum_samples <= len(arrays):
        raise ValueError("Invalid minimum_samples")
    values = np.stack(arrays)
    if np.any(np.isinf(values) | (values < 0)):
        raise ValueError("Negative or infinite depth")
    valid = np.isfinite(values) & (values > 0)
    ordered = np.sort(np.where(valid, values, np.inf), axis=0)
    counts = valid.sum(axis=0)
    index = np.maximum((counts - 1) // 2, 0)
    median = np.take_along_axis(ordered, index[None], axis=0)[0]
    return np.where(counts >= minimum_samples, median, np.nan).astype(np.float32)


def validate_intrinsic(intrinsic, width, height):
    if intrinsic["width"] != width or intrinsic["height"] != height:
        raise ValueError("Intrinsic dimensions do not match the image")
    values = [intrinsic[key] for key in ("fx", "fy", "cx", "cy")]
    if any(isinstance(v, bool) or not isinstance(v, (int, float)) or not np.isfinite(v) for v in values):
        raise ValueError("Intrinsic parameters must be finite numbers")
    fx, fy, cx, cy = values
    if fx <= 0 or fy <= 0 or not 0 <= cx < width or not 0 <= cy < height:
        raise ValueError("Invalid pinhole parameters")


def align_depth_to_color(depth, depth_intrinsic, color_intrinsic, rotation,
                         translation_mm, output_size, *, scale_mm=1.0):
    """Reproject to (width, height); nearest pixel, nearest positive Z wins.

    Input is uint16 with scale_mm or float32 millimetres. Extrinsics transform
    column vectors as R @ point + translation_mm. Unfilled pixels are NaN.
    """
    from .bundle import depth_mm

    values = depth_mm(depth, scale_mm)
    width, height = output_size
    if type(width) is not int or type(height) is not int or width < 1 or height < 1:
        raise ValueError("output_size must contain positive integer width and height")
    validate_intrinsic(depth_intrinsic, values.shape[1], values.shape[0])
    validate_intrinsic(color_intrinsic, width, height)
    rotation = np.asarray(rotation, dtype=np.float64)
    translation = np.asarray(translation_mm, dtype=np.float64)
    if rotation.shape != (3, 3) or translation.shape != (3,) or not np.all(np.isfinite(rotation)) or not np.all(np.isfinite(translation)):
        raise ValueError("Extrinsics must be finite 3x3 rotation and 3-vector translation")
    if not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-5) or not np.isclose(np.linalg.det(rotation), 1, atol=1e-5):
        raise ValueError("rotation must be a proper orthonormal rotation")
    y, x = np.nonzero(np.isfinite(values) & (values > 0))
    z = values[y, x]
    points = np.stack(((x - depth_intrinsic["cx"]) * z / depth_intrinsic["fx"],
                       (y - depth_intrinsic["cy"]) * z / depth_intrinsic["fy"], z))
    points = rotation @ points + translation[:, None]
    points = points[:, np.isfinite(points).all(axis=0) & (points[2] > 0)]
    z = points[2]
    u = np.floor(color_intrinsic["fx"] * points[0] / z + color_intrinsic["cx"] + 0.5)
    v = np.floor(color_intrinsic["fy"] * points[1] / z + color_intrinsic["cy"] + 0.5)
    inside = (u >= 0) & (u < width) & (v >= 0) & (v < height)
    output = np.full(width * height, np.inf, dtype=np.float32)
    np.minimum.at(output, v[inside].astype(np.int64) * width + u[inside].astype(np.int64), z[inside])
    output[~np.isfinite(output)] = np.nan
    return output.reshape(height, width)
