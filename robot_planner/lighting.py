"""Pure lighting assessment for captured RGB-D bundles.

The module reads a ``.rgbd`` folder written by ``camera_worker.py`` or by a
camera driver (capture bundle v2) and has no camera, planner or robot import,
so it can be called from ``core.py`` before a pick and from a test without a
device.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

from .bundle import sanitize_depth


class LightingError(RuntimeError):
    """A lighting check could not be answered from the given evidence."""

    def __init__(self, code: str):
        super().__init__(code)
        self.code = code


# Per-measure tolerances for compare(). Luminance and contrast are in 8-bit
# luminance levels (0-255); the fractions are in 0-1 image fractions.
DEFAULT_TOLERANCE = {
    "mean_luminance": 12.0,
    "median_luminance": 12.0,
    "contrast": 15.0,
    "overexposed_fraction": 0.05,
    "underexposed_fraction": 0.05,
    "depth_valid_fraction": 0.1,
}

# Keys compare() looks at, in report order.
_COMPARED_MEASURES = tuple(DEFAULT_TOLERANCE)


def _load_color(bundle: Path) -> np.ndarray:
    try:
        with Image.open(bundle / "color.png") as image:
            rgb = np.asarray(image.convert("RGB"), dtype=np.float64)
    except (OSError, ValueError) as error:
        raise LightingError("LIGHTING_COLOR_UNREADABLE") from error
    if rgb.ndim != 3 or rgb.shape[2] != 3 or not rgb.size:
        raise LightingError("LIGHTING_COLOR_INVALID")
    return rgb[..., 0] * 0.299 + rgb[..., 1] * 0.587 + rgb[..., 2] * 0.114


def _load_depth(bundle: Path) -> np.ndarray:
    try:
        raw = np.load(bundle / "depth_raw.npy", allow_pickle=False)
    except (OSError, ValueError) as error:
        raise LightingError("LIGHTING_DEPTH_UNREADABLE") from error
    if raw.ndim != 2 or not raw.size:
        raise LightingError("LIGHTING_DEPTH_INVALID")
    # A v2 driver may write float32 depth in millimetres with NaN for a depth
    # hole.  NaN already counts as invalid for ``> 0``, but sanitising keeps it
    # out of anything else this module may compute from the depth.
    return sanitize_depth(raw)


def _pixel_region(region, width, height):
    if (
        not isinstance(region, (list, tuple))
        or len(region) != 4
        or any(not isinstance(value, (int, float)) or isinstance(value, bool) for value in region)
        or min(region) < 0
        or region[0] + region[2] > 1
        or region[1] + region[3] > 1
        or region[2] <= 0
        or region[3] <= 0
    ):
        raise LightingError("LIGHTING_REGION_INVALID")
    x0, y0 = int(region[0] * width), int(region[1] * height)
    x1, y1 = int((region[0] + region[2]) * width), int((region[1] + region[3]) * height)
    if not (0 <= x0 < x1 <= width and 0 <= y0 < y1 <= height):
        raise LightingError("LIGHTING_REGION_INVALID")
    return x0, y0, x1, y1


def assess(bundle: Path, region: list[float] | None = None) -> dict:
    """Measure the light in a captured ``.rgbd`` bundle.

    ``region`` is ``[x, y, width, height]`` as fractions of the image, the same
    convention as ``rgbd.detect_parts``; the whole image is used when it is
    ``None``. Luminance is the BT.601 level of the stored color image (0-255).
    Overexposure counts pixels at a luminance of at least 250 and underexposure
    pixels at 5 or less. Depth validity counts non-zero raw depth samples.
    """

    bundle = Path(bundle)
    luminance = _load_color(bundle)
    depth = _load_depth(bundle)
    height, width = luminance.shape
    if depth.shape != (height, width):
        raise LightingError("LIGHTING_SIZE_MISMATCH")
    if region is None:
        region = [0.0, 0.0, 1.0, 1.0]
    x0, y0, x1, y1 = _pixel_region(region, width, height)
    patch = luminance[y0:y1, x0:x1]
    depth_patch = depth[y0:y1, x0:x1]
    p05, p95 = (float(value) for value in np.percentile(patch, (5, 95)))
    return {
        "width": int(width),
        "height": int(height),
        "region": [float(value) for value in region],
        "mean_luminance": round(float(np.mean(patch)), 4),
        "median_luminance": round(float(np.median(patch)), 4),
        "overexposed_fraction": round(float(np.mean(patch >= 250)), 6),
        "underexposed_fraction": round(float(np.mean(patch <= 5)), 6),
        "contrast": round(p95 - p05, 4),
        "depth_valid_fraction": round(float(np.mean(depth_patch > 0)), 6),
    }


def compare(reference: dict, current: dict, tolerance: dict | None = None) -> dict:
    """Compare a lighting assessment with a stored reference.

    ``tolerance`` maps a measure name to the largest absolute deviation that
    still counts as unchanged and overrides ``DEFAULT_TOLERANCE`` per measure,
    in the unit of that measure: luminance levels (0-255) for
    ``mean_luminance``, ``median_luminance`` and ``contrast``, and image
    fractions (0-1) for ``overexposed_fraction``, ``underexposed_fraction`` and
    ``depth_valid_fraction``. A measure missing from the reference or from the
    current result is not compared.

    Returns ``ok`` plus one entry per measure outside its tolerance with
    ``measure``, ``reference``, ``current`` and ``allowed_deviation``.
    """

    limits = dict(DEFAULT_TOLERANCE)
    if tolerance:
        limits.update(tolerance)
    failures = []
    for measure, allowed in limits.items():
        if measure not in _COMPARED_MEASURES:
            raise LightingError("LIGHTING_TOLERANCE_UNKNOWN")
        if measure not in reference or measure not in current:
            continue
        expected, actual = reference[measure], current[measure]
        if not isinstance(expected, (int, float)) or not isinstance(actual, (int, float)):
            continue
        deviation = round(abs(float(actual) - float(expected)), 6)
        if deviation > float(allowed):
            failures.append(
                {
                    "measure": measure,
                    "reference": expected,
                    "current": actual,
                    "allowed_deviation": float(allowed),
                }
            )
    return {"ok": not failures, "failures": failures}
