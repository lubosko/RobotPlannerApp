"""Lens distortion of the colour camera, for turning a pixel into a viewing ray.

The Gemini 335 reports a Brown-Conrady model for its colour lens (stored in
every capture's ``report.json`` as ``rgb_distortion``). The ChArUco
calibration already uses it; a pixel picked in the colour image (a model
detection, a click) must use it too, or the ray points slightly off, more so
towards the corners of the image.
"""

from __future__ import annotations

import json
import math
from pathlib import Path


NAMES = ("k1", "k2", "k3", "k4", "k5", "k6", "p1", "p2")


def distortion_from_report(report: dict) -> dict | None:
    """The coefficients of a capture report, or None when it has none."""

    value = (report or {}).get("rgb_distortion")
    if not isinstance(value, dict):
        return None
    model = str(value.get("model", "")).rsplit(".", 1)[-1]
    if model not in ("BROWN_CONRADY", "BROWN_CONRADY_K6"):
        return None
    try:
        coefficients = {name: float(value.get(name, 0.0) or 0.0) for name in NAMES}
    except (TypeError, ValueError):
        return None
    if not all(math.isfinite(number) for number in coefficients.values()):
        return None
    return coefficients


def bundle_distortion(bundle: Path) -> dict | None:
    try:
        report = json.loads((Path(bundle) / "report.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return distortion_from_report(report)


def _distort(x, y, d):
    r2 = x * x + y * y
    radial = (1 + d["k1"] * r2 + d["k2"] * r2 * r2 + d["k3"] * r2 ** 3) / (
        1 + d["k4"] * r2 + d["k5"] * r2 * r2 + d["k6"] * r2 ** 3
    )
    xd = x * radial + 2 * d["p1"] * x * y + d["p2"] * (r2 + 2 * x * x)
    yd = y * radial + d["p1"] * (r2 + 2 * y * y) + 2 * d["p2"] * x * y
    return xd, yd


def normalized_ray(u, v, fx, fy, cx, cy, distortion=None):
    """Undistorted normalised coordinates (x, y) of the ray through pixel (u, v).

    Without coefficients this is the plain pinhole model. With them the
    distortion is inverted by fixed-point iteration, as OpenCV's
    ``undistortPoints`` does; the residual is checked so that a divergent
    case falls back to the pinhole value instead of a wrong ray.
    """

    xd = (float(u) - cx) / fx
    yd = (float(v) - cy) / fy
    if not distortion:
        return xd, yd
    x, y = xd, yd
    for _ in range(20):
        px, py = _distort(x, y, distortion)
        x, y = x - (px - xd), y - (py - yd)
    px, py = _distort(x, y, distortion)
    if not (math.isfinite(x) and math.isfinite(y)) or math.hypot(px - xd, py - yd) > 1e-6:
        return xd, yd
    return x, y
