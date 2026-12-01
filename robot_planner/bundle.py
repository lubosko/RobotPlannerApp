"""Reading of capture bundles, contract v2 and every older version.

The functions are pure over one ``.rgbd`` folder and import only the standard
library and numpy, so the host can call them right after a camera driver wrote
a bundle and the detection code can call them for every capture.  A v2 bundle
must give the same array, dtype and scale as the v1 bundle it replaces.

Contract: ``docs/CAMERA_CONTRACT.md``, sections 2.2 (depth values), 2.3
(``report.json``), 2.4 (consistency checks) and 2.5 (version 1 bundles).
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np


DISTORTION_MODELS = ("BROWN_CONRADY", "BROWN_CONRADY_K6", "NONE")
DISTORTION_NAMES = ("k1", "k2", "k3", "k4", "k5", "k6", "p1", "p2")
DEPTH_DTYPES = ("uint16", "float32")

# The colour image is only needed for its size, so the PNG header is read
# instead of decoding the pixels; the contract names the standard library and
# numpy as the only allowed dependencies.
_PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"

# The checks of section 2.4 allow 1 % of the image for ``valid_fraction`` and
# 1 mm for the depth percentiles, because a driver writes them from the same
# array and may round them.
VALID_FRACTION_TOLERANCE = 0.01
DEPTH_PERCENTILE_TOLERANCE_MM = 1.0


def read_report(bundle) -> dict:
    """The report of one bundle, with v1 fields also under their v2 names.

    ``contract`` is 1 when the report has none.  Original fields are kept.  A
    version 1 report gets the equivalences of contract section 2.5:

    - ``camera.model`` from ``device`` and ``camera.firmware``, ``connection``
      and ``sdk`` from the fields of those names (no serial number exists);
    - ``depth.averaged_frames`` and ``depth.averaging_min_samples`` from
      ``depth.median_frames`` and ``depth.median_min_samples``;
    - ``depth.dtype`` is ``uint16``;
    - ``projection_intrinsic`` from ``intrinsics.depth_intrinsic`` when it is
      missing, as the readers have always fallen back to it;
    - ``rgb_distortion`` is zero distortion (model ``NONE``) when it is
      missing, and the SDK prefix of its model is removed
      (``OBCameraDistortionModel.BROWN_CONRADY_K6`` becomes
      ``BROWN_CONRADY_K6``).

    Raises ``OSError`` when the file cannot be read and ``ValueError`` when it
    is not a JSON object.
    """

    return _with_equivalences(_report_object(bundle))


def _report_object(bundle) -> dict:
    """The parsed ``report.json`` of one bundle; ``ValueError`` if it is no object."""

    path = Path(bundle) / "report.json"
    report = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(report, dict):
        raise ValueError("report.json is not a JSON object")
    return report


def _with_equivalences(report: dict) -> dict:
    """``report`` with ``contract`` set and the v1 names of section 2.5 filled."""

    if report.get("contract") is None:
        report["contract"] = 1
    if _contract_number(report) < 2:
        _apply_v1_equivalences(report)
    return report


def load_depth(bundle, report) -> tuple[np.ndarray, float]:
    """The depth of one bundle and the millimetres of one stored unit.

    ``depth > 0`` marks a measured pixel and ``depth * scale_mm`` is
    millimetres.  A ``uint16`` map is returned unchanged with the
    ``depth.scale_mm`` of the report.  A floating (``float32``) map holds
    millimetres directly, so NaN, infinity and negative values become 0 and the
    scale is 1.0.  That keeps NaN out of medians and means downstream; a NaN
    already compares as invalid for ``> 0``, but it would poison arithmetic.

    Other integer maps are returned unchanged with the reported scale too, so a
    bundle older than the contract still reads as it did.
    """

    raw = np.load(Path(bundle) / "depth_raw.npy", allow_pickle=False)
    if np.issubdtype(raw.dtype, np.floating):
        return sanitize_depth(raw), 1.0
    return raw, _reported_scale(report)


def sanitize_depth(raw: np.ndarray) -> np.ndarray:
    """``raw`` with NaN, infinity and negative values replaced by 0.

    Integer maps are returned unchanged (the same object); floating maps are
    copied, so the caller's array is never modified.
    """

    if not np.issubdtype(raw.dtype, np.floating):
        return raw
    clean = raw.copy()
    clean[~np.isfinite(clean)] = 0
    clean[clean < 0] = 0
    return clean


def validate_bundle(bundle) -> list[dict]:
    """Check one bundle and return a list of problems; empty means valid.

    Every problem is ``{"code": ..., "message": ...}``.  The five consistency
    checks of contract section 2.4 are covered: image and intrinsic sizes,
    depth dtype and valid values, depth statistics, intrinsics, and finite
    distortion coefficients.  Structural file problems are reported too, and
    so are the rules of 2.1-2.3 that make the checks meaningful: a bundle with
    ``"passed": false`` is incomplete, ``depth.scale_mm`` must be usable, a
    ``float32`` map must declare scale 1.0, and it may not carry negative
    values or infinities (NaN is the documented "no measurement").
    """

    bundle = Path(bundle)
    problems: list[dict] = []
    try:
        report = _report_object(bundle)
    except (OSError, ValueError) as error:
        return [_problem("BUNDLE_REPORT_INVALID", f"report.json is unreadable: {error}")]

    # Contract section 2.5: whenever ``aligned`` is false the depth map is not
    # aligned to the colour image, so it is checked against the depth sensor
    # parameters instead, whether or not the report also has
    # ``projection_intrinsic``.  Remember whether that field was written before
    # the v1 equivalences fill it from those parameters.
    projection_was_missing = not _mapping(report.get("projection_intrinsic"))
    _with_equivalences(report)
    version = _contract_number(report)
    depth_info = _mapping(report.get("depth"))
    intrinsic = _mapping(report.get("projection_intrinsic")) or None
    intrinsics = _mapping(report.get("intrinsics"))
    depth_intrinsic = _mapping(intrinsics.get("depth_intrinsic")) if intrinsics else None
    unaligned = report.get("aligned") is False

    color_size = None
    try:
        color_size = _png_size(bundle / "color.png")
    except (OSError, ValueError) as error:
        problems.append(_problem("BUNDLE_COLOR_INVALID", f"color.png is unreadable: {error}"))

    raw = None
    try:
        raw = np.load(bundle / "depth_raw.npy", allow_pickle=False)
    except (OSError, ValueError) as error:
        problems.append(_problem("BUNDLE_DEPTH_INVALID", f"depth_raw.npy is unreadable: {error}"))

    if report.get("passed") is not True:
        problems.append(_problem("BUNDLE_NOT_PASSED", "report.json does not say passed: true"))

    _check_sizes(
        problems,
        color_size,
        raw,
        intrinsic,
        depth_intrinsic,
        unaligned,
    )
    # ``projection_intrinsic`` describes the image the reader presents it for:
    # the depth image when it was filled from ``intrinsics.depth_intrinsic``,
    # otherwise the colour image.
    image_size = (
        (int(raw.shape[1]), int(raw.shape[0]))
        if unaligned and projection_was_missing and raw is not None and raw.ndim == 2
        else color_size
    )
    _check_intrinsics(problems, intrinsic, image_size, raw)

    if raw is None:
        _check_distortion(problems, report)
        return problems
    if raw.ndim != 2:
        problems.append(
            _problem("BUNDLE_DEPTH_INVALID", f"depth_raw.npy has shape {raw.shape}, not two dimensions")
        )
        _check_distortion(problems, report)
        return problems

    declared = depth_info.get("dtype")
    if declared is None and version < 2:
        declared = "uint16"
    dtype_ok = _check_dtype(problems, raw, declared)

    floating = np.issubdtype(raw.dtype, np.floating)
    scale = _reported_scale(report)
    scale_ok = 0.0 < scale < 100.0
    if not scale_ok:
        problems.append(
            _problem("BUNDLE_DEPTH_SCALE", f"depth.scale_mm is {scale}, not between 0 and 100")
        )
    elif floating and not math.isclose(scale, 1.0):
        problems.append(
            _problem(
                "BUNDLE_DEPTH_SCALE",
                f"a float32 depth map must declare scale_mm 1.0, not {scale}",
            )
        )
        scale_ok = False

    valid = _valid_pixels(raw, floating)
    if floating:
        forbidden = int(np.count_nonzero(np.isinf(raw) | (raw < 0)))
        if forbidden:
            problems.append(
                _problem(
                    "BUNDLE_DEPTH_VALUES",
                    f"depth_raw.npy holds {forbidden} negative or infinite values",
                )
            )
    if not bool(np.any(valid)):
        problems.append(_problem("BUNDLE_DEPTH_EMPTY", "depth_raw.npy has no measured value"))
    elif dtype_ok and scale_ok:
        _check_statistics(problems, depth_info, raw, valid, 1.0 if floating else scale)

    _check_distortion(problems, report)
    return problems


def _contract_number(report) -> int:
    """The contract number of a report, 1 when it is missing or unusable."""

    try:
        number = int((report or {}).get("contract", 1))
    except (TypeError, ValueError, AttributeError):
        return 1
    return number if number >= 1 else 1


def _apply_v1_equivalences(report: dict) -> None:
    """Fill the v2 names of section 2.5 without overwriting a v2 field."""

    camera_fields = {
        "model": "device",
        "firmware": "firmware",
        "connection": "connection",
        "sdk": "sdk",
    }
    if any(name in report for name in camera_fields.values()):
        camera = _mapping(report.get("camera")) or {}
        for v2_name, v1_name in camera_fields.items():
            if v2_name not in camera and v1_name in report:
                camera[v2_name] = report[v1_name]
        report["camera"] = camera

    depth = _mapping(report.get("depth"))
    if depth:
        if "averaged_frames" not in depth and "median_frames" in depth:
            depth["averaged_frames"] = depth["median_frames"]
        if "averaging_min_samples" not in depth and "median_min_samples" in depth:
            depth["averaging_min_samples"] = depth["median_min_samples"]
        if "dtype" not in depth:
            depth["dtype"] = "uint16"
        report["depth"] = depth

    projection = _mapping(report.get("projection_intrinsic"))
    if not projection:
        # The first bundles (2026-09) kept the only usable parameters in
        # ``intrinsics.depth_intrinsic`` and the readers have always fallen
        # back to them.
        intrinsics = _mapping(report.get("intrinsics"))
        fallback = _mapping(intrinsics.get("depth_intrinsic")) if intrinsics else None
        if fallback:
            report["projection_intrinsic"] = dict(fallback)

    distortion = report.get("rgb_distortion")
    if isinstance(distortion, dict):
        if "model" in distortion:
            distortion["model"] = str(distortion["model"]).rsplit(".", 1)[-1]
    elif distortion is None:
        report["rgb_distortion"] = {
            "model": "NONE",
            **{name: 0.0 for name in DISTORTION_NAMES},
        }


def _mapping(value):
    """``value`` when it is a dict, else None (JSON is not trusted)."""

    return value if isinstance(value, dict) else None


def _reported_scale(report) -> float:
    """``depth.scale_mm`` as a number, 0.0 when it is missing or unusable."""

    depth = _mapping((report or {}).get("depth"))
    if not depth or "scale_mm" not in depth:
        return 0.0
    try:
        scale = float(depth["scale_mm"])
    except (TypeError, ValueError):
        return 0.0
    return scale if math.isfinite(scale) else 0.0


def _number(mapping, key):
    """A finite float under ``key``, or None when it is absent or unusable."""

    if not isinstance(mapping, dict) or key not in mapping:
        return None
    value = mapping[key]
    if isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _png_size(path: Path) -> tuple[int, int]:
    """Width and height from the IHDR chunk of a PNG, without decoding it."""

    with open(path, "rb") as file:
        header = file.read(24)
    if len(header) < 24 or header[:8] != _PNG_SIGNATURE or header[12:16] != b"IHDR":
        raise ValueError("not a PNG with an IHDR header")
    width = int.from_bytes(header[16:20], "big")
    height = int.from_bytes(header[20:24], "big")
    if width <= 0 or height <= 0:
        raise ValueError("PNG declares an empty image")
    return width, height


def _problem(code: str, message: str) -> dict:
    return {"code": code, "message": message}


def _check_sizes(
    problems, color_size, raw, intrinsic, depth_intrinsic=None, unaligned=False
) -> None:
    """Check 1 of section 2.4: the size declarations agree.

    Contract section 2.5: when ``aligned`` is false the depth map has another
    size than the colour image, so the comparison with the colour image does
    not apply.  The depth is checked against ``intrinsics.depth_intrinsic``
    instead, whether or not the report also has ``projection_intrinsic``; when
    those depth parameters are missing there is nothing left to compare.
    """

    if raw is None or raw.ndim != 2:
        return
    depth_size = (int(raw.shape[1]), int(raw.shape[0]))
    if unaligned:
        if depth_intrinsic is None:
            return
        width = _number(depth_intrinsic, "width")
        height = _number(depth_intrinsic, "height")
        if width is None or height is None:
            problems.append(
                _problem(
                    "BUNDLE_SIZE_MISMATCH",
                    "intrinsics.depth_intrinsic declares no usable width and height",
                )
            )
            return
        _append_size_problem(
            problems,
            [
                ("depth_raw.npy", depth_size),
                ("intrinsics.depth_intrinsic", (int(width), int(height))),
            ],
        )
        return
    if color_size is None:
        return
    declared = [("color.png", color_size), ("depth_raw.npy", depth_size)]
    if intrinsic is not None:
        width = _number(intrinsic, "width")
        height = _number(intrinsic, "height")
        if width is None or height is None:
            problems.append(
                _problem(
                    "BUNDLE_SIZE_MISMATCH",
                    "projection_intrinsic declares no usable width and height",
                )
            )
            return
        declared.append(("projection_intrinsic", (int(width), int(height))))
    _append_size_problem(problems, declared)


def _append_size_problem(problems, declared) -> None:
    sizes = {size for _, size in declared}
    if len(sizes) > 1:
        problems.append(
            _problem(
                "BUNDLE_SIZE_MISMATCH",
                "; ".join(f"{name} is {width} x {height}" for name, (width, height) in declared),
            )
        )


def _check_intrinsics(problems, intrinsic, color_size, raw) -> None:
    """Check 4 of section 2.4: positive focal lengths, centre inside the image."""

    if intrinsic is None:
        problems.append(_problem("BUNDLE_INTRINSICS_INVALID", "projection_intrinsic is missing"))
        return
    names = ("fx", "fy", "cx", "cy")
    values = {name: _number(intrinsic, name) for name in names}
    missing = [name for name in names if values[name] is None]
    if missing:
        problems.append(
            _problem(
                "BUNDLE_INTRINSICS_INVALID",
                f"projection_intrinsic has no finite {', '.join(missing)}",
            )
        )
        return
    if values["fx"] <= 0 or values["fy"] <= 0:
        problems.append(
            _problem(
                "BUNDLE_INTRINSICS_INVALID",
                f"focal lengths {values['fx']} and {values['fy']} are not positive",
            )
        )
        return
    if color_size is not None:
        width, height = color_size
    elif raw is not None and raw.ndim == 2:
        height, width = int(raw.shape[0]), int(raw.shape[1])
    else:
        return
    cx, cy = values["cx"], values["cy"]
    if not (0.0 <= cx < width and 0.0 <= cy < height):
        problems.append(
            _problem(
                "BUNDLE_INTRINSICS_INVALID",
                f"principal point ({cx}, {cy}) is outside the {width} x {height} image",
            )
        )


def _check_dtype(problems, raw, declared) -> bool:
    """Check 2a of section 2.4: the depth map has the declared dtype."""

    if declared is None:
        problems.append(_problem("BUNDLE_DEPTH_DTYPE", "depth.dtype is missing"))
        return False
    if declared not in DEPTH_DTYPES:
        problems.append(
            _problem("BUNDLE_DEPTH_DTYPE", f"depth.dtype {declared!r} is not {' or '.join(DEPTH_DTYPES)}")
        )
        return False
    if str(raw.dtype) != declared:
        problems.append(
            _problem(
                "BUNDLE_DEPTH_DTYPE",
                f"depth_raw.npy is {raw.dtype} but the report declares {declared}",
            )
        )
        return False
    return True


def _valid_pixels(raw, floating) -> np.ndarray:
    """Pixels that carry a measurement, out of medians and means downstream."""

    if floating:
        return np.isfinite(raw) & (raw > 0)
    return raw > 0


def _check_statistics(problems, depth_info, raw, valid, scale_mm) -> None:
    """Check 3 of section 2.4: the reported statistics match the depth map."""

    measured = int(np.count_nonzero(valid))
    fraction = measured / float(raw.size)

    reported = _number(depth_info, "valid_fraction")
    if reported is None:
        problems.append(
            _problem("BUNDLE_STATS_MISMATCH", "depth.valid_fraction is missing or not a finite number")
        )
    elif abs(reported - fraction) > VALID_FRACTION_TOLERANCE:
        problems.append(
            _problem(
                "BUNDLE_STATS_MISMATCH",
                f"depth.valid_fraction is {reported}, the depth has {fraction}",
            )
        )

    percentiles = _statistics_values(raw, valid, scale_mm)
    reported_percentiles = {}
    missing = []
    for name in ("p05_mm", "median_mm", "p95_mm"):
        value = _number(depth_info, name)
        reported_percentiles[name] = value
        if value is None:
            missing.append(name)
            problems.append(
                _problem("BUNDLE_STATS_MISMATCH", f"depth.{name} is missing or not a finite number")
            )
    if missing:
        return
    low, middle, high = (
        reported_percentiles["p05_mm"],
        reported_percentiles["median_mm"],
        reported_percentiles["p95_mm"],
    )
    if not (low <= middle <= high):
        problems.append(
            _problem(
                "BUNDLE_STATS_MISMATCH",
                f"depth percentiles are not ordered: p05 {low}, median {middle}, p95 {high}",
            )
        )
    for name, expected in zip(("p05_mm", "median_mm", "p95_mm"), percentiles):
        if abs(reported_percentiles[name] - float(expected)) > DEPTH_PERCENTILE_TOLERANCE_MM:
            problems.append(
                _problem(
                    "BUNDLE_STATS_MISMATCH",
                    f"depth.{name} is {reported_percentiles[name]}, the depth gives {float(expected)}",
                )
            )


def _statistics_values(raw, valid, scale_mm):
    """The 5th percentile, median and 95th percentile of the valid depth in mm."""

    values = raw[valid].astype(float)
    if scale_mm != 1.0:
        values = values * scale_mm
    p05, median, p95 = np.percentile(values, (5, 50, 95))
    return float(p05), float(median), float(p95)


def _check_distortion(problems, report) -> None:
    """Check 5 of section 2.4: every recorded coefficient is finite."""

    distortion = report.get("rgb_distortion")
    if not isinstance(distortion, dict):
        problems.append(
            _problem("BUNDLE_DISTORTION_INVALID", "rgb_distortion is missing or not an object")
        )
        return
    model = str(distortion.get("model", "")).rsplit(".", 1)[-1]
    if model not in DISTORTION_MODELS:
        problems.append(
            _problem(
                "BUNDLE_DISTORTION_INVALID",
                f"rgb_distortion.model {model!r} is not {' or '.join(DISTORTION_MODELS)}",
            )
        )
    for name in DISTORTION_NAMES:
        if name not in distortion:
            # Missing coefficients count as 0 (contract section 2.3).
            continue
        value = distortion[name]
        try:
            number = float(value)
        except (TypeError, ValueError):
            number = None
        if number is None or not math.isfinite(number):
            problems.append(
                _problem(
                    "BUNDLE_DISTORTION_INVALID",
                    f"rgb_distortion.{name} is not a finite number",
                )
            )
