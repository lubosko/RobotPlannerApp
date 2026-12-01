# SPDX-License-Identifier: Apache-2.0
"""Capture bundle v2 writer and v1/v2 consistency validator."""

from copy import deepcopy
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
import time
import zlib

import numpy as np

from .depth import validate_intrinsic
from .errors import DriverError
from .png import read_png, write_png

COEFFICIENTS = ("k1", "k2", "k3", "k4", "k5", "k6", "p1", "p2")


def _number(value):
    return not isinstance(value, bool) and isinstance(value, (int, float)) and np.isfinite(value)


def depth_mm(depth, scale_mm=1.0):
    depth = np.asarray(depth)
    if depth.ndim != 2 or depth.dtype not in (np.dtype("uint16"), np.dtype("float32")) or not depth.size:
        raise ValueError("Depth must be a nonempty two-dimensional uint16 or float32 array")
    if not _number(scale_mm) or not 0 < scale_mm < 100:
        raise ValueError("scale_mm must be finite and between 0 and 100")
    if depth.dtype == np.float32 and scale_mm != 1:
        raise ValueError("float32 depth must use scale_mm 1.0")
    if np.any(np.isinf(depth) | (depth < 0)):
        raise ValueError("Depth contains negative values or infinities")
    return depth.astype(np.float64) * scale_mm


def depth_statistics(depth, scale_mm=1.0):
    values = depth_mm(depth, scale_mm)
    valid = values[np.isfinite(values) & (values > 0)]
    if not valid.size:
        raise ValueError("Depth has no valid measurements")
    p05, median, p95 = np.percentile(valid, [5, 50, 95])
    return {"valid_fraction": float(valid.size / values.size), "p05_mm": float(p05),
            "median_mm": float(median), "p95_mm": float(p95)}


def depth_preview(depth, scale_mm=1.0):
    """TURBO polynomial approximation, clamped to 0..3000 mm.

    Polynomial coefficients from Google's published Turbo colormap fit:
    https://gist.github.com/mikhailov-work/0d177465a8151eb6ede1768d51d1a5c1
    """
    values = depth_mm(depth, scale_mm)
    valid = np.isfinite(values) & (values > 0)
    x = np.where(valid, np.clip(values / 3000, 0, 1), 0)
    coefficients = (
        (0.13572138, 4.61539260, -42.66032258, 132.13108234, -152.94239396, 59.28637943),
        (0.09140261, 2.19418839, 4.84296658, -14.18503333, 4.27729857, 2.82956604),
        (0.10667330, 12.64194608, -60.58204836, 110.36276771, -89.90310912, 27.34824973),
    )
    rgb = np.stack([np.polynomial.polynomial.polyval(x, c) for c in coefficients], axis=-1)
    rgb = np.rint(np.clip(rgb, 0, 1) * 255).astype(np.uint8)
    rgb[~valid] = 0
    return rgb


def _settings_report(settings):
    if not isinstance(settings, dict) or any(not isinstance(settings.get(k), dict) for k in ("requested", "applied", "ranges")):
        raise ValueError("camera_settings requires requested, applied and ranges objects")
    if not isinstance(settings.get("unsupported"), list) or any(not isinstance(k, str) for k in settings["unsupported"]):
        raise ValueError("camera_settings.unsupported must be a string list")


def _normalize(report):
    report = deepcopy(report)
    legacy = "contract" not in report
    if legacy:
        report["contract"] = 1
        report["camera"] = {"model": report.get("device"), "firmware": report.get("firmware"), "serial": None}
        report["depth"]["dtype"] = "uint16"
        for old, new in (("median_frames", "averaged_frames"), ("median_min_samples", "averaging_min_samples")):
            if old in report["depth"]:
                report["depth"][new] = report["depth"][old]
        if "projection_intrinsic" not in report:
            report["projection_intrinsic"] = report["intrinsics"]["depth_intrinsic"]
        report.setdefault("rgb_distortion", {"model": "NONE"})
        report["rgb_distortion"]["model"] = report["rgb_distortion"]["model"].split(".")[-1]
    elif type(report["contract"]) is not int or report["contract"] != 2:
        raise ValueError("Unsupported bundle contract")
    return report, legacy


def _validate(report, color, depth):
    if report.get("passed") is not True:
        raise ValueError("Bundle is incomplete")
    timestamp = datetime.fromisoformat(report["timestamp"])
    if timestamp.tzinfo is None or timestamp.utcoffset() is None:
        raise ValueError("timestamp requires a time zone")
    legacy = report["contract"] == 1
    if not legacy:
        camera = report["camera"]
        if any(not isinstance(camera.get(k), str) or not camera[k] for k in ("vendor", "model", "serial", "driver", "driver_version")):
            raise ValueError("Camera identity is incomplete")
        if report.get("aligned") is not True:
            raise ValueError("v2 depth must be aligned")
        _settings_report(report["camera_settings"])
    if color.dtype != np.uint8 or color.ndim != 3 or color.shape[2] != 3:
        raise ValueError("color.png must be 8-bit RGB")
    height, width = color.shape[:2]
    for section in (report["color"], report["depth"]):
        if type(section["width"]) is not int or type(section["height"]) is not int or (section["width"], section["height"]) != (width, height):
            raise ValueError("Declared image dimensions disagree")
    metadata = report["depth"]
    if depth.shape != (height, width) or str(depth.dtype) != metadata["dtype"]:
        raise ValueError("Depth dimensions or dtype disagree")
    stats = depth_statistics(depth, metadata["scale_mm"])
    for key, value in stats.items():
        if not _number(metadata[key]) or abs(value - metadata[key]) > (0.01 if key == "valid_fraction" else 1.0):
            raise ValueError(f"Depth statistic disagrees: {key}")
    if not 0 <= metadata["valid_fraction"] <= 1 or not 0 < metadata["p05_mm"] <= metadata["median_mm"] <= metadata["p95_mm"]:
        raise ValueError("Invalid depth statistic ordering")
    validate_intrinsic(report["projection_intrinsic"], width, height)
    distortion = report["rgb_distortion"]
    if distortion["model"] not in {"NONE", "BROWN_CONRADY", "BROWN_CONRADY_K6"}:
        raise ValueError("Unsupported distortion model")
    if any(not _number(distortion.get(k, 0)) for k in COEFFICIENTS):
        raise ValueError("Distortion coefficients must be finite")


def validate_bundle(folder):
    """Return normalized metadata or raise ValueError for an invalid bundle.

    v1 metadata is copied, not rewritten; absent serial remains None and the
    recorded alignment flag is preserved. Depth arrays are never unpickled.
    """
    folder = Path(folder)
    try:
        report = json.loads((folder / "report.json").read_text(encoding="utf-8"))
        report, _ = _normalize(report)
        color = read_png(folder / "color.png")
        preview = read_png(folder / "depth_preview.png")
        depth = np.load(folder / "depth_raw.npy", allow_pickle=False)
        _validate(report, color, depth)
        if preview.shape != color.shape:
            raise ValueError("Depth preview must be RGB with the colour image size")
        return report
    except (OSError, KeyError, TypeError, AttributeError, IndexError, OverflowError, zlib.error) as error:
        raise ValueError(f"Invalid capture bundle: {error}") from error


def write_bundle(folder, color, depth, *, projection_intrinsic, rgb_distortion,
                 camera, camera_settings, scale_mm=1.0, timestamp=None,
                 timing_ms=None, averaged_frames=None, averaging_min_samples=None):
    """Validate all inputs, create a new folder, and commit report.json last.

    Returns the absolute report path. The caller supplies frame time, aligned
    RGB/depth, camera identity and actual settings; no hardware data is invented.
    """
    folder = Path(folder)
    if folder.exists() or folder.is_symlink() or not folder.parent.is_dir():
        raise DriverError("OUTPUT_INVALID", "output must not exist and its parent must exist")
    color, depth = np.asarray(color), np.asarray(depth)
    try:
        stats = depth_statistics(depth, scale_mm)
        height, width = color.shape[:2]
        report = deepcopy({"contract": 2, "passed": True,
            "timestamp": timestamp if timestamp is not None else datetime.now(timezone.utc).isoformat(),
            "camera": camera, "aligned": True, "color": {"width": width, "height": height},
            "depth": {"width": width, "height": height, "dtype": str(depth.dtype), "scale_mm": scale_mm, **stats},
            "projection_intrinsic": projection_intrinsic, "rgb_distortion": rgb_distortion,
            "camera_settings": camera_settings, "timing_ms": timing_ms or {}})
        for key, value in (("averaged_frames", averaged_frames), ("averaging_min_samples", averaging_min_samples)):
            if value is not None:
                if type(value) is not int or value < 1:
                    raise ValueError(f"{key} must be a positive integer")
                report["depth"][key] = value
        if averaged_frames is not None and averaging_min_samples is not None and averaging_min_samples > averaged_frames:
            raise ValueError("averaging_min_samples exceeds averaged_frames")
        if not isinstance(report["timing_ms"], dict) or any(not _number(v) or v < 0 for v in report["timing_ms"].values()):
            raise ValueError("timing_ms values must be finite nonnegative numbers")
        _validate(report, color, depth)
        json.dumps(report, allow_nan=False)
        preview = depth_preview(depth, scale_mm)
    except (ValueError, TypeError, KeyError, IndexError) as error:
        raise DriverError("CAPTURE_FAILED", str(error)) from error
    # Do not remove someone else's folder if an exclusive mkdir loses a race.
    folder.mkdir()
    try:
        started = time.perf_counter()
        write_png(folder / "color.png", color)
        np.save(folder / "depth_raw.npy", depth, allow_pickle=False)
        write_png(folder / "depth_preview.png", preview)
        report["timing_ms"]["write"] = (time.perf_counter() - started) * 1000
        (folder / "report.json").write_text(json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2) + "\n", encoding="utf-8")
    except BaseException:
        shutil.rmtree(folder)
        raise
    return str((folder / "report.json").resolve())
