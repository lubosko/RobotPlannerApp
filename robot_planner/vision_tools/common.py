"""Image, geometry, validation and result helpers shared by the locators."""

import math
from pathlib import Path

import cv2
import numpy as np


class VisionError(ValueError):
    """An expected failure with a stable worker error code."""

    def __init__(self, code, detail=None):
        super().__init__(detail or code)
        self.code = code


def invalid(detail):
    raise VisionError("VISION_REQUEST_INVALID", detail)


def numbers(value, count, name):
    try:
        result = np.asarray(value, dtype=np.float64)
    except (ValueError, TypeError):
        invalid(name)
    if result.shape != (count,) or not np.isfinite(result).all():
        invalid(name)
    return result


def bounded(value, low, high, name, integer=False):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        invalid(name)
    if not math.isfinite(value) or not low <= value <= high or (integer and int(value) != value):
        invalid(name)
    return int(value) if integer else float(value)


def read_image(path):
    """Decode BGR pixels, including Windows paths containing Unicode."""
    try:
        image = cv2.imdecode(np.fromfile(Path(path), dtype=np.uint8), cv2.IMREAD_COLOR)
    except (OSError, ValueError, TypeError, cv2.error) as error:
        raise VisionError("VISION_IMAGE_UNREADABLE", str(error)) from error
    if image is None or image.size == 0:
        raise VisionError("VISION_IMAGE_UNREADABLE")
    return image


def gray(image):
    if not isinstance(image, np.ndarray) or image.dtype != np.uint8:
        invalid("image must contain uint8 pixels")
    if image.ndim == 2:
        return image
    if image.ndim == 3 and image.shape[2] == 3:
        return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    invalid("image must be gray or BGR")


def window_pixels(window, shape):
    x, y, w, h = numbers(window, 4, "search_window")
    if min(x, y) < 0 or min(w, h) <= 0 or x + w > 1.00000001 or y + h > 1.00000001:
        invalid("search_window must lie inside the image")
    height, width = shape[:2]
    result = (int(x * width), int(y * height), min(width, int((x + w) * width)),
              min(height, int((y + h) * height)))
    if result[2] <= result[0] or result[3] <= result[1]:
        invalid("search_window is smaller than one pixel")
    return result


def rectangle_mask(shape, rectangles, normalized=False):
    """True means usable; normalised rectangles are relative to this image."""
    mask = np.ones(shape[:2], np.uint8)
    if not isinstance(rectangles, (list, tuple)):
        invalid("mask must be a list of rectangles")
    for rectangle in rectangles:
        if normalized:
            x0, y0, x1, y1 = window_pixels(rectangle, shape)
        else:
            x, y, w, h = numbers(rectangle, 4, "training_mask")
            if min(w, h) <= 0:
                invalid("training_mask has no area")
            x0, y0 = max(0, int(math.floor(x))), max(0, int(math.floor(y)))
            x1, y1 = max(0, int(math.ceil(x + w))), max(0, int(math.ceil(y + h)))
        mask[y0:y1, x0:x1] = 0
    return mask


def corners(center, size, angle):
    c, s = math.cos(angle), math.sin(angle)
    rotation = np.array([[c, -s], [s, c]])
    return (np.array([[-.5, -.5], [.5, -.5], [.5, .5], [-.5, .5]]) * size
            @ rotation.T + center).tolist()


def overlap(first, second):
    """Intersection as a percentage of the smaller oriented rectangle."""
    a, b = np.asarray(first, np.float32), np.asarray(second, np.float32)
    area = min(abs(cv2.contourArea(a)), abs(cv2.contourArea(b)))
    if area <= 0:
        return 0.0
    intersection, _ = cv2.intersectConvexConvex(a, b)
    return 100.0 * max(0.0, float(intersection)) / area


def result(image, parts, time_ms, timed_out=False):
    return {"schema": "VisionResult.v1", "passed": True, "error": None,
            "time_ms": float(time_ms), "timed_out": bool(timed_out),
            "image_size": [image.shape[1], image.shape[0]], "parts": parts}
