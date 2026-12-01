"""Decode window-relative barcodes and map their geometry to image pixels."""

import importlib
import math

import cv2
import numpy as np

from .common import gray, invalid


FORMATS = {
    "barcode_1d": {"itf": ("ITF",), "code39": ("Code39",), "codabar": ("Codabar",),
                   "ean_upc": ("EAN8", "EAN13", "UPCA", "UPCE"), "code128": ("Code128",)},
    "barcode_2d": {"data_matrix": ("DataMatrix",), "qr": ("QRCode", "MicroQRCode")},
}


def parameters(params, tool_type):
    if tool_type not in FORMATS or not isinstance(params, dict):
        invalid("barcode type and params must be valid")
    formats = params.get("formats")
    if (not isinstance(formats, list) or not formats
            or any(not isinstance(item, str) or item not in FORMATS[tool_type] for item in formats)):
        invalid(tool_type + ".formats must select at least one supported format")
    p = dict(params)
    for key in ("try_rotate", "try_downscale"):
        p.setdefault(key, True)
        if type(p[key]) is not bool:
            invalid(tool_type + "." + key + " must be boolean")
    return p


def _corners(code):
    position = code.position
    return np.array([[point.x, point.y] for point in
                     (position.top_left, position.top_right, position.bottom_right, position.bottom_left)],
                    dtype=np.float64)


def _module_size(pixels, points, matrix, two_dimensional):
    """Estimate narrow runs on multiple symbol-aligned scan lines in image px.

    Subpixel threshold crossings suppress raster phase error. For matrix codes
    both axes are sampled inside the symbol. The lower run cluster estimates
    grid dimensions, then side length / module count supplies the module size.
    This is a measured estimate, not a version inferred from decoded text.
    """
    runs = []
    axes = (points, points[[0, 3, 2, 1]]) if two_dimensional else (points,)
    for quad in axes:
        for fraction in (.21, .37, .5, .63, .79):
            start = quad[0] * (1 - fraction) + quad[3] * fraction
            end = quad[1] * (1 - fraction) + quad[2] * fraction
            length = np.linalg.norm(end - start)
            if length < 3:
                continue
            samples = min(30000, max(16, int(math.ceil(length * 4))))
            t = np.linspace(0, 1, samples)
            xy = start[:, None] + (end - start)[:, None] * t
            profile = cv2.remap(pixels, xy[0:1].astype(np.float32), xy[1:2].astype(np.float32),
                                cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)[0].astype(float)
            low, high = np.percentile(profile, [5, 95])
            if high - low < 20:
                continue
            threshold = (low + high) / 2
            crossing = np.flatnonzero((profile[:-1] < threshold) != (profile[1:] < threshold))
            if len(crossing) < 4:
                continue
            locations = crossing + (threshold - profile[crossing]) / (profile[crossing + 1] - profile[crossing])
            image_length = np.linalg.norm(matrix[:, :2] @ (end - start))
            runs.extend((np.diff(locations) * image_length / (samples - 1)).tolist())
    if not runs:
        return None
    runs = np.asarray(runs)
    narrow = float(np.percentile(runs, 25))
    cluster = runs[(runs >= narrow * .7) & (runs <= narrow * 1.35)]
    if not len(cluster):
        return None
    pitch = float(np.median(cluster))
    if two_dimensional:
        mapped = points @ matrix[:, :2].T + matrix[:, 2]
        sides = np.linalg.norm(np.roll(mapped, -1, axis=0) - mapped, axis=1)
        sides = sides[sides > 0]
        if len(sides):
            # The API exposes corners, but no guaranteed symbol dimensions.
            # Infer the integer grid from the measured narrow-run pitch.
            modules = np.maximum(1, np.rint(sides / pitch))
            return float(np.median(sides / modules))
    return pitch


def read_window(image, window, params, tool_type):
    """Read one code, retaining the number of successfully decoded symbols."""
    from .children import _sample_window

    p = parameters(params, tool_type)
    missing = {"found": False, "text": None, "format": None, "corners_px": None,
               "angle_rad": None, "count": 0, "module_px": None, "error": None}
    try:
        decoder = importlib.import_module("zxingcpp")
    except (ImportError, OSError):
        return {**missing, "error": "VISION_BARCODE_DECODER_MISSING"}
    patch, valid, matrix, _ = _sample_window(gray(image), window)
    # Outside-image samples must not turn replicated edge bars into a code.
    patch[~valid] = 255
    selected_formats = decoder.BarcodeFormats([getattr(decoder.BarcodeFormat, name)
                                               for item in p["formats"] for name in FORMATS[tool_type][item]])

    def decode(pixels, factor):
        codes = decoder.read_barcodes(pixels, formats=selected_formats, try_rotate=p["try_rotate"],
                                      try_downscale=p["try_downscale"], try_invert=False, return_errors=True)
        if not any(code.valid for code in codes):
            inverted = decoder.read_barcodes(255 - pixels, formats=selected_formats,
                                             try_rotate=p["try_rotate"], try_downscale=p["try_downscale"],
                                             try_invert=False, return_errors=True)
            if inverted:
                codes = inverted
        # OpenCV resize maps pixel centres: src = (dst + .5) / factor - .5.
        return [(code, (_corners(code) + .5) / factor - .5) for code in codes]

    decoded = decode(patch, 1)
    modules = [_module_size(patch, points, matrix, tool_type == "barcode_2d")
               for code, points in decoded if code.valid]
    # An unread symbol has no measurable module yet; retry at 2x as well.
    if (not modules or any(value is None or value < 2 for value in modules)):
        if patch.size <= 4_000_000 and max(patch.shape) < 16383:
            enlarged = decode(cv2.resize(patch, None, fx=2, fy=2, interpolation=cv2.INTER_LINEAR), 2)
            if sum(code.valid for code, _ in enlarged) >= sum(code.valid for code, _ in decoded) and enlarged:
                decoded = enlarged
    if tool_type == "barcode_1d" and not any(code.valid for code, _ in decoded):
        # zxing-cpp rotates by 90 degree steps only and its scan lines tolerate
        # a small skew, so a label at 37 degrees in a reader window was not read
        # (orchestrator review of T-084). Try the angles in between, mapping
        # the corners back into the patch frame.
        height, width = patch.shape
        for degrees in (15, 30, 45, 60, 75):
            rotation = cv2.getRotationMatrix2D((width / 2, height / 2), degrees, 1.0)
            cos, sin = abs(rotation[0, 0]), abs(rotation[0, 1])
            size = (int(math.ceil(width * cos + height * sin)), int(math.ceil(width * sin + height * cos)))
            rotation[:, 2] += (size[0] - width) / 2, (size[1] - height) / 2
            turned = cv2.warpAffine(patch, rotation, size, flags=cv2.INTER_LINEAR, borderValue=255)
            back = cv2.invertAffineTransform(rotation)
            found = [(code, points @ back[:, :2].T + back[:, 2]) for code, points in decode(turned, 1)]
            if any(code.valid for code, _ in found):
                decoded = found
                break
    successful = [(code, points) for code, points in decoded if code.valid]
    candidates = successful or decoded
    if not candidates:
        return missing
    center = np.asarray(window["center_px"], dtype=float)
    code, points = min(candidates, key=lambda item: np.linalg.norm(
        matrix @ np.append(item[1].mean(axis=0), 1) - center))
    mapped = points @ matrix[:, :2].T + matrix[:, 2]
    direction = mapped[1] - mapped[0]
    return {"found": bool(code.valid), "text": code.text if code.valid else None,
            "format": code.format.name, "corners_px": mapped.tolist(),
            "angle_rad": math.atan2(float(direction[1]), float(direction[0])),
            "count": len(successful),
            "module_px": _module_size(patch, points, matrix, tool_type == "barcode_2d"),
            "error": str(code.error) if code.error is not None else None}
