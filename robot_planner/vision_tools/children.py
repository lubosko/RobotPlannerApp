"""Part-relative edge measurements and circular-HSI color classification."""

import math

import cv2
import numpy as np

from .common import VisionError, bounded, gray, invalid, numbers
from . import barcode


def _window(window):
    if not isinstance(window, dict):
        invalid("window must be a rotated rectangle object")
    center = numbers(window.get("center_px"), 2, "window.center_px")
    size = numbers(window.get("size_px"), 2, "window.size_px")
    angle = bounded(window.get("angle_rad", 0), -math.inf, math.inf, "window.angle_rad")
    if np.any(size <= 0):
        invalid("window.size_px must be positive")
    # Keep malformed requests from allocating unbounded strips in OpenCV.
    if np.any(size > 32766) or np.prod(np.ceil(size)) > 16_000_000:
        invalid("window is too large to sample")
    return center, size, angle


def _pose(pose, name):
    if not isinstance(pose, dict):
        invalid(name + " must be a pose object")
    center = numbers(pose.get("center_px"), 2, name + ".center_px")
    angle = bounded(pose.get("angle_rad", 0), -math.inf, math.inf, name + ".angle_rad")
    scale = bounded(pose.get("scale", 1), 0, math.inf, name + ".scale")
    if scale == 0:
        invalid(name + ".scale must be positive")
    return center, angle, scale


def transform_window(window, parent_ref, part):
    """Apply pose_found * inverse(pose_ref) in clockwise image coordinates."""
    center, size, angle = _window(window)
    reference, ref_angle, ref_scale = _pose(parent_ref, "parent_ref")
    found, found_angle, found_scale = _pose(part, "part")
    delta = (found_angle - ref_angle + math.pi) % (2 * math.pi) - math.pi
    ratio = found_scale / ref_scale
    c, s = math.cos(delta), math.sin(delta)
    rotation = np.array([[c, -s], [s, c]])
    moved = {"center_px": (found + rotation @ (center - reference) * ratio).tolist(),
             "size_px": (size * ratio).tolist(),
             "angle_rad": (angle + delta + math.pi) % (2 * math.pi) - math.pi}
    _window(moved)
    return moved


def _sample_window(image, window):
    """Resample pixel-cell centres and return the exact strip-to-image map."""
    center, size, angle = _window(window)
    width, height = np.ceil(size).astype(int)
    dx, dy = size / [width, height]
    c, s = math.cos(angle), math.sin(angle)
    matrix = np.array([[c * dx, -s * dy, 0.0], [s * dx, c * dy, 0.0]])
    matrix[:, 2] = center - matrix[:, :2] @ [(width - 1) / 2, (height - 1) / 2]
    strip = cv2.warpAffine(image, matrix, (width, height),
                           flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                           borderMode=cv2.BORDER_REPLICATE)
    # Exclude samples outside the image rather than inventing border edges/colors.
    yy, xx = np.indices((height, width), dtype=np.float32)
    sx = matrix[0, 0] * xx + matrix[0, 1] * yy + matrix[0, 2]
    sy = matrix[1, 0] * xx + matrix[1, 1] * yy + matrix[1, 2]
    valid = (sx >= 0) & (sx <= image.shape[1] - 1) & (sy >= 0) & (sy <= image.shape[0] - 1)
    return strip, valid, matrix, float(dx)


def edge_parameters(params):
    if not isinstance(params, dict):
        invalid("edge_pair.params must be an object")
    p = dict(params)
    p["contrast_min"] = bounded(p.get("contrast_min", 20), 1, 255, "edge_pair.contrast_min")
    limits = numbers(p.get("length_px", [1, 2000]), 2, "edge_pair.length_px")
    if limits[0] < 0 or limits[1] < limits[0]:
        invalid("edge_pair.length_px must be an ordered nonnegative range")
    p["length_px"] = limits
    if p.get("standard_px") is not None:
        p["standard_px"] = bounded(p["standard_px"], 0, math.inf, "edge_pair.standard_px")
    p.setdefault("polarity", "any")
    if p["polarity"] not in ("any", "dark_light", "light_dark"):
        invalid("edge_pair.polarity must be any, dark_light or light_dark")
    return p


def edge_pair(image, window, params):
    p = edge_parameters(params)
    strip, valid, matrix, dx = _sample_window(gray(image).astype(np.float32), window)
    missing = {"found": False, "length_px": None, "edge1_px": None, "edge2_px": None,
               "contrast1": None, "contrast2": None}
    # A clipped strip cannot reliably distinguish an edge from the image boundary.
    if not valid.all() or strip.shape[1] < 5:
        return missing
    profile = strip.mean(axis=0, dtype=np.float64).astype(np.float32)
    smooth = cv2.GaussianBlur(profile[None, :], (0, 1), 1 / dx)[0]
    derivative = np.gradient(smooth.astype(np.float64), dx)
    magnitude = np.abs(derivative)
    peaks = np.flatnonzero((magnitude[1:-1] >= magnitude[:-2])
                           & (magnitude[1:-1] > magnitude[2:])
                           & (magnitude[1:-1] >= p["contrast_min"])) + 1
    edges = []
    for index in peaks:
        before, peak, after = magnitude[index - 1:index + 2]
        denominator = before - 2 * peak + after
        offset = .5 * (before - after) / denominator if denominator else 0.0
        offset = float(np.clip(offset, -.5, .5))
        strength = peak - .25 * (before - after) * offset
        edges.append((index + offset, float(strength), derivative[index] > 0))
    best, best_key = None, None
    for first_index, first in enumerate(edges):
        for second in edges[first_index + 1:]:
            length = (second[0] - first[0]) * dx
            if length > p["length_px"][1]:
                break
            if length < p["length_px"][0]:
                continue
            if p["polarity"] == "dark_light" and not (first[2] and not second[2]):
                continue
            if p["polarity"] == "light_dark" and not (not first[2] and second[2]):
                continue
            contrast = first[1] + second[1]
            key = ((abs(length - p["standard_px"]), -contrast)
                   if p.get("standard_px") is not None else (-contrast,))
            if best_key is None or key < best_key:
                best, best_key = (first, second, length), key
    if best is None:
        return missing
    first, second, length = best
    row = (strip.shape[0] - 1) / 2
    return {"found": True, "length_px": float(length),
            "edge1_px": (matrix @ [first[0], row, 1]).tolist(),
            "edge2_px": (matrix @ [second[0], row, 1]).tolist(),
            "contrast1": first[1], "contrast2": second[1]}


def color_parameters(params):
    if not isinstance(params, dict):
        invalid("color_sort.params must be an object")
    p = dict(params)
    for key, low, high, default in (("hue_tol_deg", 1, 180, 15),
                                    ("sat_tol_pct", 1, 100, 20),
                                    ("min_saturation_pct", 0, 100, 10)):
        p[key] = bounded(p.get(key, default), low, high, "color_sort." + key)
    p.setdefault("use_saturation", False)
    if type(p["use_saturation"]) is not bool:
        invalid("color_sort.use_saturation must be boolean")
    p.setdefault("on_match", "add_id")
    p.setdefault("otherwise", "none")
    if p["on_match"] not in ("none", "invalidate", "add_id"):
        invalid("color_sort.on_match must be none, invalidate or add_id")
    if p["otherwise"] not in ("none", "invalidate", "add_value"):
        invalid("color_sort.otherwise must be none, invalidate or add_value")
    p["otherwise_value"] = bounded(p.get("otherwise_value", 0), 0, 255,
                                    "color_sort.otherwise_value", integer=True)
    return p


def _colors(colors):
    if not isinstance(colors, list):
        invalid("colors must be a list")
    ids = set()
    for color in colors:
        if not isinstance(color, dict):
            invalid("each trained color must be an object")
        identifier = bounded(color.get("id"), 1, 99, "color.id", integer=True)
        if identifier in ids:
            invalid("trained color IDs must be unique")
        ids.add(identifier)
        bounded(color.get("hue"), 0, 360, "color.hue")
        bounded(color.get("saturation"), 0, 100, "color.saturation")
        for key, high in (("intensity", 255), ("hue_std", math.inf), ("sat_std", 100)):
            if key in color:
                bounded(color[key], 0, high, "color." + key)


def measure_color(image, window, params):
    p = color_parameters(params)
    pixels = gray(image)
    if image.ndim == 2:
        image = cv2.cvtColor(pixels, cv2.COLOR_GRAY2BGR)
    strip, valid, _, _ = _sample_window(image, window)
    hsv = cv2.cvtColor(strip, cv2.COLOR_BGR2HSV)
    saturation = hsv[..., 1].astype(np.float64) * (100 / 255)
    chromatic = valid & (saturation >= p["min_saturation_pct"])
    fraction = float(np.count_nonzero(chromatic) / valid.size)
    measured = {"found": False, "hue": None, "saturation": None, "intensity": None,
                "hue_std": None, "sat_std": None, "chromatic_fraction": fraction}
    if fraction < .1 or not chromatic.any():
        return measured
    angles = np.deg2rad(hsv[..., 0][chromatic].astype(np.float64) * 2)
    sine, cosine = float(np.sin(angles).mean()), float(np.cos(angles).mean())
    hue = math.degrees(math.atan2(sine, cosine)) % 360
    if hue >= 360 - 1e-10:
        hue = 0.0
    resultant = min(1.0, max(1e-12, math.hypot(sine, cosine)))
    selected = saturation[chromatic]
    measured.update(found=True, hue=hue, saturation=float(selected.mean()),
                    intensity=float(gray(strip)[chromatic].mean()),
                    hue_std=math.degrees(math.sqrt(-2 * math.log(resultant))),
                    sat_std=float(selected.std()))
    return measured


def match_color(measured, colors, params):
    p = color_parameters(params)
    _colors(colors)
    output = {key: measured[key] for key in
              ("found", "hue", "saturation", "intensity", "hue_std", "sat_std")}
    output.update(color_id=None, hue_error=180.0, sat_error=100.0)
    if not measured["found"]:
        return output
    best_key = None
    for color in colors:
        hue_error = abs((measured["hue"] - color["hue"] + 180) % 360 - 180)
        sat_error = abs(measured["saturation"] - color["saturation"])
        if hue_error > p["hue_tol_deg"] or (p["use_saturation"] and sat_error > p["sat_tol_pct"]):
            continue
        key = hue_error + (sat_error if p["use_saturation"] else 0)
        if best_key is None or key < best_key:
            best_key = key
            output.update(color_id=int(color["id"]), hue_error=hue_error, sat_error=sat_error)
    return output


def teach_color(image, window, params):
    measured = measure_color(image, window, params)
    if not measured.pop("found"):
        raise VisionError("VISION_COLOR_ACHROMATIC", "fewer than 10% of window pixels are chromatic")
    return {"passed": True, "color": measured}


def validate_child_tools(child_tools, reader=False):
    if not isinstance(child_tools, list) or len(child_tools) > 8:
        invalid("child_tools must be a list of at most 8 tools")
    names = set()
    for tool in child_tools:
        if not isinstance(tool, dict) or tool.get("type") not in ("edge_pair", "color_sort", *barcode.FORMATS):
            invalid("child tool type must be edge_pair, color_sort, barcode_1d or barcode_2d")
        name = tool.get("name")
        if not isinstance(name, str) or not 1 <= len(name.strip()) <= 40 or len(name) > 40:
            invalid("child tool name must contain 1..40 characters")
        if name in names:
            invalid("child tool names must be unique")
        names.add(name)
        _window(tool.get("window"))
        if not reader:
            _pose(tool.get("parent_ref"), "parent_ref")
        if tool["type"] == "edge_pair":
            edge_parameters(tool.get("params", {}))
        elif tool["type"] == "color_sort":
            color_parameters(tool.get("params", {}))
            _colors(tool.get("colors", []))
        else:
            barcode.parameters(tool.get("params", {}), tool["type"])


def run_children(image, part, child_tools):
    """Return a fresh part; run every child even after an invalidating action."""
    reader = part.get("reader") is True
    validate_child_tools(child_tools, reader=reader)
    output = dict(part)
    output["children"] = []
    output["invalidated"] = bool(part.get("invalidated", False))
    for tool in child_tools:
        window = dict(tool["window"]) if reader else transform_window(tool["window"], tool["parent_ref"], part)
        params = tool.get("params", {})
        if tool["type"] == "edge_pair":
            child = edge_pair(image, window, params)
        elif tool["type"] in barcode.FORMATS:
            child = barcode.read_window(image, window, params, tool["type"])
        else:
            p = color_parameters(params)
            child = match_color(measure_color(image, window, p), tool.get("colors", []), p)
            matched = child["color_id"] is not None
            action = p["on_match"] if matched else p["otherwise"]
            if action == "invalidate":
                output["invalidated"] = True
            elif action in ("add_id", "add_value"):
                model_id = bounded(output.get("model_id", 1), 0, math.inf, "part.model_id", integer=True)
                output["model_id"] = model_id + (child["color_id"] if matched else p["otherwise_value"])
        child.update(name=tool["name"], type=tool["type"], window_px=window)
        output["children"].append(child)
    return output
