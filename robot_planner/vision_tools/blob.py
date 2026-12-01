"""Connected-component locator with pixel moments and contour features."""

import math
import time

import cv2
import numpy as np

from .common import bounded, corners, gray, invalid, numbers, rectangle_mask, result, window_pixels

FEATURES = ("area_px", "perimeter_px", "circularity", "semi_major_px", "semi_minor_px", "elongation")


def parameters(params):
    if not isinstance(params, dict):
        invalid("params must be an object")
    p = dict(params)
    p.setdefault("threshold_mode", "auto")
    p.setdefault("threshold", [128])
    p.setdefault("polarity", "white_on_black")
    p.setdefault("angle_method", "inertia")
    p.setdefault("touching_window", False)
    if p["threshold_mode"] not in ("fixed", "dual", "auto"):
        invalid("threshold_mode")
    if p["polarity"] not in ("white_on_black", "black_on_white", "both"):
        invalid("polarity")
    if p["angle_method"] not in ("inertia", "min_rect") or type(p["touching_window"]) is not bool:
        invalid("angle_method or touching_window")
    values = numbers(p["threshold"], 2 if p["threshold_mode"] == "dual" else 1, "threshold")
    if np.any(values < 0) or np.any(values > 255) or (len(values) == 2 and values[0] > values[1]):
        invalid("threshold")
    p["threshold"] = values
    morph = p.get("morphology", {"op": "none", "count": 1})
    if not isinstance(morph, dict) or morph.get("op", "none") not in ("none", "erode", "dilate", "open", "close"):
        invalid("morphology")
    p["morphology"] = {"op": morph.get("op", "none"),
                       "count": bounded(morph.get("count", 1), 1, 10, "morphology.count", True)}
    p["max_parts"] = bounded(p.get("max_parts", 50), 1, 200, "max_parts", True)
    for feature in FEATURES:
        if p.get(feature) is not None:
            lo, hi = numbers(p[feature], 2, feature)
            if lo < 0 or hi < lo:
                invalid(feature)
    return p


def binarise(image, params):
    """Return one binary image per polarity, before window/mask clipping."""
    p = parameters(params)
    image = gray(image)
    mode, threshold = p["threshold_mode"], p["threshold"]
    if mode == "dual":
        binary = cv2.inRange(image, float(threshold[0]), float(threshold[1]))
    else:
        _, binary = cv2.threshold(image, float(threshold[0]) if mode == "fixed" else 0,
                                  255, cv2.THRESH_BINARY | (cv2.THRESH_OTSU if mode == "auto" else 0))
    polarities = (False, True) if p["polarity"] == "both" else (p["polarity"] == "black_on_white",)
    outputs = []
    for inverse in polarities:
        pixels = cv2.bitwise_not(binary) if inverse else binary.copy()
        op, count = p["morphology"]["op"], p["morphology"]["count"]
        if op != "none":
            operation = {"erode": cv2.MORPH_ERODE, "dilate": cv2.MORPH_DILATE,
                         "open": cv2.MORPH_OPEN, "close": cv2.MORPH_CLOSE}[op]
            pixels = cv2.morphologyEx(pixels, operation, np.ones((3, 3), np.uint8), iterations=count)
        outputs.append(pixels)
    return outputs


def _component(labels, label, stats, offset, p, model_id):
    x, y, w, h, area = (int(v) for v in stats)
    component = np.uint8(labels[y:y + h, x:x + w] == label)
    contours, _ = cv2.findContours(component, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
    perimeter = sum(cv2.arcLength(contour, True) for contour in contours)
    moments = cv2.moments(component, binaryImage=True)
    covariance = np.array([[moments["mu20"], moments["mu11"]],
                           [moments["mu11"], moments["mu02"]]]) / area
    eigenvalues, vectors = np.linalg.eigh(covariance)
    minor, major = 2 * np.sqrt(np.maximum(0, eigenvalues))
    features = {"area_px": float(area), "perimeter_px": float(perimeter),
                "circularity": 4 * math.pi * area / perimeter ** 2 if perimeter else 0.0,
                "semi_major_px": float(major), "semi_minor_px": float(minor),
                "elongation": float(major / minor) if minor > 0 else None}
    points = np.concatenate(contours).reshape(-1, 2).astype(np.float32)
    points += np.array([x + offset[0], y + offset[1]], np.float32)
    rectangle = cv2.minAreaRect(points)
    (_, _), (rw, rh), degrees = rectangle
    if p["angle_method"] == "min_rect":
        angle = math.radians(degrees + (90 if rh > rw else 0))
    else:
        direction = vectors[:, 1]
        angle = math.atan2(float(direction[1]), float(direction[0]))
    angle = (angle + math.pi / 2) % math.pi - math.pi / 2
    center = [x + offset[0] + moments["m10"] / area, y + offset[1] + moments["m01"] / area]
    # A box aligned with the reported angle keeps corners and size consistent,
    # even when the inertia axes differ from the minimum-area rectangle axes.
    c, s = math.cos(angle), math.sin(angle)
    rotation = np.array([[c, -s], [s, c]])
    projected = (points - center) @ rotation
    extent = np.max(np.abs(projected), axis=0) * 2
    if p["angle_method"] == "min_rect":
        extent = np.array([max(rw, rh), min(rw, rh)])
        box_center = rectangle[0]
    else:
        box_center = center
    contour = max(contours, key=lambda value: abs(cv2.contourArea(value))).reshape(-1, 2)
    stride = max(1, math.ceil(len(contour) / 400))
    outline = (contour[::stride] + [x + offset[0], y + offset[1]]).tolist()
    part = {"center_px": center, "angle_rad": angle, "scale": 1.0, "score": 100.0,
            "model_id": model_id, "size_px": extent.tolist(),
            "corners_px": corners(box_center, extent, angle), "outline_px": outline,
            "features": features}
    return part


def _locate(image, search_window, params, runtime_mask, model_id, seed=None):
    p = parameters(params)
    x0, y0, x1, y1 = window_pixels(search_window, image.shape)
    pixels = gray(image)
    crop = pixels[y0:y1, x0:x1]
    # Run-time masks are normalised to the whole image, like the search window.
    usable = rectangle_mask(pixels.shape, runtime_mask, normalized=True)[y0:y1, x0:x1]
    parts = []
    for binary in binarise(crop, p):
        binary[usable == 0] = 0
        count, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
        chosen = None
        if seed is not None:
            sx, sy = numbers(seed, 2, "seed_px") - [x0, y0]
            if not (0 <= sx < crop.shape[1] and 0 <= sy < crop.shape[0]):
                invalid("seed_px is outside the search window")
            chosen = int(labels[int(sy), int(sx)])
        for label in range(1, count):
            if chosen is not None and label != chosen:
                continue
            x, y, w, h, _ = stats[label]
            if not p["touching_window"] and (x == 0 or y == 0 or x + w == crop.shape[1] or y + h == crop.shape[0]):
                continue
            part = _component(labels, label, stats[label], (x0, y0), p, model_id)
            if seed is not None or all(p.get(name) is None or (part["features"][name] is not None
                                       and p[name][0] <= part["features"][name] <= p[name][1])
                                       for name in FEATURES):
                parts.append(part)
    return sorted(parts, key=lambda part: -part["features"]["area_px"])[:p["max_parts"]]


def find(image, process):
    started = time.perf_counter()
    parts = _locate(image, process.get("search_window", [0, 0, 1, 1]), process.get("params", {}),
                    process.get("runtime_mask", []), process.get("model_id", 1))
    return result(image, parts, (time.perf_counter() - started) * 1000)


def teach(image, search_window, params, seed_px):
    seed_px = numbers(seed_px, 2, "seed_px")
    parts = _locate(image, search_window, params, [], 1, seed=seed_px)
    if not parts:
        invalid("seed does not select a usable foreground blob")
    features = parts[0]["features"]
    if any(params.get(name) is not None and features[name] is None for name in FEATURES):
        invalid("selected blob has an undefined enabled feature")
    ranges = {name: [features[name] * .8, features[name] * 1.2]
              for name in FEATURES if params.get(name) is not None}
    return {"passed": True, "features": features, "ranges": ranges}
