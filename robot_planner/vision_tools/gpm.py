"""Pyramidal gradient-direction matching with subpixel edge registration."""

import math
from pathlib import Path
import time

import cv2
import numpy as np

from .common import (VisionError, bounded, corners, gray, invalid, numbers, overlap,
                     rectangle_mask, result, window_pixels)

MODEL_VERSION = 1
MAX_POINTS = 1500


def _gradients(image, contrast):
    smooth = cv2.GaussianBlur(image.astype(np.float32), (0, 0), .7)
    gx = cv2.Sobel(smooth, cv2.CV_32F, 1, 0, ksize=3, scale=.25)
    gy = cv2.Sobel(smooth, cv2.CV_32F, 0, 1, ksize=3, scale=.25)
    magnitude = cv2.magnitude(gx, gy)
    divisor = np.maximum(magnitude, 1e-6)
    ux, uy = gx / divisor, gy / divisor
    valid = magnitude >= contrast
    return ux * valid, uy * valid, magnitude


def _sample(field, xy):
    shape = xy.shape[:-1]
    if xy.size == 0:
        # cv2.remap refuses an empty map; an image without edges has no samples.
        return np.zeros(shape, np.float32)
    map_shape = shape if len(shape) == 2 else (1, -1)
    values = cv2.remap(field, xy[..., 0].astype(np.float32).reshape(map_shape),
                       xy[..., 1].astype(np.float32).reshape(map_shape), cv2.INTER_LINEAR,
                       borderMode=cv2.BORDER_CONSTANT)
    return values.reshape(shape)


def _edges(image, contrast):
    ux, uy, magnitude = _gradients(image, contrast)
    # Canny provides one-pixel-wide, connected edge support; the parabolic
    # normal profile moves it to a subpixel gradient maximum.
    edges = cv2.Canny(image, max(1, contrast), max(2, contrast * 2), L2gradient=True)
    ys, xs = np.nonzero((edges > 0) & (magnitude >= contrast))
    xy = np.column_stack((xs, ys)).astype(np.float32)
    direction = np.column_stack((ux[ys, xs], uy[ys, xs]))
    before, after = _sample(magnitude, xy - direction), _sample(magnitude, xy + direction)
    peak = magnitude[ys, xs]
    denominator = before - 2 * peak + after
    delta = np.divide(.5 * (before - after), denominator, out=np.zeros_like(peak),
                      where=np.abs(denominator) > 1e-5)
    xy += np.clip(delta, -.5, .5)[:, None] * direction
    return xy, direction, peak, (ux, uy)


def _thin(points, directions, strengths, limit=MAX_POINTS):
    """Spatially balanced grid selection, strongest edge in each cell first."""
    if len(points) <= limit:
        return points, directions
    span = np.ptp(points, axis=0)
    cell = max(1.0, math.sqrt(float(np.prod(np.maximum(span, 1))) / limit))
    order = np.argsort(-strengths, kind="stable")
    cells = np.floor((points[order] - points.min(axis=0)) / cell).astype(np.int32)
    _, first = np.unique(cells, axis=0, return_index=True)
    selected = order[np.sort(first)]
    if len(selected) > limit:
        selected = selected[np.linspace(0, len(selected) - 1, limit, dtype=int)]
    elif len(selected) < limit:
        remaining = order[~np.isin(order, selected)]
        selected = np.r_[selected, remaining[:limit - len(selected)]]
    return points[selected], directions[selected]


def teach(image, model_window, training_mask=None, origin_px=None, contrast_min=30):
    contrast = bounded(contrast_min, 1, 255, "contrast_min")
    if not isinstance(model_window, dict):
        invalid("model_window")
    center = numbers(model_window.get("center_px"), 2, "center_px")
    size = numbers(model_window.get("size_px"), 2, "size_px")
    angle = float(numbers([model_window.get("angle_rad", 0)], 1, "angle_rad")[0])
    if np.any(size <= 0):
        invalid("size_px")
    origin = center.copy() if origin_px is None else numbers(origin_px, 2, "origin_px")
    pixels = gray(image)
    usable = rectangle_mask(pixels.shape, training_mask or [])
    c, s = math.cos(angle), math.sin(angle)
    rotation = np.array([[c, -s], [s, c]], np.float32)
    # Express both points and normals in the model-window axes so the result
    # angle always describes the size's first axis in image coordinates.
    model = {"version": np.array(MODEL_VERSION), "origin": origin, "size": size,
             "window_angle": np.array(angle), "center_offset": (center - origin) @ rotation,
             "contrast": np.array(contrast)}
    level, level_image = 0, pixels
    while True:
        factor = 2 ** level
        xy, direction, strength, _ = _edges(level_image, max(1, contrast * .55 if level else contrast))
        world = xy * factor
        local = (world - center) @ rotation
        ix = np.clip(np.rint(world[:, 0]).astype(int), 0, pixels.shape[1] - 1)
        iy = np.clip(np.rint(world[:, 1]).astype(int), 0, pixels.shape[0] - 1)
        keep = (np.abs(local) <= size / 2).all(axis=1) & (usable[iy, ix] > 0)
        points, directions = _thin((world[keep] - origin) @ rotation / factor,
                                   direction[keep] @ rotation, strength[keep])
        model[f"points_{level}"] = points.astype(np.float32)
        model[f"directions_{level}"] = directions.astype(np.float32)
        if level >= 4 or max(size) / factor <= 28 or min(level_image.shape) < 32:
            break
        level_image = cv2.pyrDown(level_image)
        level += 1
    model["levels"] = np.array(level + 1)
    if not len(model["points_0"]):
        raise VisionError("VISION_MODEL_EMPTY")
    return model


def teach_result(model):
    points = model["points_0"]
    count = len(points)
    return {"passed": True, "points": count, "origin_px": model["origin"].tolist(),
            "size_px": model["size"].tolist(),
            "outline_px": (_transform(points[::max(1, math.ceil(count / 200))],
                                       points[:1], float(model["window_angle"]), 1)[0] + model["origin"]).tolist(),
            "warning": "VISION_MODEL_FEW_POINTS" if count < 50 else None}


def save(model, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as stream:
        np.savez_compressed(stream, **model)


def load(path):
    if not isinstance(path, (str, Path)):
        invalid("model_file")
    if not path or not Path(path).is_file():
        raise VisionError("VISION_MODEL_MISSING")
    try:
        with np.load(path, allow_pickle=False) as archive:
            model = {key: archive[key] for key in archive.files}
        if int(model["version"]) != MODEL_VERSION or not 1 <= int(model["levels"]) <= 5:
            raise ValueError("unsupported model")
        for level in range(int(model["levels"])):
            points, directions = model[f"points_{level}"], model[f"directions_{level}"]
            if points.ndim != 2 or points.shape[1] != 2 or points.shape != directions.shape:
                raise ValueError("invalid point arrays")
            if len(points) > MAX_POINTS or not np.isfinite(points).all() or not np.isfinite(directions).all():
                raise ValueError("invalid point values")
        if not len(model["points_0"]):
            raise VisionError("VISION_MODEL_EMPTY")
        if (model["origin"].shape != (2,) or model["size"].shape != (2,)
                or model["center_offset"].shape != (2,) or np.any(model["size"] <= 0)
                or not all(np.isfinite(model[key]).all() for key in
                           ("origin", "size", "center_offset", "window_angle", "contrast"))):
            raise ValueError("invalid model geometry")
        return model
    except VisionError:
        raise
    except (OSError, ValueError, KeyError, TypeError, OverflowError) as error:
        raise VisionError("VISION_MODEL_MISSING", "unreadable model: " + str(error)) from error


def parameters(params):
    if not isinstance(params, dict):
        invalid("params")
    p = dict(params)
    for key, low, high, default, integer in (
        ("score_min", 10, 100, 70, False), ("contrast_min", 1, 255, 30, False),
        ("overlap_max", 0, 100, 75, False), ("timeout_ms", 100, 10000, 2000, True),
        ("max_parts", 1, 100, 20, True)):
        p[key] = bounded(p.get(key, default), low, high, key, integer)
    p["angle_deg"] = numbers(p.get("angle_deg", [-180, 180]), 2, "angle_deg")
    p["scale_pct"] = numbers(p.get("scale_pct", [100, 100]), 2, "scale_pct") / 100
    if p["angle_deg"][0] < -180 or p["angle_deg"][1] > 180 or np.diff(p["angle_deg"])[0] < 0:
        invalid("angle_deg")
    if p["scale_pct"][0] < .5 or p["scale_pct"][1] > 2 or np.diff(p["scale_pct"])[0] < 0:
        invalid("scale_pct")
    p.setdefault("ignore_polarity", False)
    if type(p["ignore_polarity"]) is not bool:
        invalid("ignore_polarity")
    return p


def _transform(points, directions, angle, scale):
    c, s = np.cos(angle), np.sin(angle)
    rotation = np.array([[c, -s], [s, c]], np.float32)
    return points @ rotation.T * scale, directions @ rotation.T


def _limit_angle(angle, limits):
    if limits[1] - limits[0] >= 360 - 1e-6:
        return (angle + math.pi) % (2 * math.pi) - math.pi
    return np.clip(angle, *np.radians(limits))


def _extended_fields(image, contrast, radius):
    xy, directions, _, fields = _edges(image, contrast)
    if not len(xy):
        return fields, None
    height, width = image.shape
    indices = np.rint(xy).astype(int)
    indices[:, 0] = np.clip(indices[:, 0], 0, width - 1)
    indices[:, 1] = np.clip(indices[:, 1], 0, height - 1)
    binary = np.ones(image.shape, np.uint8)
    binary[indices[:, 1], indices[:, 0]] = 0
    distance, labels = cv2.distanceTransformWithLabels(binary, cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
    size = int(labels.max()) + 1
    lookup_xy, lookup_direction = np.zeros((size, 2), np.float32), np.zeros((size, 2), np.float32)
    ids = labels[indices[:, 1], indices[:, 0]]
    lookup_xy[ids], lookup_direction[ids] = xy, directions
    nearest = lookup_direction[labels]
    weight = np.exp(-.5 * (distance / radius) ** 2)
    return (nearest[..., 0] * weight, nearest[..., 1] * weight), (labels, lookup_xy, lookup_direction)


def _coarse(points, directions, fields, p, factor, window, deadline):
    """Exhaustive correlation of precomputed rotated/scaled sparse templates."""
    x0, y0, x1, y1 = window
    margin = math.ceil(float(np.linalg.norm(points, axis=1).max()) * p["scale_pct"][1]) + 2
    left, top = max(0, x0 // factor - margin), max(0, y0 // factor - margin)
    right = min(fields[0].shape[1], math.ceil(x1 / factor) + margin)
    bottom = min(fields[0].shape[0], math.ceil(y1 / factor) + margin)
    fields = tuple(field[top:bottom, left:right] for field in fields)
    height, width = fields[0].shape
    region = np.zeros((height, width), bool)
    region[max(0, math.ceil(y0 / factor) - top):math.ceil(y1 / factor) - top,
           max(0, math.ceil(x0 / factor) - left):math.ceil(x1 / factor) - left] = True
    angles = np.linspace(*p["angle_deg"], max(1, math.ceil(np.diff(p["angle_deg"])[0] / 8)) + 1)
    scales = np.linspace(*p["scale_pct"], max(1, math.ceil(np.diff(p["scale_pct"])[0] / .08)) + 1)
    if p["angle_deg"][0] == p["angle_deg"][1]:
        angles = angles[:1]
    if p["scale_pct"][0] == p["scale_pct"][1]:
        scales = scales[:1]
    ignore = p["ignore_polarity"]
    if ignore:
        fx, fy = fields
        field_channels = (fx * fx, fy * fy, 2 * fx * fy)
    else:
        field_channels = fields
    templates = []
    for degrees in angles:
        angle = math.radians(degrees)
        for scale in scales:
            xy, direction = _transform(points, directions, angle, scale)
            xy = np.rint(xy).astype(np.int32)
            lower, upper = np.minimum(xy.min(axis=0), 0), np.maximum(xy.max(axis=0), 0)
            shifted = xy - lower
            weights = (direction[:, 0] ** 2, direction[:, 1] ** 2,
                       direction[:, 0] * direction[:, 1]) if ignore else (direction[:, 0], direction[:, 1])
            kernels = []
            for weight in weights:
                kernel = np.zeros((upper[1] - lower[1] + 1, upper[0] - lower[0] + 1), np.float32)
                np.add.at(kernel, (shifted[:, 1], shifted[:, 0]), weight / len(points))
                kernels.append(kernel)
            templates.append((angle, scale, tuple(-lower), kernels))
    candidates = []
    for angle, scale, anchor, kernels in templates:
        if time.perf_counter() >= deadline:
            break
        response = sum(cv2.filter2D(field, cv2.CV_32F, kernel, anchor=(int(anchor[0]), int(anchor[1])),
                                    borderType=cv2.BORDER_CONSTANT)
                       for field, kernel in zip(field_channels, kernels))
        # Coarse quantisation deliberately has a permissive threshold. The
        # final threshold always uses the unmodified direction-cosine mean.
        peaks = region & (response >= max(.15, p["score_min"] / 100 - .4))
        peaks &= response >= cv2.dilate(response, np.ones((3, 3), np.uint8))
        ys, xs = np.nonzero(peaks)
        if len(xs):
            order = np.argsort(-response[ys, xs])[:max(8, p["max_parts"] * 2)]
            candidates.extend((float(response[ys[i], xs[i]]), float((xs[i] + left) * factor),
                               float((ys[i] + top) * factor), angle, float(scale)) for i in order)
    return sorted(candidates, reverse=True)


def _score(poses, points, directions, fields, factor, ignore, threshold=0):
    """Vectorised batches, abandoning candidates with an impossible upper bound."""
    poses = np.asarray(poses, np.float32)
    total = np.zeros(len(poses), np.float32)
    live = np.arange(len(poses))
    c, s = np.cos(poses[:, 2]), np.sin(poses[:, 2])
    count = len(points)
    for start in range(0, count, 128):
        stop = min(count, start + 128)
        if not len(live):
            break
        pts, dirs = points[start:stop], directions[start:stop]
        cc, ss, scale = c[live, None], s[live, None], poses[live, 3, None]
        x = (cc * pts[:, 0] - ss * pts[:, 1]) * scale + poses[live, 0, None] / factor
        y = (ss * pts[:, 0] + cc * pts[:, 1]) * scale + poses[live, 1, None] / factor
        xy = np.stack((x, y), axis=-1)
        dx = cc * dirs[:, 0] - ss * dirs[:, 1]
        dy = ss * dirs[:, 0] + cc * dirs[:, 1]
        dots = _sample(fields[0], xy) * dx + _sample(fields[1], xy) * dy
        total[live] += (np.abs(dots) if ignore else dots).sum(axis=1)
        live = live[(total[live] + count - stop) >= threshold * count]
    return total / max(1, count)


def _refine_edges(pose, points, directions, correspondence, p, deadline):
    """Robust point-to-normal registration; analytic Jacobian for x/y/theta/s."""
    if correspondence is None:
        return pose
    labels, lookup_xy, lookup_direction = correspondence
    height, width = labels.shape
    pose = np.array(pose, np.float64)
    for _ in range(18):
        if time.perf_counter() >= deadline:
            break
        moved, rotated = _transform(points, directions, pose[2], pose[3])
        xy = moved + pose[:2]
        indices = np.rint(xy).astype(int)
        inside = (indices[:, 0] >= 0) & (indices[:, 0] < width) & (indices[:, 1] >= 0) & (indices[:, 1] < height)
        ids = labels[np.clip(indices[:, 1], 0, height - 1), np.clip(indices[:, 0], 0, width - 1)]
        target, normal = lookup_xy[ids], lookup_direction[ids]
        alignment = (normal * rotated).sum(axis=1)
        if p["ignore_polarity"]:
            alignment = np.abs(alignment)
        residual = ((xy - target) * normal).sum(axis=1)
        keep = inside & (alignment > .75) & (np.linalg.norm(xy - target, axis=1) < 3.5)
        if keep.sum() < 6:
            break
        n, m = normal[keep], moved[keep]
        jacobian = np.column_stack((n, -n[:, 0] * m[:, 1] + n[:, 1] * m[:, 0],
                                    (n * m).sum(axis=1) / pose[3]))
        weight = np.minimum(1, .65 / np.maximum(.001, np.abs(residual[keep])))
        delta, _, _, _ = np.linalg.lstsq(jacobian * weight[:, None], -residual[keep] * weight, rcond=None)
        delta = np.clip(delta, [-1, -1, -.03, -.025], [1, 1, .03, .025])
        pose += delta
        pose[2] = _limit_angle(pose[2], p["angle_deg"])
        pose[3] = np.clip(pose[3], *p["scale_pct"])
        if np.linalg.norm(delta[:2]) < .002 and abs(delta[2]) < .00005 and abs(delta[3]) < .0001:
            break
    return pose


def find(image, model, process):
    started = time.perf_counter()
    p = parameters(process.get("params", {}))
    deadline = started + p["timeout_ms"] / 1000
    pixels = gray(image)
    window = window_pixels(process.get("search_window", [0, 0, 1, 1]), pixels.shape)
    x0, y0, x1, y1 = window
    # Run-time masks are normalised to the whole image, like the search window
    # (docs/VISION_TOOLS.md), which is how the Vision page draws them.
    usable = rectangle_mask(pixels.shape, process.get("runtime_mask", []), True)
    levels = int(model["levels"])
    pyramid = [pixels]
    for _ in range(1, levels):
        pyramid.append(cv2.pyrDown(pyramid[-1]))
    fields = []
    correspondence = None
    for level, level_image in enumerate(pyramid):
        field, nearest = _extended_fields(level_image, max(1, p["contrast_min"] * (.55 if level else 1)),
                                          1.2 if level else 1.0)
        mask = cv2.resize(usable, (level_image.shape[1], level_image.shape[0]), interpolation=cv2.INTER_NEAREST)
        fields.append(tuple(channel * mask for channel in field))
        if level == 0:
            correspondence = nearest
    coarse = levels - 1
    while coarse and len(model[f"points_{coarse}"]) < 8:
        coarse -= 1
    points, directions = model[f"points_{coarse}"], model[f"directions_{coarse}"]
    if not len(points):
        raise VisionError("VISION_MODEL_EMPTY")
    candidates = _coarse(points, directions, fields[coarse], p, 2 ** coarse, window, deadline)
    # Keep distinct spatial/angular hypotheses before descending the pyramid.
    selected = []
    spacing = max(3, float(min(model["size"])) * .35)
    for candidate in candidates:
        _, x, y, angle, scale = candidate
        if any((x - old[0]) ** 2 + (y - old[1]) ** 2 < spacing ** 2
               and abs((angle - old[2] + math.pi) % (2 * math.pi) - math.pi) < math.radians(35)
               for old in selected):
            continue
        selected.append([x, y, angle, scale])
        if len(selected) >= max(24, p["max_parts"] * 5):
            break
    poses = np.asarray(selected, np.float32).reshape(-1, 4)
    for level in range(coarse, -1, -1):
        if not len(poses) or time.perf_counter() >= deadline:
            break
        factor = 2 ** level
        points, directions = model[f"points_{level}"], model[f"directions_{level}"]
        angle_step = math.radians(4 / (2 ** (coarse - level)))
        scale_step = .04 / (2 ** (coarse - level))
        # Alternating translation and angle/scale grids avoids a huge 4-D
        # temporary while each point-score batch remains vectorised in C.
        for _ in range(2):
            for axes, steps in (((0, 1), (factor, factor)), ((2, 3), (angle_step, scale_step))):
                if time.perf_counter() >= deadline:
                    break
                offsets = np.zeros((9, 4), np.float32)
                offsets[:, axes[0]] = np.repeat([-steps[0], 0, steps[0]], 3)
                offsets[:, axes[1]] = np.tile([-steps[1], 0, steps[1]], 3)
                trials = poses[:, None, :] + offsets
                trials[..., 2] = _limit_angle(trials[..., 2], p["angle_deg"])
                trials[..., 3] = np.clip(trials[..., 3], *p["scale_pct"])
                scores = _score(trials.reshape(-1, 4), points, directions, fields[level], factor,
                                p["ignore_polarity"]).reshape(-1, 9)
                poses = trials[np.arange(len(poses)), np.argmax(scores, axis=1)]
        scores = _score(poses, points, directions, fields[level], factor, p["ignore_polarity"])
        poses = poses[scores >= max(.15, p["score_min"] / 100 - .35)]
    parts = []
    points, directions = model["points_0"], model["directions_0"]
    # Masked points must not attract the fine geometric registration either.
    if correspondence is not None:
        labels, lookup_xy, lookup_direction = correspondence
        lookup_direction = lookup_direction.copy()
        indices = np.rint(lookup_xy).astype(int)
        lookup_direction[usable[np.clip(indices[:, 1], 0, pixels.shape[0] - 1),
                                np.clip(indices[:, 0], 0, pixels.shape[1] - 1)] == 0] = 0
        correspondence = labels, lookup_xy, lookup_direction
    exact = _gradients(pixels, p["contrast_min"])[:2]
    exact = tuple(channel * usable for channel in exact)
    for pose in poses:
        if time.perf_counter() >= deadline:
            break
        pose = _refine_edges(pose, points, directions, correspondence, p, deadline)
        score = float(_score([pose], points, directions, exact, 1, p["ignore_polarity"], p["score_min"] / 100)[0]) * 100
        x, y, angle, scale = (float(v) for v in pose)
        if score < p["score_min"] or not (x0 <= x < x1 and y0 <= y < y1):
            continue
        moved, _ = _transform(points, directions, angle, scale)
        center_offset, _ = _transform(np.array([model["center_offset"]]), directions[:1], angle, scale)
        rectangle_center = np.array([x, y]) + center_offset[0]
        size = model["size"] * scale
        box = corners(rectangle_center, size, angle)
        parts.append({"center_px": [x, y], "angle_rad": (angle + math.pi) % (2 * math.pi) - math.pi,
                      "scale": scale, "score": min(100.0, score), "model_id": process.get("model_id", 1),
                      "size_px": size.tolist(), "corners_px": box,
                      "outline_px": (moved[::max(1, math.ceil(len(moved) / 200))] + [x, y]).tolist(),
                      "features": {}})
    kept = []
    for part in sorted(parts, key=lambda part: -part["score"]):
        if not any(overlap(part["corners_px"], old["corners_px"]) > p["overlap_max"] for old in kept):
            kept.append(part)
        if len(kept) >= p["max_parts"]:
            break
    return result(image, kept, (time.perf_counter() - started) * 1000, time.perf_counter() >= deadline)
