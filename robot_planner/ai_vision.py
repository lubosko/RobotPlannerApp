"""AI vision: datasets, trained models and the match of model detections with depth.

The classic recognition (depth objects compared with taught samples) is left
untouched. This module is the second method the user chose on 2026-10-15: a
YOLO26-OBB model trained per part finds the part in the colour image, and the
depth segmentation still has to see an object at the same place before the
part may be picked.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import time
from uuid import uuid4

import numpy as np
from PIL import Image

from .lens import bundle_distortion, normalized_ray
from .rgbd import RgbdError, foreground_map, validate_transform


DATASET_SCHEMA = "AiVisionDataset.v1"
# A detection must lie on a depth object: its centre inside the object's box,
# grown by this share of the box on every side for the rim a clear part loses
# in depth.
DEPTH_MATCH_MARGIN = 0.15
MINIMUM_TRAINING_IMAGES = 4


class AiVisionError(RuntimeError):
    def __init__(self, code: str):
        super().__init__(code)
        self.code = code


def _atomic_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2), encoding="utf-8")
    os.replace(temporary, path)


def region_pixels(region, width, height):
    x, y, w, h = (float(value) for value in region)
    x0, y0 = int(x * width), int(y * height)
    x1, y1 = int((x + w) * width), int((y + h) * height)
    if not (0 <= x0 < x1 <= width and 0 <= y0 < y1 <= height):
        raise AiVisionError("AI_REGION_INVALID")
    return x0, y0, x1, y1


class DatasetStore:
    """One dataset per part and camera mount, in the format the trainer reads."""

    def __init__(self, root: Path):
        self.root = Path(root)

    def folder(self, object_id: str, mount: str) -> Path:
        if not object_id or any(char in object_id for char in "/\\.:") or mount not in ("eye_in_hand", "eye_to_hand"):
            raise AiVisionError("AI_DATASET_INVALID")
        return self.root / "datasets" / f"{object_id}-{mount}"

    def load(self, object_id: str, name: str, mount: str) -> dict:
        path = self.folder(object_id, mount) / "dataset.json"
        if path.is_file():
            return json.loads(path.read_text(encoding="utf-8"))
        return {
            "schema": DATASET_SCHEMA,
            "classes": [{"index": 0, "object_id": object_id, "name": name}],
            "mount": mount,
            "items": [],
        }

    def save(self, object_id: str, mount: str, value: dict) -> None:
        _atomic_json(self.folder(object_id, mount) / "dataset.json", value)

    def add_capture(self, object_id, name, mount, color_path: Path, region, proposals, source) -> dict:
        """Store the region crop of one capture with the label proposals from depth."""

        folder = self.folder(object_id, mount)
        item_id = uuid4().hex
        with Image.open(color_path) as image:
            image = image.convert("RGB")
            x0, y0, x1, y1 = region_pixels(region, image.width, image.height)
            crop = image.crop((x0, y0, x1, y1))
        (folder / "images").mkdir(parents=True, exist_ok=True)
        (folder / "labels").mkdir(parents=True, exist_ok=True)
        crop.save(folder / "images" / f"{item_id}.png")
        dataset = self.load(object_id, name, mount)
        item = {
            "id": item_id,
            "image": f"images/{item_id}.png",
            "label": f"labels/{item_id}.txt",
            "split": None,
            "confirmed": False,
            "size_px": [crop.width, crop.height],
            "region": [float(value) for value in region],
            "source": source,
            "proposals": proposals,
            "created_ns": time.time_ns(),
        }
        # Only confirmed items are trained on; the trainer reads every item, so
        # an unconfirmed one is kept out of the file it reads (see export()).
        dataset["items"].append(item)
        self.save(object_id, mount, dataset)
        return item

    def confirm(self, object_id, name, mount, item_id, boxes) -> dict:
        """Write the operator's boxes (corners in crop pixels) as YOLO OBB lines.

        An empty list confirms a background image without a part.
        """

        folder = self.folder(object_id, mount)
        dataset = self.load(object_id, name, mount)
        item = next((entry for entry in dataset["items"] if entry["id"] == item_id), None)
        if item is None:
            raise AiVisionError("AI_DATASET_ITEM_NOT_FOUND")
        width, height = item["size_px"]
        lines = []
        if not isinstance(boxes, list) or len(boxes) > 100:
            raise AiVisionError("AI_LABEL_INVALID")
        for box in boxes:
            if (
                not isinstance(box, list)
                or len(box) != 4
                or any(not isinstance(point, list) or len(point) != 2 for point in box)
            ):
                raise AiVisionError("AI_LABEL_INVALID")
            values = []
            for x, y in box:
                if type(x) not in (int, float) or type(y) not in (int, float) or not (math.isfinite(x) and math.isfinite(y)):
                    raise AiVisionError("AI_LABEL_INVALID")
                values += [min(1.0, max(0.0, x / width)), min(1.0, max(0.0, y / height))]
            lines.append("0 " + " ".join(f"{value:.6f}" for value in values))
        (folder / "labels").mkdir(parents=True, exist_ok=True)
        (folder / "labels" / f"{item_id}.txt").write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
        item["confirmed"] = True
        item["boxes"] = boxes
        self.save(object_id, mount, dataset)
        return item

    def remove(self, object_id, name, mount, item_id) -> None:
        folder = self.folder(object_id, mount)
        dataset = self.load(object_id, name, mount)
        before = len(dataset["items"])
        dataset["items"] = [entry for entry in dataset["items"] if entry["id"] != item_id]
        if len(dataset["items"]) == before:
            raise AiVisionError("AI_DATASET_ITEM_NOT_FOUND")
        for relative in (f"images/{item_id}.png", f"labels/{item_id}.txt"):
            (folder / relative).unlink(missing_ok=True)
        self.save(object_id, mount, dataset)

    def export(self, object_id, name, mount, target: Path) -> int:
        """Copy the confirmed items into a training folder; returns their count."""

        folder = self.folder(object_id, mount)
        dataset = self.load(object_id, name, mount)
        confirmed = [entry for entry in dataset["items"] if entry.get("confirmed")]
        labelled = [entry for entry in confirmed if (folder / entry["label"]).read_text(encoding="utf-8").strip()]
        if len(labelled) < MINIMUM_TRAINING_IMAGES:
            raise AiVisionError("AI_DATASET_TOO_SMALL")
        for sub in ("images", "labels"):
            (target / sub).mkdir(parents=True, exist_ok=True)
        for entry in confirmed:
            shutil.copyfile(folder / entry["image"], target / entry["image"])
            shutil.copyfile(folder / entry["label"], target / entry["label"])
        ordered = sorted(confirmed, key=lambda entry: entry.get("created_ns", 0))
        validation = max(1, round(0.2 * len(ordered)))
        splits = {entry["id"]: ("val" if index >= len(ordered) - validation else "train")
                  for index, entry in enumerate(ordered)}
        _atomic_json(target / "dataset.json", {
            "schema": DATASET_SCHEMA,
            "classes": dataset["classes"],
            "mount": mount,
            "items": [
                {"image": entry["image"], "label": entry["label"], "split": entry.get("split") or splits[entry["id"]]}
                for entry in ordered
            ],
        })
        return len(confirmed)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def read_progress(run_folder: Path) -> dict:
    path = Path(run_folder) / "progress.json"
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {"state": "starting"}


def point_on_part_top(mapping: dict, pixel, part_height_m: float, camera_to_base, distortion=None) -> list[float]:
    """Robot base point where the ray of a colour pixel meets the part's top.

    The top is the support plane of the scene raised by the part's height. A
    clear part often has no depth at its centre, so the depth of the pixel is
    not used: the plane is fitted on the plate, which reads reliably.
    """

    normal = np.asarray(mapping["plane"][:3], dtype=float)
    offset = float(mapping["plane"][3])
    u, v = (float(value) for value in pixel)
    ray_x, ray_y = normalized_ray(u, v, mapping["fx"], mapping["fy"], mapping["cx"], mapping["cy"], distortion)
    ray = np.array([ray_x, ray_y, 1.0])
    denominator = float(normal @ ray)
    if abs(denominator) < 1e-6:
        raise AiVisionError("AI_RAY_PARALLEL_TO_PLATE")
    # Signed height above the plane is normal . p + offset (rgbd.foreground_map).
    distance = (float(part_height_m) - offset) / denominator
    if not 0.05 < distance < 3.0:
        raise AiVisionError("AI_RAY_OUTSIDE_RANGE")
    camera_point = ray * distance
    transform = np.asarray(validate_transform(camera_to_base), dtype=float)
    base = transform @ np.r_[camera_point, 1.0]
    return [round(float(value), 6) for value in base[:3]]


def plate_corrected(position, candidate):
    """The camera point moved by the plate correction its depth object got.

    The plate markers correct every depth candidate (core._correct_candidates);
    a pick point computed from the camera again here would lose that
    correction (seen on the cell 2026-11-30: 6.5 mm too high), so the
    candidate's fit is applied to it.  Without markers nothing changes.
    """

    fit = candidate.get("plate_fit")
    if not fit:
        return position
    from .fiducials import apply_plate_correction

    return [round(float(value), 6) for value in apply_plate_correction(position, fit)]


def top_face_centre(mapping, detection, part_height_m, camera_to_base, distortion=None):
    """Centre of the part's top face in the robot base, from the box corners.

    The labels mark the top face. Its four corners are projected onto the
    plane of the top and averaged in 3D, so perspective (a tall part seen off
    the optical axis) does not move the centre the way the image centre of
    the box would. Without corners the box centre is projected.
    """

    corners = detection.get("corners_px")
    if isinstance(corners, list) and len(corners) == 4:
        points = [
            point_on_part_top(mapping, corner, part_height_m, camera_to_base, distortion)
            for corner in corners
        ]
        return [round(sum(point[axis] for point in points) / 4.0, 6) for axis in range(3)]
    return point_on_part_top(mapping, detection["center_px"], part_height_m, camera_to_base, distortion)


def match_detections(bundle: Path, region, detections, depth_candidates, camera_to_base, part_height_m, score_min):
    """Pick candidates from model detections that a depth object confirms.

    Returns the classification in the shape the run loop expects: ``matches``
    (candidate dicts with ``position_base_m`` and ``match_score``), counts and
    per-detection records for the audit. A depth object without a detection
    is unmatched (an unknown object stays on the plate); a detection without a
    depth object is never picked.  A detection whose centre lies outside the
    detection region gets the verdict ``outside_region`` and is never picked:
    the region selects parts by their centre (T-044), so a model that fires on
    the magnet or the cable beside the region is ignored.
    """

    try:
        mapping = foreground_map(Path(bundle), region)
    except RgbdError as error:
        raise AiVisionError(error.code) from error
    distortion = bundle_distortion(Path(bundle))
    # The detection region selects parts by the centre of their detection, the
    # same rule the depth detector applies to a candidate's footprint (T-044).
    # A detection centred outside it is reported and never picked, even though
    # the worker fed the model a window grown around the region so a part lying
    # across the border is still recognised whole.
    image_height, image_width = mapping["raw"].shape
    rx0, ry0, rx1, ry1 = region_pixels(mapping["region"], image_width, image_height)
    remaining = [dict(candidate) for candidate in depth_candidates]
    records, matches = [], []
    used = set()
    for index, detection in sorted(enumerate(detections), key=lambda pair: -pair[1]["score"]):
        record = {
            "detection": index,
            "score": round(float(detection["score"]), 4),
            "center_px": detection["center_px"],
            "angle_rad": detection.get("angle_rad"),
            "size_px": detection.get("size_px"),
            "corners_px": detection.get("corners_px"),
            "depth_candidate": None,
            "verdict": None,
        }
        records.append(record)
        cx, cy = detection["center_px"]
        if not (rx0 <= cx < rx1 and ry0 <= cy < ry1):
            record["verdict"] = "outside_region"
            continue
        if detection["score"] < score_min:
            record["verdict"] = "low_score"
            continue
        owner = None
        duplicate = False
        for position, candidate in enumerate(remaining):
            x, y, w, h = candidate["bbox_px"]
            mx, my = DEPTH_MATCH_MARGIN * w, DEPTH_MATCH_MARGIN * h
            if x - mx <= cx <= x + w + mx and y - my <= cy <= y + h + my:
                if position in used:
                    # A weaker second detection of an object already taken
                    # by a stronger one: reported, never picked twice.
                    duplicate = True
                    continue
                owner = position
                break
        if owner is None:
            record["verdict"] = "duplicate" if duplicate else "no_depth_object"
            continue
        candidate = remaining[owner]
        record["depth_candidate"] = candidate.get("candidate_id")
        if candidate.get("clipped"):
            record["verdict"] = "clipped"
            used.add(owner)
            continue
        try:
            position = top_face_centre(mapping, detection, part_height_m, camera_to_base, distortion)
        except AiVisionError as error:
            record["verdict"] = error.code
            continue
        position = plate_corrected(position, candidate)
        used.add(owner)
        record["verdict"] = "match"
        record["position_base_m"] = position
        record["depth_position_base_m"] = candidate.get("position_base_m")
        matches.append({
            **candidate,
            "position_base_m": position,
            "depth_position_base_m": candidate.get("position_base_m"),
            "centroid_px": [round(float(cx), 3), round(float(cy), 3)],
            "match_score": round(float(detection["score"]), 4),
            "ai_angle_rad": detection.get("angle_rad"),
        })
    unmatched = [candidate for position, candidate in enumerate(remaining) if position not in used]
    return {
        "matches": sorted(matches, key=lambda candidate: -candidate["match_score"]),
        "uncertain_count": 0,
        "unmatched_count": len([c for c in unmatched if not c.get("clipped")]),
        "clipped_count": len([c for c in unmatched if c.get("clipped")]),
        "method": "ai_vision",
        "detections": records,
        "candidates": [
            {"candidate_id": c.get("candidate_id"), "bbox_px": c.get("bbox_px"), "clipped": bool(c.get("clipped")),
             "verdict": "match" if position in used else "no_detection"}
            for position, c in enumerate(remaining)
        ],
    }


# Vision process grip point (T-110).  The GPM origin is where the part is
# gripped, which need not be where depth sees it: a flat ear tag lies in the
# plate plane and depth sees only its pin.  The detection is confirmed by a
# depth object anywhere inside the found outline, and the grip height is
# measured by depth at the grip point itself.
GRIP_PATCH_RADIUS_PX = 5
GRIP_PATCH_VALID_SHARE = 0.5


def _inside_quad(corners, point) -> bool:
    """True when ``point`` lies inside the convex quadrilateral ``corners``."""

    signs = []
    for index in range(4):
        ax, ay = corners[index]
        bx, by = corners[(index + 1) % 4]
        cross = (bx - ax) * (point[1] - ay) - (by - ay) * (point[0] - ax)
        if abs(cross) > 1e-9:
            signs.append(cross > 0)
    return bool(signs) and (all(signs) or not any(signs))


def _detection_outline(detection):
    """Four corners of a detection: its own, or the box from centre and size."""

    corners = detection.get("corners_px")
    if isinstance(corners, list) and len(corners) == 4:
        return [[float(x), float(y)] for x, y in corners]
    size = detection.get("size_px")
    if isinstance(size, (list, tuple)) and len(size) == 2:
        cx, cy = (float(value) for value in detection["center_px"])
        half_w, half_h = float(size[0]) / 2.0, float(size[1]) / 2.0
        return [[cx - half_w, cy - half_h], [cx + half_w, cy - half_h],
                [cx + half_w, cy + half_h], [cx - half_w, cy + half_h]]
    return None


def grip_height_m(mapping, pixel):
    """Height of the surface above the plate at ``pixel``, measured by depth.

    The median of the signed height over a small patch around the pixel; None
    when too few pixels of the patch have depth.  A value under the plate is
    reported as zero: the plate is the lowest surface a part can lie on.
    """

    x0, y0 = mapping["origin"]
    heights = mapping["signed_height_m"]
    valid = mapping["valid"]
    rows, columns = heights.shape
    u, v = int(round(float(pixel[0]))) - x0, int(round(float(pixel[1]))) - y0
    r = GRIP_PATCH_RADIUS_PX
    top, bottom = max(0, v - r), min(rows, v + r + 1)
    left, right = max(0, u - r), min(columns, u + r + 1)
    if top >= bottom or left >= right:
        return None
    patch_valid = valid[top:bottom, left:right]
    if patch_valid.size < (2 * r + 1) ** 2 or float(np.mean(patch_valid)) < GRIP_PATCH_VALID_SHARE:
        return None
    return max(0.0, float(np.median(heights[top:bottom, left:right][patch_valid])))


def match_vision_detections(bundle: Path, region, detections, depth_candidates, camera_to_base):
    """Grip points of vision process parts that a depth object confirms.

    The same result shape as ``match_detections``.  A detection's centre is
    its grip point (the GPM origin) and must lie inside the detection region.
    It is confirmed by a free, unclipped depth object whose box centre lies
    inside the detection's outline; with several, the one nearest the grip
    point.  The grip point is projected at the height depth measures there,
    not at a height typed in the object profile.  Verdicts besides those of
    ``match_detections``: ``grip_height_unmeasured`` when depth has no
    reliable reading at the grip point.
    """

    try:
        mapping = foreground_map(Path(bundle), region)
    except RgbdError as error:
        raise AiVisionError(error.code) from error
    distortion = bundle_distortion(Path(bundle))
    image_height, image_width = mapping["raw"].shape
    rx0, ry0, rx1, ry1 = region_pixels(mapping["region"], image_width, image_height)
    remaining = [dict(candidate) for candidate in depth_candidates]
    records, matches = [], []
    used = set()
    for index, detection in sorted(enumerate(detections), key=lambda pair: -pair[1]["score"]):
        record = {
            "detection": index,
            "score": round(float(detection["score"]), 4),
            "center_px": detection["center_px"],
            "angle_rad": detection.get("angle_rad"),
            "size_px": detection.get("size_px"),
            "corners_px": detection.get("corners_px"),
            "depth_candidate": None,
            "grip_height_mm": None,
            "verdict": None,
        }
        records.append(record)
        gx, gy = (float(value) for value in detection["center_px"])
        if not (rx0 <= gx < rx1 and ry0 <= gy < ry1):
            record["verdict"] = "outside_region"
            continue
        outline = _detection_outline(detection)
        owner, best, duplicate = None, None, False
        for position, candidate in enumerate(remaining):
            x, y, w, h = candidate["bbox_px"]
            centre = (x + w / 2.0, y + h / 2.0)
            if outline is not None:
                inside = _inside_quad(outline, centre)
            else:
                # Without an outline the old rule: the point on the object's box.
                mx, my = DEPTH_MATCH_MARGIN * w, DEPTH_MATCH_MARGIN * h
                inside = x - mx <= gx <= x + w + mx and y - my <= gy <= y + h + my
            if not inside:
                continue
            if position in used:
                duplicate = True
                continue
            gap = math.dist(centre, (gx, gy))
            if best is None or gap < best:
                owner, best = position, gap
        if owner is None:
            record["verdict"] = "duplicate" if duplicate else "no_depth_object"
            continue
        candidate = remaining[owner]
        record["depth_candidate"] = candidate.get("candidate_id")
        if candidate.get("clipped"):
            record["verdict"] = "clipped"
            used.add(owner)
            continue
        height = grip_height_m(mapping, (gx, gy))
        if height is None:
            record["verdict"] = "grip_height_unmeasured"
            continue
        record["grip_height_mm"] = round(height * 1000.0, 2)
        try:
            position = point_on_part_top(mapping, (gx, gy), height, camera_to_base, distortion)
        except AiVisionError as error:
            record["verdict"] = error.code
            continue
        position = plate_corrected(position, candidate)
        used.add(owner)
        record["verdict"] = "match"
        record["position_base_m"] = position
        record["depth_position_base_m"] = candidate.get("position_base_m")
        matches.append({
            **candidate,
            "position_base_m": position,
            "depth_position_base_m": candidate.get("position_base_m"),
            "centroid_px": [round(gx, 3), round(gy, 3)],
            "grip_height_m": round(height, 6),
            "match_score": round(float(detection["score"]), 4),
            "ai_angle_rad": detection.get("angle_rad"),
        })
    unmatched = [candidate for position, candidate in enumerate(remaining) if position not in used]
    return {
        "matches": sorted(matches, key=lambda candidate: -candidate["match_score"]),
        "uncertain_count": 0,
        "unmatched_count": len([c for c in unmatched if not c.get("clipped")]),
        "clipped_count": len([c for c in unmatched if c.get("clipped")]),
        "method": "vision_process",
        "detections": records,
        "candidates": [
            {"candidate_id": c.get("candidate_id"), "bbox_px": c.get("bbox_px"), "clipped": bool(c.get("clipped")),
             "verdict": "match" if position in used else "no_detection"}
            for position, c in enumerate(remaining)
        ],
    }
