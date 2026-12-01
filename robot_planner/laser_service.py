"""Laser test sessions and measurements; this module never sends motion."""

from __future__ import annotations

import base64
import copy
from io import BytesIO
import json
import math
from pathlib import Path
import shutil
import time
from uuid import uuid4

import numpy as np
from PIL import Image

from . import laser_line as laser
from .calibration import camera_to_base
from .charuco_worker import projection_distortion
from .touch_calibration import controller_to_model, model_to_controller
from .safety_area import active_safety_area

CALIBRATION_STEPS_MM = (0, 10, 10, 10, 10)
# Line points on the grid needed per calibration picture and in all. A tilted
# line may cross the grid only near a corner: on the cell (2026-11-26) the
# pictures held 20 to 32 points each, under the first limit of 50.
CALIBRATION_MIN_POINTS = 20
CALIBRATION_MIN_TOTAL = 120
DEFAULT_GRID = {"rows": 7, "cols": 7, "pitch_m": 0.015, "layout": "fanuc"}
# The alignment holds at the approach height above the grid; the live check
# calls it aligned only within this band of it.
APPROACH_HEIGHT_TOLERANCE_MM = 2.0
# Stripe segments more than this above the surface segment are not parts.
MAX_PART_HEIGHT_M = 0.04
SURFACE_MIN_POINTS = 20
# Laser check in the pick cycle (docs/LASER_PICK_GUARD.md).
LASER_CHECK_DEFAULT = {"mode": "off", "max_offset_mm": 3.0, "max_height_mm": 2.0, "output_port": None}
# Stripe points this close to the cup axis give the height under the cup.
AXIS_BAND_M = 0.003
# Half width and height, in pixels of a 1280 px image, of the window around the
# cup axis in which the close look searches the part.
CLOSE_LOOK_WINDOW_PX = (200, 150)


def _reject(code, status=409):
    from .core import Rejected
    return Rejected(code, status)


def _number(value, low, high):
    if type(value) not in (int, float) or not math.isfinite(value) or not low <= value <= high:
        raise _reject("LASER_REQUEST_INVALID", 422)
    return float(value)


def validate_run_options(payload, verify_transfer):
    """Validate before a job is stored or any controller skill is sent."""
    look = payload.get("laser_look")
    log = payload.get("laser_log", False)
    if type(log) is not bool:
        raise _reject("LASER_LOG_INVALID", 422)
    if "laser_look" in payload:
        if (not isinstance(look, dict) or set(look) != {"offset_mm"}
                or payload.get("mode", "once") != "once"
                or type(payload.get("count")) is not int or payload["count"] != 1
                or verify_transfer):
            raise _reject("LASER_LOOK_INVALID", 422)
        offset = look["offset_mm"]
        if (not isinstance(offset, list) or len(offset) != 2
                or any(type(v) not in (int, float) or not math.isfinite(v) or abs(v) > 10 for v in offset)):
            raise _reject("LASER_LOOK_INVALID", 422)
        look = {"offset_mm": [float(v) for v in offset]}
    return {**({"laser_look": look} if look is not None else {}), **({"laser_log": True} if log else {})}


def _pixels(points, scale=1.0):
    points = np.asarray(points).reshape(-1, 2)
    if len(points) > 300:
        points = points[np.linspace(0, len(points) - 1, 300).astype(int)]
    return (points * scale).tolist()


def _image_data(bundle):
    bundle = Path(bundle)
    report = json.loads((bundle / "report.json").read_text(encoding="utf-8"))
    intrinsic = report.get("projection_intrinsic") or report["intrinsics"]["rgb_intrinsic"]
    coefficients, _ = projection_distortion(report)
    with Image.open(bundle / "color.png") as image:
        rgb = np.array(image.convert("RGB"))
    return rgb, intrinsic, coefficients


def _transform(points, transform):
    matrix = np.asarray(transform)
    return np.asarray(points) @ matrix[:3, :3].T + matrix[:3, 3]


def _axis_hit(tcp, axis, plane):
    normal, distance = plane[:3], plane[3]
    denominator = float(np.dot(normal, axis))
    if abs(denominator) < 1e-9:
        raise _reject("LASER_PLANE_DEGENERATE", 422)
    height = (distance - np.dot(normal, tcp)) / denominator
    return tcp + height * axis, float(height)


def _inside_hull(points, dots):
    """Monotone convex hull, then a half-plane test (no OpenCV dependency)."""
    dots = sorted(set(map(tuple, dots)))
    def cross(a, b, c):
        return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
    halves = []
    for sequence in (dots, list(reversed(dots))):
        half = []
        for p in sequence:
            while len(half) >= 2 and cross(half[-2], half[-1], p) <= 0:
                half.pop()
            half.append(p)
        halves.extend(half[:-1])
    if len(halves) < 3:
        return np.zeros(len(points), dtype=bool)
    keep = np.ones(len(points), dtype=bool)
    for a, b in zip(halves, halves[1:] + halves[:1]):
        keep &= (b[0] - a[0]) * (points[:, 1] - a[1]) - (b[1] - a[1]) * (points[:, 0] - a[0]) >= -1e-7
    return keep


def analyze_capture(bundle, calibration, pose):
    """Pixel evidence, and calibrated segment heights for a single capture."""
    rgb, intrinsic, distortion = _image_data(bundle)
    line = laser.detect_line(rgb)
    pixels = line["points_px"]
    result = {"line_found": line["found"], "line_points_px": _pixels(pixels),
              "second_line_fraction": line["second_line_fraction"]}
    if not line["found"] or not calibration:
        return result
    points = laser.triangulate(pixels, intrinsic, distortion, calibration["plane_camera"])
    base = _transform(points, pose["camera_to_base"])
    segments = []
    for indices in laser.split_segments(pixels):
        valid = [i for i in indices if np.isfinite(base[i]).all() and points[i, 2] > 0]
        if not valid:
            continue
        segments.append({"median_base_z_m": float(np.median(base[valid, 2])),
                         "pixel_span": [pixels[valid].min(axis=0).tolist(), pixels[valid].max(axis=0).tolist()],
                         "count": len(valid)})
    # The surface is the lowest segment of some length: parts stand on it, and
    # stripe pieces beside the plate triangulated far above it (cell,
    # 2026-11-26: 56 to 152 mm, one of them the longest segment).
    surfaces = [s for s in segments if s["count"] >= SURFACE_MIN_POINTS] or segments
    plate = min(s["median_base_z_m"] for s in surfaces) if surfaces else None
    for segment in segments:
        height = segment["median_base_z_m"] - plate
        segment["height_above_surface_mm"] = height * 1000
        segment["plausible"] = -0.005 <= height <= MAX_PART_HEIGHT_M
    result["segments"] = segments
    result["surface_base_z_m"] = plate
    plausible = [s for s in segments if s["plausible"]]
    if plausible:
        z = max(s["median_base_z_m"] for s in plausible)
        tcp = controller_to_model(pose["tcp_controller_mm"])
        point = np.array([tcp[0], tcp[1], z])
        inverse = np.linalg.inv(pose["camera_to_base"])
        result["axis_point_base_m"] = point.tolist()
        pixel = laser.project_points(_transform([point], inverse), intrinsic, distortion)[0]
        result["axis_point_px"] = pixel.tolist() if np.isfinite(pixel).all() else None
    return result


class LaserCommandsMixin:
    def laser_state(self):
        session = getattr(self, "_laser_observations", [])
        return {"calibration": self.database.setting("laser_calibration"),
                "session": {p: sum(o["purpose"] == p for o in session) for p in ("align", "calibrate")},
                "align_target": bool(getattr(self, "_laser_align_target", None)),
                "check": self._laser_check_settings()}

    def _laser_check_settings(self):
        stored = self.database.setting("laser_check") or {}
        return {**LASER_CHECK_DEFAULT, **{k: v for k, v in stored.items() if k in LASER_CHECK_DEFAULT}}

    def _laser_check_save(self, p, actor):
        value = self._laser_check_settings()
        if "mode" in p:
            if p["mode"] not in ("off", "measure", "guard"):
                raise _reject("LASER_REQUEST_INVALID", 422)
            value["mode"] = p["mode"]
        for key in ("max_offset_mm", "max_height_mm"):
            if key in p:
                value[key] = _number(p[key], 0.5, 10)
        if "output_port" in p:
            port = p["output_port"]
            if port is not None and (type(port) is not int or not 9 <= port <= 64 or port == 10):
                raise _reject("LASER_REQUEST_INVALID", 422)
            value["output_port"] = port
        self.database.set_setting("laser_check", value)
        self.database.event("LaserCheckSettingsSaved", value, actor)
        return value

    def _laser_check_snapshot(self, laser_options):
        """The laser check a run uses, with the program's features; none in a laser look."""
        check = self._laser_check_settings()
        if check["mode"] == "off" or "laser_look" in laser_options:
            return {}
        return {"laser_check": {**check, "features": sorted(self._link_features())}}

    def _laser_close_look(self, asset, pose, candidate):
        """Where the part stands against the cup axis, from the close capture.

        The depth detector finds the part nearest the axis; its position gets
        the plate correction the plan of this candidate got (the local shift
        between ``position_before_plate_correction_m`` and ``position_base_m``),
        because the raw camera chain is about 8 mm off (first cell test).  The
        laser gives the height under the cup axis above the surface.
        """
        from .rgbd import detect_parts

        tcp = np.array(controller_to_model(pose["tcp_controller_mm"]))
        result = {"part_found": False, "offset_mm": None, "height_mm": None,
                  "planned_height_mm": None, "height_diff_mm": None}
        # Close to the plate half the picture may lie beyond its edge, where
        # the support plane cannot be found (RGBD_SUPPORT_PLANE_UNCERTAIN on all
        # five looks of the first test): search a window around the cup axis.
        _, intrinsic, distortion = _image_data(asset["bundle"])
        width, height = int(intrinsic.get("width") or 1280), int(intrinsic.get("height") or 720)
        inverse = np.linalg.inv(np.asarray(pose["camera_to_base"]))
        axis = np.array([tcp[0], tcp[1], float(candidate["position_base_m"][2])])
        pixel = laser.project_points(_transform([axis], inverse), intrinsic, distortion)[0]
        region = None
        if np.isfinite(pixel).all():
            half_w, half_h = CLOSE_LOOK_WINDOW_PX[0] * width / 1280, CLOSE_LOOK_WINDOW_PX[1] * width / 1280
            x0, y0 = max(0.0, pixel[0] - half_w), max(0.0, pixel[1] - half_h)
            x1, y1 = min(float(width), pixel[0] + half_w), min(float(height), pixel[1] + half_h)
            if x1 - x0 > 20 and y1 - y0 > 20:
                region = [x0 / width, y0 / height, (x1 - x0) / width, (y1 - y0) / height]
        result["window_px"] = None if region is None else [round(float(v), 1) for v in (x0, y0, x1, y1)]
        scene = detect_parts(Path(asset["bundle"]), {"camera_to_base": pose["camera_to_base"]}, region=region)
        parts = [c if isinstance(c, dict) else c.value() for c in scene.get("candidates") or []]
        if parts:
            nearest = min(parts, key=lambda c: math.dist(c["position_base_m"][:2], tcp[:2]))
            before = candidate.get("position_before_plate_correction_m")
            shift = (np.array(candidate["position_base_m"]) - np.array(before)) if before else np.zeros(3)
            centre = np.array(nearest["position_base_m"]) + shift
            offset = model_to_controller([centre[0] - tcp[0], centre[1] - tcp[1], 0.0])
            result.update(part_found=True, offset_mm=[round(float(offset[0]), 2), round(float(offset[1]), 2)],
                          part_position_base_m=[round(float(v), 6) for v in centre])
        calibration = self.database.setting("laser_calibration")
        dimensions = candidate.get("dimensions_m")
        if dimensions:
            result["planned_height_mm"] = round(float(dimensions[2]) * 1000, 2)
        if calibration:
            analysis = self._laser_analyze(asset, pose)
            result["laser"] = {k: analysis.get(k) for k in ("line_found", "surface_base_z_m", "second_line_fraction")}
            surface = analysis.get("surface_base_z_m")
            if analysis.get("line_found") and surface is not None:
                rgb, intrinsic, distortion = _image_data(asset["bundle"])
                line = laser.detect_line(rgb)
                points = laser.triangulate(line["points_px"], intrinsic, distortion, calibration["plane_camera"])
                base = _transform(points, pose["camera_to_base"])
                near = np.isfinite(base).all(axis=1) & (np.hypot(base[:, 0] - tcp[0], base[:, 1] - tcp[1]) <= AXIS_BAND_M)
                if near.any():
                    result["height_mm"] = round(float(np.median(base[near, 2]) - surface) * 1000, 2)
        if result["height_mm"] is not None and result["planned_height_mm"] is not None:
            result["height_diff_mm"] = round(result["height_mm"] - result["planned_height_mm"], 2)
        return result

    def _laser_pose(self, cell=None, calibration=None):
        telemetry = copy.deepcopy(self.controller_joint_state or {})
        raw = (telemetry.get("tcp") or {}).get("controller_pose_raw") or telemetry.get("controller_pose_raw") or {}
        try:
            tcp = raw["xyz_mm"]
            if (time.time_ns() - telemetry.get("received_time_ns", 0) > 3_000_000_000
                    or not telemetry.get("positions") or len(tcp) != 3 or not np.isfinite(tcp).all()
                    or not np.isfinite(telemetry["positions"]).all()):
                raise ValueError()
        except (KeyError, TypeError, ValueError):
            raise _reject("CONTROLLER_TELEMETRY_REQUIRED")
        if cell is None:
            station = self.workstation()
            cell = self.database.profile("cells", station["cell_profile_id"], station.get("cell_profile_revision"))
        # Existing cells store the hand-eye reference on the cell itself.
        reference = cell.get("inspect_a", {}) if cell.get("inspect_a", {}).get("calibration_profile_id") else cell
        if calibration is None:
            calibration = self.database.profile("calibrations", reference["calibration_profile_id"], reference["calibration_profile_revision"])
        # A list, not an array: the pose goes into audit events as JSON.
        matrix = np.asarray(camera_to_base(self.base_to_flange(telemetry["positions"]), calibration["flange_to_camera"]))
        inverse = np.linalg.inv(matrix)
        return {"positions": telemetry["positions"], "tcp": telemetry.get("tcp"),
                "received_time_ns": telemetry["received_time_ns"], "tcp_controller_mm": tcp,
                "camera_to_base": matrix.tolist(), "tcp_camera": _transform([controller_to_model(tcp)], inverse)[0].tolist(),
                "axis_camera": (inverse[:3, :3] @ [0, 0, -1]).tolist(),
                "calibration_profile_id": calibration["id"], "calibration_profile_revision": calibration["revision"]}

    def _laser_analyze(self, asset, pose, calibration=None):
        stored = self.database.setting("laser_calibration") if calibration is None else calibration
        if stored and (stored["calibration_profile_id"], stored["calibration_profile_revision"]) != (pose["calibration_profile_id"], pose["calibration_profile_revision"]):
            raise _reject("LASER_CALIBRATION_STALE")
        return analyze_capture(asset["bundle"], stored, pose)

    def _laser_command(self, action, p, actor):
        self._idle()
        if action == "laser.session.clear":
            self._laser_observations = []
            self._laser_align_target = None
            return {}
        if action == "laser.observe":
            return self._laser_observe(p, actor)
        if action == "laser.align.plan":
            return self._laser_align_plan(p)
        if action == "laser.calibration.plan":
            # A new calibration sequence starts from no calibrate pictures, so a
            # repeat after turning the laser never mixes old and new points.
            self._laser_observations = [
                o for o in getattr(self, "_laser_observations", []) if o["purpose"] != "calibrate"
            ]
            return {"steps_mm": list(CALIBRATION_STEPS_MM)}
        if action == "laser.calibration.solve":
            return self._laser_solve(p, actor)
        if action == "laser.check.save":
            return self._laser_check_save(p, actor)
        raise _reject("UNKNOWN_ACTION", 422)

    def _laser_observe(self, p, actor):
        purpose = p.get("purpose")
        if purpose not in ("align", "calibrate"):
            raise _reject("LASER_REQUEST_INVALID", 422)
        if purpose == "align":
            self._laser_observations = []
            self._laser_align_target = None
        asset_id = uuid4().hex
        root = self.data / "assets"
        profile = self.camera_profile() or {}
        self.camera.capture(root, asset_id, profile.get("settings") or None)
        pose = self._laser_pose()
        bundle = root / f"{asset_id}.rgbd"
        rgb, intrinsic, distortion = _image_data(bundle)
        line = laser.detect_line(rgb)
        grid_error = None
        try:
            grid = self.camera.detect_dot_grid(bundle, self.database.setting("laser_grid") or DEFAULT_GRID)
        except Exception as error:
            if not getattr(error, "code", None):
                raise
            grid_error = error.code
            grid = getattr(error, "detail", {})
        found = bool(grid.get("camera_to_target")) and grid_error is None
        points = np.empty((0, 3))
        plane, height = None, None
        if found:
            plane = laser.target_plane(grid["camera_to_target"])
            _, height = _axis_hit(np.array(pose["tcp_camera"]), np.array(pose["axis_camera"]), plane)
            if line["found"]:
                pixels = line["points_px"][_inside_hull(line["points_px"], grid["dots_px"])]
                points = laser.triangulate(pixels, intrinsic, distortion, plane)
                points = points[np.isfinite(points).all(axis=1) & (points[:, 2] > 0)]
        summary = {"observation_id": uuid4().hex, "asset_id": asset_id, "url": f"/api/v1/assets/{asset_id}",
                   "grid_found": found, "grid_error": grid_error, "reprojection_rms_px": grid.get("reprojection_rms_px"),
                   "dots_px": grid.get("dots_px", []), "line_found": line["found"],
                   "line_points_px": _pixels(line["points_px"]), "second_line_fraction": line["second_line_fraction"],
                   "line_points_on_grid": len(points), "tcp_height_above_grid_mm": height * 1000 if height is not None else None,
                   "tcp_controller_mm": pose["tcp_controller_mm"]}
        observation = {**summary, "purpose": purpose, "pose": pose, "plane": plane, "points": points,
                       "intrinsic": intrinsic, "distortion": distortion}
        if not hasattr(self, "_laser_observations"):
            self._laser_observations = []
        self._laser_observations.append(observation)
        self.database.event("LaserObservation", {"purpose": purpose, **{k: v for k, v in summary.items() if k not in ("dots_px", "line_points_px")}}, actor)
        return summary

    def _laser_align_plan(self, p):
        observations = [o for o in getattr(self, "_laser_observations", []) if o["purpose"] == "align" and o["grid_found"]]
        if not observations:
            raise _reject("LASER_GRID_REQUIRED")
        observation = observations[-1]
        approach = _number(p.get("approach_m", 0.1), 0.02, 0.3)
        delta = round(approach * 1000 - observation["tcp_height_above_grid_mm"], 2)
        if abs(delta) > 400:
            raise _reject("LASER_ALIGN_TOO_FAR", 422)
        target = list(observation["tcp_controller_mm"])
        target[2] = round(target[2] + delta, 2)
        if target[2] < active_safety_area().z_mm[0]:
            raise _reject("LASER_ALIGN_BELOW_FLOOR", 422)
        steps, remainder = [], int(round(delta * 100))
        while remainder:
            step = max(-5000, min(5000, remainder))
            steps.append(step / 100)
            remainder -= step
        matrix = np.asarray(observation["pose"]["camera_to_base"])
        plane = observation["plane"]
        normal = matrix[:3, :3] @ plane[:3]
        self._laser_align_target = {"plane_base": np.r_[normal, plane[3] + normal @ matrix[:3, 3]],
                                    "approach_m": approach, "observation": observation,
                                    "target_tcp_controller_mm": target}
        return {"steps_mm": steps, "delta_mm": delta, "target_tcp_controller_mm": target}

    def _laser_solve(self, p, actor):
        limit = _number(p.get("rms_limit_mm", 0.3), 0.05, 2)
        observations = [o for o in getattr(self, "_laser_observations", []) if o["purpose"] == "calibrate" and o["grid_found"] and len(o["points"]) >= CALIBRATION_MIN_POINTS]
        if (len(observations) < 3
                or sum(len(o["points"]) for o in observations) < CALIBRATION_MIN_TOTAL
                or np.ptp([o["tcp_height_above_grid_mm"] for o in observations]) < 20 - 1e-6):
            raise _reject("LASER_CALIBRATION_INSUFFICIENT", 422)
        target = getattr(self, "_laser_align_target", None)
        if not target:
            raise _reject("LASER_ALIGN_TARGET_REQUIRED")
        reference = target["observation"]
        pose = reference["pose"]
        key = (pose["calibration_profile_id"], pose["calibration_profile_revision"])
        if any((o["pose"]["calibration_profile_id"], o["pose"]["calibration_profile_revision"]) != key for o in observations):
            raise _reject("LASER_CALIBRATION_STALE")
        fit = laser.fit_plane(np.concatenate([o["points"] for o in observations]))
        plane = fit["plane"]
        axis = np.array(pose["axis_camera"])
        # Express the planned alignment pose in the camera frame after its Z jog.
        point = np.array(pose["tcp_camera"]) + target["approach_m"] * axis
        offset = laser.axis_surface_offset(plane, point, axis)
        normal = plane[:3] - np.dot(plane[:3], axis) * axis
        length = np.linalg.norm(normal)
        normal /= length
        def closest(surface):
            return surface - normal * laser.axis_surface_offset(plane, surface, axis)
        projected = laser.project_points([closest(point), closest(point - 0.001 * axis)], reference["intrinsic"], reference["distortion"])
        distance_px = float(np.linalg.norm(projected[1] - projected[0]))
        if not math.isfinite(distance_px) or distance_px < 1e-9:
            raise _reject("LASER_PLANE_DEGENERATE", 422)
        value = {"plane_camera": plane.tolist(), "rms_mm": fit["rms_m"] * 1000,
                 "count": fit["count"], "rejected": fit["rejected"],
                 "observations": [{"asset_id": o["asset_id"], "height_mm": o["tcp_height_above_grid_mm"]} for o in observations],
                 "calibration_profile_id": key[0], "calibration_profile_revision": key[1],
                 "approach_m": target["approach_m"], "axis_offset_mm": offset * 1000,
                 "sensitivity_mm_per_px": 1 / distance_px,
                 "tilt_deg": math.degrees(math.asin(min(1, abs(float(np.dot(plane[:3], axis)))))),
                 "verified": fit["rms_m"] * 1000 <= limit, "created_time_ns": time.time_ns()}
        self.database.set_setting("laser_calibration", value)
        self.database.event("LaserCalibrationSolved", value, actor)
        return value

    def laser_live_check(self):
        with self.lock:
            self._idle()
            target = getattr(self, "_laser_align_target", None)
            if not target:
                raise _reject("LASER_ALIGN_TARGET_REQUIRED")
            target = copy.deepcopy(target)
            profile = self.camera_profile() or {}
        root, asset_id = self.data / "live", uuid4().hex
        try:
            self.camera.capture(root, asset_id, profile.get("settings") or None)
            with self.lock:
                pose = self._laser_pose()
            rgb, intrinsic, distortion = _image_data(root / f"{asset_id}.rgbd")
            line = laser.detect_line(rgb)
            matrix = np.asarray(pose["camera_to_base"])
            inverse = np.linalg.inv(matrix)
            tcp = controller_to_model(pose["tcp_controller_mm"])
            point, height = _axis_hit(tcp, np.array([0, 0, -1]), target["plane_base"])
            pixel = laser.project_points(_transform([point], inverse), intrinsic, distortion)[0]
            offset, direction = None, None
            if line["found"]:
                base_plane = target["plane_base"]
                normal = matrix[:3, :3].T @ base_plane[:3]
                plane = np.r_[normal, base_plane[3] - base_plane[:3] @ matrix[:3, 3]]
                cloud = laser.triangulate(line["points_px"], intrinsic, distortion, plane)
                valid = np.isfinite(cloud).all(axis=1) & (cloud[:, 2] > 0)
                cloud = _transform(cloud[valid], matrix)
                if len(cloud) >= 2:
                    centre = cloud.mean(axis=0)
                    _, _, vectors = np.linalg.svd(cloud - centre, full_matrices=False)
                    across = np.cross(base_plane[:3], vectors[0])
                    across /= np.linalg.norm(across)
                    # Fix the sign so repeated SVD calls cannot flip the display.
                    controller = np.array([across[1], -across[0]])
                    if controller[np.argmax(np.abs(controller))] < 0:
                        across = -across
                    signed = float(np.dot(centre - point, across))
                    offset = signed * 1000
                    toward = across * (1 if signed >= 0 else -1)
                    controller = np.array([toward[1], -toward[0]])
                    direction = (controller / np.linalg.norm(controller)).tolist()
                else:
                    line["found"] = False
            approach_mm = target["approach_m"] * 1000
            at_height = abs(height * 1000 - approach_mm) <= APPROACH_HEIGHT_TOLERANCE_MM
            image = Image.fromarray(rgb)
            width = image.width
            image.thumbnail((960, 960))
            scale = image.width / width
            buffer = BytesIO()
            image.save(buffer, format="JPEG", quality=80)
            return {"image_jpeg_base64": base64.b64encode(buffer.getvalue()).decode("ascii"), "scale": scale,
                    "line_found": line["found"], "line_points_px": _pixels(line["points_px"], scale),
                    "axis_point_px": (pixel * scale).tolist() if np.isfinite(pixel).all() else None,
                    "offset_mm": offset, "offset_direction_controller": direction,
                    "height_above_grid_mm": height * 1000, "approach_mm": approach_mm,
                    # The tilted line crosses the cup axis at one height only;
                    # elsewhere the offset is the triangulation itself, not a
                    # lost setting (user's question on the cell, 2026-11-26).
                    "at_approach_height": at_height,
                    "aligned": at_height and offset is not None and abs(offset) <= 1}
        finally:
            (root / f"{asset_id}.png").unlink(missing_ok=True)
            shutil.rmtree(root / f"{asset_id}.rgbd", ignore_errors=True)
