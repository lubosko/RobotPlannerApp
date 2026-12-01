"""Vision tools stage 1: vision processes with a GPM or blob locator.

Specification: ``docs/VISION_TOOLS.md`` (requested by the user after the
customer visit of 2026-11-20).  The class is a mixin of ``core.Planner``, like
``path_service.PathCommandsMixin``: it uses the planner's lock, database and
captures.  The image work runs in ``vision_tools_worker.py`` in the camera
runtime, which has OpenCV; this module only validates, stores and turns found
parts into base positions with the existing depth helpers.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import tempfile
from pathlib import Path
from uuid import uuid4

from .ai_vision import AiVisionError, match_vision_detections
from .rgbd import RgbdError, point_from_pixel
from .vision_judgment import add_measurements, depth_scale, judge


def _rejected(code, status=409):
    from .core import Rejected

    return Rejected(code, status)


# name: (default, low, high, integer)
GPM_PARAMS = {
    "score_min": (70, 10, 100, False),
    "contrast_min": (30, 1, 255, True),
    "overlap_max": (75, 0, 100, False),
    "timeout_ms": (2000, 100, 10000, True),
    "max_parts": (20, 1, 100, True),
}
BLOB_RANGES = ("area_px", "perimeter_px", "circularity", "semi_major_px", "semi_minor_px", "elongation")
BLOB_POLARITIES = ("white_on_black", "black_on_white", "both")
BLOB_THRESHOLD_MODES = ("fixed", "dual", "auto")
MORPHOLOGY_OPS = ("none", "erode", "dilate", "open", "close")
MAX_MASKS = 10
WORKER_TIMEOUT_S = 60
# Captures of this session that the test may turn into base positions.
MAX_CONTEXTS = 20


def _number(value, low, high, integer=False):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise _rejected("VISION_REQUEST_INVALID", 422)
    if integer and int(value) != value:
        raise _rejected("VISION_REQUEST_INVALID", 422)
    value = int(value) if integer else float(value)
    if not low <= value <= high:
        raise _rejected("VISION_REQUEST_INVALID", 422)
    return value


def _range(value, low, high, integer=False):
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        raise _rejected("VISION_REQUEST_INVALID", 422)
    first, second = (_number(item, low, high, integer) for item in value)
    if first > second:
        raise _rejected("VISION_REQUEST_INVALID", 422)
    return [first, second]


def _window(value):
    """A normalised [x, y, w, h] inside the image."""
    if not isinstance(value, (list, tuple)) or len(value) != 4:
        raise _rejected("VISION_REQUEST_INVALID", 422)
    x, y, w, h = (_number(item, 0.0, 1.0) for item in value)
    if w <= 0 or h <= 0 or x + w > 1.000001 or y + h > 1.000001:
        raise _rejected("VISION_REQUEST_INVALID", 422)
    return [round(x, 6), round(y, 6), round(w, 6), round(h, 6)]


def _masks(value):
    if value is None:
        return []
    if not isinstance(value, list) or len(value) > MAX_MASKS:
        raise _rejected("VISION_REQUEST_INVALID", 422)
    return [_window(item) for item in value]


def _pixel_rects(value):
    if value is None:
        return []
    if not isinstance(value, list) or len(value) > MAX_MASKS:
        raise _rejected("VISION_REQUEST_INVALID", 422)
    rects = []
    for item in value:
        if not isinstance(item, (list, tuple)) or len(item) != 4:
            raise _rejected("VISION_REQUEST_INVALID", 422)
        x, y, w, h = (_number(v, 0, 20000) for v in item)
        if w <= 0 or h <= 0:
            raise _rejected("VISION_REQUEST_INVALID", 422)
        rects.append([x, y, w, h])
    return rects


def _point(value):
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        raise _rejected("VISION_REQUEST_INVALID", 422)
    return [_number(item, 0, 20000) for item in value]


def validate_locator(raw, previous=None):
    """The locator a client may set; ``trained`` is kept from the previous revision."""
    if not isinstance(raw, dict):
        raise _rejected("VISION_REQUEST_INVALID", 422)
    kind = raw.get("type")
    if kind not in ("gpm", "blob", "reader"):
        raise _rejected("VISION_REQUEST_INVALID", 422)
    params_in = raw.get("params") or {}
    if not isinstance(params_in, dict):
        raise _rejected("VISION_REQUEST_INVALID", 422)
    locator = {
        "type": kind,
        "model_id": _number(raw.get("model_id", 1), 1, 255, True),
        "search_window": _window(raw.get("search_window", [0.05, 0.05, 0.9, 0.9])),
        "runtime_mask": _masks(raw.get("runtime_mask")),
    }
    if kind == "reader":
        # Stage 3: a reader process has no locator (docs/VISION_TOOLS.md).
        locator["params"] = {}
        return locator
    if kind == "gpm":
        params = {}
        for name, (default, low, high, integer) in GPM_PARAMS.items():
            params[name] = _number(params_in.get(name, default), low, high, integer)
        params["angle_deg"] = _range(params_in.get("angle_deg", [-180, 180]), -180, 180)
        params["scale_pct"] = _range(params_in.get("scale_pct", [100, 100]), 50, 200)
        params["ignore_polarity"] = bool(params_in.get("ignore_polarity", False))
    else:
        mode = params_in.get("threshold_mode", "auto")
        if mode not in BLOB_THRESHOLD_MODES:
            raise _rejected("VISION_REQUEST_INVALID", 422)
        threshold = params_in.get("threshold", [128])
        if not isinstance(threshold, list) or len(threshold) != (2 if mode == "dual" else 1):
            if mode == "auto":
                threshold = [128]
            else:
                raise _rejected("VISION_REQUEST_INVALID", 422)
        threshold = [_number(item, 0, 255, True) for item in threshold]
        if mode == "dual" and threshold[0] > threshold[1]:
            raise _rejected("VISION_REQUEST_INVALID", 422)
        polarity = params_in.get("polarity", "white_on_black")
        if polarity not in BLOB_POLARITIES:
            raise _rejected("VISION_REQUEST_INVALID", 422)
        morphology = params_in.get("morphology") or {"op": "none", "count": 1}
        if not isinstance(morphology, dict) or morphology.get("op", "none") not in MORPHOLOGY_OPS:
            raise _rejected("VISION_REQUEST_INVALID", 422)
        angle_method = params_in.get("angle_method", "inertia")
        if angle_method not in ("inertia", "min_rect"):
            raise _rejected("VISION_REQUEST_INVALID", 422)
        params = {
            "threshold_mode": mode,
            "threshold": threshold,
            "polarity": polarity,
            "morphology": {
                "op": morphology.get("op", "none"),
                "count": _number(morphology.get("count", 1), 1, 10, True),
            },
            "angle_method": angle_method,
            "touching_window": bool(params_in.get("touching_window", False)),
            "max_parts": _number(params_in.get("max_parts", 50), 1, 200, True),
        }
        for name in BLOB_RANGES:
            value = params_in.get(name)
            params[name] = None if value is None else _range(value, 0, 1e9)
    locator["params"] = params
    if previous and previous.get("type") == kind and previous.get("trained"):
        locator["trained"] = previous["trained"]
    return locator


MAX_CHILD_TOOLS = 8
MAX_COLORS = 99
COLOR_ACTIONS_MATCH = ("none", "invalidate", "add_id")
COLOR_ACTIONS_OTHERWISE = ("none", "invalidate", "add_value")
EDGE_POLARITIES = ("any", "dark_light", "light_dark")
BARCODE_FORMATS = {
    "barcode_1d": ("itf", "code39", "codabar", "ean_upc", "code128"),
    "barcode_2d": ("data_matrix", "qr"),
}
CHILD_TYPES = ("edge_pair", "color_sort", "barcode_1d", "barcode_2d")
CODE_MODES = ("any", "exact", "regex")
MAX_CODE_VALUE = 200


def _child_invalid():
    return _rejected("VISION_CHILD_TOOL_INVALID", 422)


def _rotated_window(value):
    """A rotated rectangle in image pixels: centre, size, clockwise angle."""
    if not isinstance(value, dict):
        raise _child_invalid()
    try:
        center = _point(value.get("center_px"))
        size = _point(value.get("size_px"))
        angle = _number(value.get("angle_rad", 0.0), -7, 7)
    except Exception as error:
        raise _child_invalid() from error
    if min(size) < 2:
        raise _child_invalid()
    return {"center_px": center, "size_px": size, "angle_rad": angle}


def _pose(value):
    if value is None:
        # Stage 3: a reader process has no parent; GPM and blob processes
        # require a pose, checked when the process is saved.
        return None
    if not isinstance(value, dict):
        raise _child_invalid()
    try:
        return {
            "center_px": _point(value.get("center_px")),
            "angle_rad": _number(value.get("angle_rad", 0.0), -7, 7),
            "scale": _number(value.get("scale", 1.0), 0.1, 10),
        }
    except Exception as error:
        raise _child_invalid() from error


def _color(value, color_id=None):
    if not isinstance(value, dict):
        raise _child_invalid()
    try:
        identifier = _number(value.get("id") if color_id is None else color_id, 1, MAX_COLORS, True)
        name = str(value.get("name") or "").strip()[:40] or f"#{identifier}"
        return {
            "id": identifier,
            "name": name,
            "hue": _number(value.get("hue"), 0, 360),
            "saturation": _number(value.get("saturation"), 0, 100),
            "intensity": _number(value.get("intensity"), 0, 255),
            "hue_std": _number(value.get("hue_std", 0), 0, 1000),  # circular std can exceed 360 (T-082)
            "sat_std": _number(value.get("sat_std", 0), 0, 100),
        }
    except Exception as error:
        raise _child_invalid() from error


def _edge_params(params_in):
    polarity = params_in.get("polarity", "any")
    if polarity not in EDGE_POLARITIES:
        raise _child_invalid()
    standard = params_in.get("standard_px")
    return {
        "contrast_min": _number(params_in.get("contrast_min", 20), 1, 255),
        "length_px": _range(params_in.get("length_px", [1, 2000]), 0, 5000),
        "standard_px": None if standard is None else _number(standard, 0, 5000),
        "polarity": polarity,
    }


def _color_params(params_in):
    on_match = params_in.get("on_match", "add_id")
    otherwise = params_in.get("otherwise", "none")
    if on_match not in COLOR_ACTIONS_MATCH or otherwise not in COLOR_ACTIONS_OTHERWISE:
        raise _child_invalid()
    return {
        "hue_tol_deg": _number(params_in.get("hue_tol_deg", 15), 1, 180),
        "use_saturation": bool(params_in.get("use_saturation", False)),
        "sat_tol_pct": _number(params_in.get("sat_tol_pct", 20), 1, 100),
        "min_saturation_pct": _number(params_in.get("min_saturation_pct", 10), 0, 100),
        "on_match": on_match,
        "otherwise": otherwise,
        "otherwise_value": _number(params_in.get("otherwise_value", 0), 0, 255, True),
    }


def validate_child_tools(raw):
    """Child tools of stage 2 (docs/VISION_TOOLS.md): edge pair and color sorting."""
    if raw is None:
        return []
    if not isinstance(raw, list) or len(raw) > MAX_CHILD_TOOLS:
        raise _child_invalid()
    tools, names = [], set()
    for item in raw:
        if not isinstance(item, dict) or item.get("type") not in CHILD_TYPES:
            raise _child_invalid()
        name = str(item.get("name") or "").strip()
        if not 1 <= len(name) <= 40 or name in names:
            raise _child_invalid()
        names.add(name)
        params_in = item.get("params") or {}
        if not isinstance(params_in, dict):
            raise _child_invalid()
        tool = {
            "type": item["type"],
            "name": name,
            "window": _rotated_window(item.get("window")),
            "parent_ref": _pose(item.get("parent_ref")),
        }
        try:
            if item["type"] == "edge_pair":
                tool["params"] = _edge_params(params_in)
            elif item["type"] in BARCODE_FORMATS:
                formats = params_in.get("formats") or []
                allowed = BARCODE_FORMATS[item["type"]]
                if not isinstance(formats, list) or not formats or any(f not in allowed for f in formats):
                    raise _child_invalid()
                tool["params"] = {
                    "formats": [f for f in allowed if f in formats],
                    "try_rotate": bool(params_in.get("try_rotate", True)),
                    "try_downscale": bool(params_in.get("try_downscale", True)),
                }
            else:
                tool["params"] = _color_params(params_in)
                colors = item.get("colors") or []
                if not isinstance(colors, list) or len(colors) > MAX_COLORS:
                    raise _child_invalid()
                tool["colors"] = [_color(color) for color in colors]
                if len({color["id"] for color in tool["colors"]}) != len(tool["colors"]):
                    raise _child_invalid()
        except Exception as error:
            if getattr(error, "code", None) == "VISION_CHILD_TOOL_INVALID":
                raise
            raise _child_invalid() from error
        tools.append(tool)
    return tools


def validate_judgment(raw, child_tools):
    if raw is None:
        return None
    if not isinstance(raw, dict):
        raise _rejected("VISION_JUDGMENT_INVALID", 422)
    edge_names = {tool["name"] for tool in child_tools if tool["type"] == "edge_pair"}
    code_names = {tool["name"] for tool in child_tools if tool["type"] in BARCODE_FORMATS}
    color_ids = {
        color["id"] for tool in child_tools if tool["type"] == "color_sort" for color in tool["colors"]
    }
    try:
        count = None if raw.get("count") is None else _range(raw["count"], 0, 1000, True)
        measurements = []
        for rule in raw.get("measurements") or []:
            if not isinstance(rule, dict) or rule.get("tool") not in edge_names:
                raise ValueError("unknown tool")
            measurements.append({
                "tool": rule["tool"],
                "nominal_mm": _number(rule.get("nominal_mm"), 0, 10000),
                "minus_mm": _number(rule.get("minus_mm", 0), 0, 1000),
                "plus_mm": _number(rule.get("plus_mm", 0), 0, 1000),
            })
        codes = []
        for rule in raw.get("codes") or []:
            if not isinstance(rule, dict) or rule.get("tool") not in code_names:
                raise ValueError("unknown code tool")
            mode = rule.get("mode", "any")
            value = rule.get("value")
            if mode not in CODE_MODES:
                raise ValueError("mode")
            if mode == "any":
                value = None
            else:
                if not isinstance(value, str) or len(value) > MAX_CODE_VALUE:
                    raise ValueError("value")
                if mode == "regex":
                    re.compile(value)
            codes.append({"tool": rule["tool"], "mode": mode, "value": value})
        colors = raw.get("colors")
        if colors is not None:
            if not isinstance(colors, list):
                raise ValueError("colors")
            colors = sorted({_number(c, 1, MAX_COLORS, True) for c in colors})
            if any(c not in color_ids for c in colors):
                raise ValueError("unknown color")
    except Exception as error:
        raise _rejected("VISION_JUDGMENT_INVALID", 422) from error
    if len({rule["tool"] for rule in measurements}) != len(measurements):
        raise _rejected("VISION_JUDGMENT_INVALID", 422)
    if len({rule["tool"] for rule in codes}) != len(codes):
        raise _rejected("VISION_JUDGMENT_INVALID", 422)
    return {"count": count, "measurements": measurements, "colors": colors, "codes": codes}


class VisionCommandsMixin:
    vision_contexts = None

    # Worker ----------------------------------------------------------------

    def _vision_python(self):
        config_path = Path(__file__).parent.parent / "camera-runtime.json"
        config = json.loads(config_path.read_text()) if config_path.exists() else {}
        python = os.environ.get("ROBOT_PLANNER_CAMERA_PYTHON") or config.get("python")
        if python and not Path(python).is_absolute():
            python = config_path.parent / python
        if not python or not Path(python).is_file():
            raise _rejected("CAMERA_RUNTIME_NOT_CONFIGURED", 503)
        return str(python)

    def _vision_worker(self, request):
        """Run one worker op; returns its output or raises its error code."""
        python = self._vision_python()
        with tempfile.TemporaryDirectory(prefix="vision-tools-") as temporary:
            request_path = Path(temporary) / "request.json"
            output = Path(temporary) / "result.json"
            request_path.write_text(json.dumps(request), encoding="utf-8")
            try:
                result = subprocess.run(
                    [python, str(Path(__file__).with_name("vision_tools_worker.py")),
                     "--request", str(request_path), "--output", str(output)],
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    timeout=WORKER_TIMEOUT_S,
                    creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
                )
            except subprocess.TimeoutExpired as error:
                raise _rejected("VISION_RUNTIME_FAILED", 504) from error
            if not output.is_file():
                raise _rejected("VISION_RUNTIME_FAILED", 503)
            value = json.loads(output.read_text(encoding="utf-8"))
        if not value.get("passed"):
            raise _rejected(value.get("error") or "VISION_RUNTIME_FAILED", 422)
        return value

    def _vision_model_file(self, process_id, revision):
        root = self.data / "vision" / "models"
        root.mkdir(parents=True, exist_ok=True)
        return root / f"{process_id}-r{revision}.npz"

    # Commands --------------------------------------------------------------

    def _vision_command(self, action, p, actor):
        if action == "vision.capture":
            return self._vision_capture(p, actor)
        if action == "vision.save":
            return self._vision_save(p, actor)
        if action == "vision.teach":
            return self._vision_teach(p, actor)
        if action == "vision.teach_color":
            return self._vision_teach_color(p, actor)
        if action == "vision.test":
            return self._vision_test(p, actor)
        if action == "vision.archive":
            return self._vision_archive(p, actor)
        raise _rejected("UNKNOWN_ACTION", 422)

    def _vision_profile(self, process_id, revision=None):
        try:
            return self.database.profile("vision_processes", process_id, revision)
        except ValueError as error:
            raise _rejected("PROFILE_NOT_FOUND", 404) from error

    def _vision_capture(self, p, actor):
        self._idle()
        # The cell of the active workstation unless the page names one, as the
        # Path page does (the first cell trial on 2026-11-23 failed with
        # PROFILE_NOT_FOUND because no cell was named).
        cell_id = p.get("cell_profile_id") or self.workstation().get("cell_profile_id")
        cell = self._ai_at_inspect_a({"cell_profile_id": cell_id})
        asset = self._capture_physical("vision_inspect_a")
        corrected = self._apply_plate_correction(
            asset, cell["inspect_a"], {"candidates": []}, keep_fit=True
        )
        contexts = self.vision_contexts = dict(self.vision_contexts or {})
        contexts[asset["asset_id"]] = {
            "cell_profile_id": cell["id"],
            "cell_profile_revision": cell["revision"],
            "plate_fit": corrected.get("plate_fit"),
        }
        while len(contexts) > MAX_CONTEXTS:
            contexts.pop(next(iter(contexts)))
        color = (asset.get("capture") or {}).get("color") or {}
        self.database.event(
            "VisionCaptured",
            {"asset_id": asset["asset_id"], "cell_profile_id": cell["id"],
             "cell_profile_revision": cell["revision"],
             "plate_correction": corrected.get("plate_correction")},
            actor,
        )
        return {
            "asset_id": asset["asset_id"],
            "url": f"/api/v1/assets/{asset['asset_id']}",
            "image_size": [color.get("width"), color.get("height")],
            "cell_profile_id": cell["id"],
            "cell_profile_revision": cell["revision"],
        }

    def _vision_save(self, p, actor, locator=None):
        previous = None
        process_id = p.get("id") or str(uuid4())
        if p.get("id"):
            previous = self._vision_profile(process_id)
            if p.get("base_revision") != previous["revision"]:
                raise _rejected("STALE_PROFILE")
        name = str(p.get("name", previous["name"] if previous else "")).strip()
        if not name or len(name) > 120:
            raise _rejected("INVALID_NAME", 422)
        if locator is None:
            locator = validate_locator(p.get("locator"), previous and previous.get("locator"))
        # Stage 2: a save without these keys keeps them (teach saves only the locator).
        if "child_tools" in p:
            child_tools = validate_child_tools(p["child_tools"])
        else:
            child_tools = (previous or {}).get("child_tools") or []
        if locator["type"] != "reader" and any(tool["parent_ref"] is None for tool in child_tools):
            # A tool of a GPM or blob process moves with the part it was drawn on.
            raise _child_invalid()
        raw_judgment = p["judgment"] if "judgment" in p else (previous or {}).get("judgment")
        judgment = validate_judgment(raw_judgment, child_tools)
        scale = p["scale_mm_per_px"] if "scale_mm_per_px" in p else (previous or {}).get("scale_mm_per_px")
        if scale is not None:
            scale = _number(scale, 0.001, 10)
        # Stage 4B: the PLC selects a process by its program number.
        program = p["program_number"] if "program_number" in p else (previous or {}).get("program_number")
        if program is not None:
            program = _number(program, 1, 99, True)
            for other in self.database.profiles("vision_processes"):
                if other["id"] != process_id and other.get("program_number") == program:
                    raise _rejected("VISION_PROGRAM_NUMBER_TAKEN", 409)
        capture = p.get("capture", (previous or {}).get("capture") or "inspect_a")
        if capture not in ("inspect_a", "current"):
            raise _rejected("VISION_REQUEST_INVALID", 422)
        object_id = p.get("object_id", previous.get("object_id") if previous else None)
        if object_id is not None:
            try:
                self.database.profile("objects", object_id)
            except ValueError as error:
                raise _rejected("PROFILE_NOT_FOUND", 404) from error
        value = {
            "id": process_id,
            "name": name,
            "revision": previous["revision"] + 1 if previous else 1,
            "status": "draft",
            "locator": locator,
            "child_tools": child_tools,
            "judgment": judgment,
            "scale_mm_per_px": scale,
            "program_number": program,
            "capture": capture,
            "object_id": object_id,
        }
        self.database.save_profile("vision_processes", value)
        self.database.event(
            "VisionProcessSaved",
            {"id": process_id, "revision": value["revision"], "name": name,
             "type": locator["type"], "trained": bool(locator.get("trained"))},
            actor,
        )
        self._opcua_ready_update()
        return value

    def _vision_teach(self, p, actor):
        process = self._vision_profile(p.get("id"))
        if p.get("base_revision") != process["revision"]:
            raise _rejected("STALE_PROFILE")
        image = self.asset_path(p.get("asset_id"))
        locator = dict(process["locator"])
        if locator["type"] == "reader":
            raise _rejected("VISION_REQUEST_INVALID", 422)
        revision = process["revision"] + 1
        if locator["type"] == "gpm":
            window = p.get("model_window")
            if not isinstance(window, dict):
                raise _rejected("VISION_REQUEST_INVALID", 422)
            model_window = {
                "center_px": _point(window.get("center_px")),
                "size_px": _point(window.get("size_px")),
                "angle_rad": _number(window.get("angle_rad", 0.0), -7, 7),
            }
            training_mask = _pixel_rects(p.get("training_mask"))
            origin = _point(p["origin_px"]) if p.get("origin_px") is not None else None
            model_file = self._vision_model_file(process["id"], revision)
            request = {
                "op": "teach_gpm",
                "image": str(image),
                "model_window": model_window,
                "training_mask": training_mask,
                "contrast_min": locator["params"]["contrast_min"],
                "model_file": str(model_file),
            }
            if origin is not None:
                request["origin_px"] = origin
            teach = self._vision_worker(request)
            locator["trained"] = {
                "asset_id": p["asset_id"],
                "file": model_file.name,
                "origin_px": teach.get("origin_px"),
                "size_px": teach.get("size_px"),
                "points": teach.get("points"),
                "model_window": model_window,
                "training_mask": training_mask,
            }
        else:
            teach = self._vision_worker({
                "op": "teach_blob",
                "image": str(image),
                "search_window": locator["search_window"],
                "params": locator["params"],
                "seed_px": _point(p.get("seed_px")),
            })
            params = dict(locator["params"])
            for name, value in (teach.get("ranges") or {}).items():
                if name in BLOB_RANGES and value is not None:
                    params[name] = _range(value, 0, 1e9)
            locator["params"] = params
            locator["trained"] = {"asset_id": p["asset_id"], "features": teach.get("features")}
        profile = self._vision_save(
            {"id": process["id"], "base_revision": process["revision"], "name": process["name"]},
            actor,
            locator=locator,
        )
        self.database.event(
            "VisionTaught",
            {"id": process["id"], "revision": profile["revision"], "asset_id": p["asset_id"],
             "type": locator["type"], "points": teach.get("points"), "warning": teach.get("warning")},
            actor,
        )
        return {"profile": profile, "teach": teach}

    def _vision_teach_color(self, p, actor):
        process = self._vision_profile(p.get("id"))
        if p.get("base_revision") != process["revision"]:
            raise _rejected("STALE_PROFILE")
        tools = [dict(tool) for tool in process.get("child_tools") or []]
        index = next(
            (i for i, tool in enumerate(tools)
             if tool["type"] == "color_sort" and tool["name"] == p.get("tool")),
            None,
        )
        if index is None:
            raise _rejected("VISION_COLOR_TOOL_NOT_FOUND", 404)
        tool = tools[index]
        window = _rotated_window(p.get("window"))
        measured = self._vision_worker({
            "op": "teach_color",
            "image": str(self.asset_path(p.get("asset_id"))),
            "window": window,
            "params": tool["params"],
        })["color"]
        colors = [dict(color) for color in tool.get("colors") or []]
        color_id = p.get("color_id")
        if color_id is not None:
            color_id = _number(color_id, 1, MAX_COLORS, True)
            existing = next((color for color in colors if color["id"] == color_id), None)
            if existing is None:
                raise _child_invalid()
            name = p.get("name") or existing["name"]
            colors = [color for color in colors if color["id"] != color_id]
        else:
            used = {color["id"] for color in colors}
            free = [i for i in range(1, MAX_COLORS + 1) if i not in used]
            if not free:
                raise _child_invalid()
            color_id, name = free[0], p.get("name")
        colors.append(_color({**measured, "name": name}, color_id))
        tool["colors"] = sorted(colors, key=lambda color: color["id"])
        tools[index] = tool
        profile = self._vision_save(
            {"id": process["id"], "base_revision": process["revision"], "name": process["name"],
             "child_tools": tools},
            actor,
            locator=process["locator"],
        )
        self.database.event(
            "VisionColorTaught",
            {"id": process["id"], "revision": profile["revision"], "tool": tool["name"],
             "color_id": color_id, "asset_id": p.get("asset_id")},
            actor,
        )
        return {"profile": profile, "color": measured, "color_id": color_id}

    def _vision_find(self, process, image):
        locator = process["locator"]
        if locator["type"] == "gpm" and not locator.get("trained"):
            raise _rejected("VISION_PROCESS_NOT_TRAINED", 409)
        request = {
            "op": "find",
            "image": str(image),
            "process": {**locator, "child_tools": process.get("child_tools") or []},
        }
        if locator["type"] == "gpm":
            request["model_file"] = str(self.data / "vision" / "models" / locator["trained"]["file"])
        result = self._vision_worker(request)
        # Stage 2: millimetres from the capture's depth, then the OK/NG judgment.
        image = Path(image)
        bundle = image.parent if image.name == "color.png" else image.with_suffix(".rgbd")
        add_measurements(process, result, depth_scale(bundle))
        return judge(process, result)

    def _vision_test(self, p, actor):
        process = self._vision_profile(p.get("id"), p.get("revision"))
        image = self.asset_path(p.get("asset_id"))
        result = self._vision_find(process, image)
        base_positions = [None] * len(result.get("parts") or [])
        context = (self.vision_contexts or {}).get(p.get("asset_id"))
        bundle = image.with_suffix(".rgbd")
        if context and bundle.is_dir():
            cell = self.database.profile(
                "cells", context["cell_profile_id"], context["cell_profile_revision"]
            )
            for index, part in enumerate(result.get("parts") or []):
                try:
                    point = point_from_pixel(
                        bundle, {"camera_to_base": cell["inspect_a"]["camera_to_base"]}, part["center_px"]
                    )
                except (RgbdError, KeyError, TypeError):
                    continue
                position = list(point["position_base_m"])
                if context.get("plate_fit"):
                    from .fiducials import apply_plate_correction

                    position = apply_plate_correction(position, context["plate_fit"])
                base_positions[index] = [round(float(value), 6) for value in position]
        self.database.event(
            "VisionTestRun",
            {"id": process["id"], "revision": process["revision"], "asset_id": p.get("asset_id"),
             "parts": len(result.get("parts") or []), "time_ms": result.get("time_ms"),
             "timed_out": bool(result.get("timed_out")),
             "ok": result["judgment"]["ok"], "reasons": result["judgment"]["reasons"],
             "valid_count": result["judgment"]["count"],
             # Stage 3: the codes read, for traceability.
             "codes": [
                 {"part": index, "tool": tool, "text": code.get("text"), "format": code.get("format")}
                 for index, part in enumerate(result.get("parts") or [])
                 for tool, code in (part.get("codes") or {}).items()
             ]},
            actor,
        )
        # Vision 4 C: the same result into RPP_VIS_* on the controller.
        from .opcua_service import reason_code, robot_angle_deg

        judgment = dict(result.get("judgment") or {})
        parts = [part for part in result.get("parts") or [] if not part.get("invalidated")]
        judgment["part_reasons"] = [(part.get("judgment") or {}).get("reasons") or [] for part in parts]
        robot = None
        first_index = next((i for i, part in enumerate(result.get("parts") or []) if not part.get("invalidated")), None)
        if first_index is not None and base_positions[first_index] is not None and context:
            x_m, y_m = base_positions[first_index][:2]
            robot = {"x_mm": round(y_m * 1000, 2), "y_mm": round(-x_m * 1000, 2),
                     "angle_deg": round(robot_angle_deg(float(result["parts"][first_index].get("angle_rad") or 0.0),
                                                        cell["inspect_a"]["camera_to_base"]), 2)}
        self._vision_robot_output(int(process.get("program_number") or 0), bool(judgment.get("ok")),
                                  reason_code(judgment), int(judgment.get("count") or 0), robot)
        return {"result": result, "base_positions": base_positions}

    def _vision_archive(self, p, actor):
        process = self._vision_profile(p.get("id"))
        self.database.set_profile_archived("vision_processes", process["id"], True, actor)
        self._opcua_ready_update()
        self.database.event(
            "ProfileArchived",
            {"kind": "vision_processes", "id": process["id"], "revision": process["revision"]},
            actor,
        )
        return {"id": process["id"], "archived": True}

    # Pick ------------------------------------------------------------------

    def _vision_choice(self, p):
        """The vision process a pick run or preview uses, validated."""
        process_id = p.get("vision_process_id")
        if not process_id:
            raise _rejected("VISION_PROCESS_REQUIRED", 422)
        process = self._vision_profile(process_id)
        archived = {
            row["id"] for row in self.database.profiles("vision_processes", include_archived=True)
            if row.get("archived")
        }
        if process["id"] in archived:
            raise _rejected("VISION_PROCESS_REQUIRED", 409)
        if process["locator"]["type"] == "reader":
            raise _rejected("VISION_PROCESS_NOT_LOCATOR", 409)
        if process["locator"]["type"] == "gpm" and not process["locator"].get("trained"):
            raise _rejected("VISION_PROCESS_NOT_TRAINED", 409)
        return {"id": process["id"], "revision": process["revision"]}

    def _classify_vision(self, source_asset, candidates, object_profile, choice, cell):
        """Found parts confirmed by depth objects, in the shape of _classify_ai."""
        from .core import PhysicalRunError

        process = self.database.profile("vision_processes", choice["id"], choice["revision"])
        inspect = cell["inspect_a"]
        region = inspect.get("detection_region") or [0.05, 0.05, 0.9, 0.9]
        bundle = Path(source_asset["bundle"])
        try:
            result = self._vision_find(process, bundle / "color.png")
        except Exception as error:  # the run reports the code, never a traceback
            code = getattr(error, "code", None) or "VISION_RUNTIME_FAILED"
            raise PhysicalRunError(code) from error
        detections = [
            {
                "score": float(part["score"]) / 100.0,
                "center_px": part["center_px"],
                "angle_rad": part.get("angle_rad"),
                "size_px": part.get("size_px"),
                "corners_px": part.get("corners_px"),
            }
            for part in result.get("parts") or []
            # Stage 2: invalidated and NG parts stay on the plate.
            if not part.get("invalidated") and (part.get("judgment") or {}).get("ok", True)
        ]
        rejected = [
            {"center_px": part["center_px"], "reasons": (part.get("judgment") or {}).get("reasons")}
            for part in result.get("parts") or []
            if part.get("invalidated") or not (part.get("judgment") or {}).get("ok", True)
        ]
        try:
            # T-110: the GPM origin is the grip point. A depth object anywhere
            # in the found outline confirms the part, and the grip height is
            # measured by depth at the grip point; the object profile's typed
            # dimensions are not used.
            classification = match_vision_detections(
                bundle,
                region,
                detections,
                [c if isinstance(c, dict) else c.value() for c in candidates],
                inspect["camera_to_base"],
            )
        except AiVisionError as error:
            raise PhysicalRunError(error.code) from error
        classification["method"] = "vision_process"
        classification["vision_process_id"] = process["id"]
        classification["vision_process_revision"] = process["revision"]
        classification["vision_time_ms"] = result.get("time_ms")
        classification["vision_rejected"] = rejected
        classification["vision_judgment"] = result.get("judgment")
        return classification
