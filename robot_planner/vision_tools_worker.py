"""Run a vision locator, child-tool or teaching request in the camera runtime."""

import argparse
import json
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def run(request):
    from robot_planner.vision_tools import blob, children, gpm
    from robot_planner.vision_tools.common import bounded, invalid, read_image, result

    if not isinstance(request, dict) or request.get("op") not in ("teach_gpm", "teach_blob", "teach_color", "find"):
        invalid("op")
    if not isinstance(request.get("image"), str) or not request["image"]:
        invalid("image")
    image = read_image(request["image"])
    if request["op"] == "teach_gpm":
        if not isinstance(request.get("model_file"), str) or not request["model_file"]:
            invalid("model_file")
        model = gpm.teach(image, request.get("model_window"), request.get("training_mask", []),
                          request.get("origin_px"), request.get("contrast_min", 30))
        gpm.save(model, request["model_file"])
        return gpm.teach_result(model)
    if request["op"] == "teach_blob":
        return blob.teach(image, request.get("search_window", [0, 0, 1, 1]),
                          request.get("params", {}), request.get("seed_px"))
    if request["op"] == "teach_color":
        return children.teach_color(image, request.get("window"), request.get("params", {}))
    process = request.get("process")
    if not isinstance(process, dict) or process.get("type") not in ("gpm", "blob", "reader"):
        invalid("process.type")
    child_tools = process.get("child_tools", [])
    children.validate_child_tools(child_tools, reader=process["type"] == "reader")
    if process["type"] == "reader":
        height, width = image.shape[:2]
        model_id = bounded(process.get("model_id", 1), 0, float("inf"), "model_id", integer=True)
        part = {"center_px": [width / 2, height / 2], "angle_rad": 0, "scale": 1, "score": 100,
                "size_px": [width, height], "corners_px": [[0, 0], [width, 0], [width, height], [0, height]],
                "model_id": model_id, "reader": True}
        value = result(image, [part], 0)
    elif process["type"] == "blob":
        value = blob.find(image, process)
    else:
        value = gpm.find(image, gpm.load(request.get("model_file")), process)
    started_children = time.perf_counter()
    value["parts"] = [children.run_children(image, part, child_tools) for part in value["parts"]]
    value["time_ms"] += (time.perf_counter() - started_children) * 1000
    return value


def main():
    # Discover the destination before parsing the full CLI so malformed
    # arguments still produce a failure file whenever a destination exists.
    destination = argparse.ArgumentParser(add_help=False)
    destination.add_argument("--output", type=Path)
    known, _ = destination.parse_known_args()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--request", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    started = time.perf_counter()
    try:
        args = parser.parse_args()
    except SystemExit as error:
        if error.code == 0 or known.output is None:
            raise
        args = known
        value = {"schema": "VisionResult.v1", "passed": False, "error": "VISION_REQUEST_INVALID",
                 "parts": [], "timed_out": False, "detail": "invalid command line"}
    else:
        try:
            try:
                request = json.loads(args.request.read_text(encoding="utf-8"))
            except (OSError, ValueError) as error:
                value = {"schema": "VisionResult.v1", "passed": False, "error": "VISION_REQUEST_INVALID",
                         "parts": [], "timed_out": False, "detail": str(error)}
            else:
                value = run(request)
        except Exception as error:
            value = {"schema": "VisionResult.v1", "passed": False,
                     "error": getattr(error, "code", "VISION_INTERNAL"),
                     "parts": [], "timed_out": False, "detail": str(error)}
    value.setdefault("error", None)
    value["time_ms"] = (time.perf_counter() - started) * 1000
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(value, allow_nan=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
