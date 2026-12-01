"""Run one exported YOLO26-OBB model over the colour image of a capture (T-039).

The AI vision method recognises parts from the colour image alone, next to the
classic depth detection that stays unchanged.  This process is the model half
of it: it crops the detection region grown by a margin on every side, so a part
lying across the region border is seen whole, letterboxes the crop the way
Ultralytics does before prediction, runs the exported ONNX model on the CPU
through ``onnxruntime`` and writes oriented boxes back in pixels of the *whole*
image.  The JSON result file is always written, so the caller reads the file
instead of the exit code, exactly as it does for ``charuco_worker.py``.  The
margin is given in millimetres at the plate and converted to pixels with the
depth and intrinsics of the capture bundle stored beside the image.

The model is exported with the NMS-free end-to-end head of YOLO26, so one
forward pass already returns the finished detections:

.. code-block:: text

    output0 : (1, max_det, 7) float32
    row     : cx, cy, w, h, score, class_index, angle_rad

``cx, cy, w, h`` are in pixels of the letterboxed network input (``w`` along the
angle direction, and the head does not force ``w >= h``), ``score`` is the class
score and ``angle_rad`` is the clockwise-from-+x direction of the ``w`` side in
the image frame, radians, in the range the head produces.  Anything else is
refused as ``AI_OUTPUT_UNEXPECTED`` instead of being guessed at: a plain export
of the same checkpoint has a ``(1, 4 + classes + 1, anchors)`` output that needs
NMS, and reading it as detections would invent boxes.

Only ``numpy``, ``pillow``, ``OpenCV`` and ``onnxruntime`` are imported, so the
camera runtime runs it as it is.  Pillow reads the image and OpenCV resizes and
pads the pixels, because that is the interpolation the Ultralytics ``LetterBox``
uses and the network has to see the same input; the reading side needs no
OpenCV, which keeps the non-model parts of this file importable in the server
environment.
"""

import argparse
import json
import math
import time
import traceback
from pathlib import Path

import numpy as np

SCHEMA = "AiVisionResult.v1"
# Ultralytics' own prediction default (``conf``); the end-to-end head returns a
# fixed number of rows, so this is what turns them into detections.
DEFAULT_SCORE_MIN = 0.25
# The detection region selects parts by the centre of their detection (T-044),
# so the model is fed the region grown by this many millimetres at the plate:
# a part lying across the region border is then seen whole and can be detected.
# The value matches ``rgbd.DETECTION_REGION_MARGIN_MM``; the worker cannot import
# the package, so the number is repeated here and the caller may override it.
DEFAULT_MARGIN_MM = 60.0
# One row of the end-to-end head: cx, cy, w, h, score, class index, angle.
OBB_ROW = 7
# Letterbox padding colour of the Ultralytics transform.
PADDING_VALUE = 114


class WorkerError(RuntimeError):
    """A refusal carrying the code the caller reads from the result file."""

    def __init__(self, code: str, detail: str | None = None):
        super().__init__(code)
        self.code = code
        self.detail = detail


def parse_region(text) -> list[float]:
    """The detection region as ``[x, y, w, h]`` normalised fractions."""

    try:
        values = [float(part) for part in str(text).split(",")]
    except ValueError as error:
        raise WorkerError("AI_REGION_INVALID", "region is not four numbers") from error
    if len(values) != 4 or not all(math.isfinite(value) for value in values):
        raise WorkerError("AI_REGION_INVALID", "region is not four numbers")
    if min(values) < 0 or values[0] + values[2] > 1 or values[1] + values[3] > 1:
        raise WorkerError("AI_REGION_INVALID", "region does not lie inside 0..1")
    if values[2] <= 0 or values[3] <= 0:
        raise WorkerError("AI_REGION_INVALID", "region has no area")
    return values


def region_pixels(region, width: int, height: int):
    """The crop rectangle of ``region``, the same integers the detector cuts."""

    x0, y0 = int(region[0] * width), int(region[1] * height)
    x1, y1 = int((region[0] + region[2]) * width), int((region[1] + region[3]) * height)
    if x1 <= x0 or y1 <= y0:
        raise WorkerError("AI_REGION_INVALID", "region is smaller than one pixel")
    return x0, y0, x1, y1


def bundle_depth(image_path):
    """The depth and intrinsics stored beside a colour image of a capture.

    ``camera.run_ai_model`` passes ``<capture>.rgbd/color.png``, and that folder
    also holds the aligned depth of the same frame (``depth_raw.npy`` and
    ``report.json``).  The margin in millimetres is converted to pixels with
    that depth and those intrinsics, so the worker needs no extra caller
    argument.  Returns ``(raw, scale_mm, fx, fy)`` or None when the files are
    absent or unreadable, which is the case for an arbitrary image.
    """

    folder = Path(image_path).parent
    try:
        report = json.loads((folder / "report.json").read_text(encoding="utf-8"))
        raw = np.load(folder / "depth_raw.npy", allow_pickle=False)
    except (OSError, ValueError, json.JSONDecodeError):
        return None
    if raw.ndim != 2 or not np.any(raw > 0):
        return None
    depth_info = report.get("depth") or {}
    intrinsics = report.get("projection_intrinsic") or (
        (report.get("intrinsics") or {}).get("depth_intrinsic") or {}
    )
    try:
        scale_mm = float(depth_info.get("scale_mm") or 0)
        fx, fy = float(intrinsics["fx"]), float(intrinsics["fy"])
    except (KeyError, TypeError, ValueError):
        return None
    if not 0 < scale_mm < 100 or fx <= 0 or fy <= 0:
        return None
    return raw, scale_mm, fx, fy


def crop_pixels(region, width: int, height: int, margin_mm: float, image_path=None):
    """The pixel window the model is fed: the region grown by ``margin_mm``.

    The margin is in millimetres at the plate and is converted separately for
    each axis with that axis's focal length, exactly as
    ``rgbd._grown_window`` does for the depth detector, then clamped to the
    image.  Without a capture bundle beside ``image_path`` there is no depth to
    convert with, so the plain region is returned and ``margin_px`` is zero;
    the result file shows which window was used.  Returns
    ``((x0, y0, x1, y1), (margin_x, margin_y))``.
    """

    x0, y0, x1, y1 = region_pixels(region, width, height)
    if not margin_mm or margin_mm <= 0:
        return (x0, y0, x1, y1), (0.0, 0.0)
    depth = bundle_depth(image_path) if image_path is not None else None
    if depth is None:
        return (x0, y0, x1, y1), (0.0, 0.0)
    raw, scale_mm, fx, fy = depth
    if raw.shape != (height, width):
        return (x0, y0, x1, y1), (0.0, 0.0)
    values = raw[y0:y1, x0:x1]
    measured = values[values > 0]
    if measured.size == 0:
        return (x0, y0, x1, y1), (0.0, 0.0)
    plate_m = float(np.median(measured)) * scale_mm / 1000.0
    if plate_m <= 0:
        return (x0, y0, x1, y1), (0.0, 0.0)
    margin_x = float(margin_mm) / 1000.0 * fx / plate_m
    margin_y = float(margin_mm) / 1000.0 * fy / plate_m
    return (
        max(0, int(math.floor(x0 - margin_x))),
        max(0, int(math.floor(y0 - margin_y))),
        min(width, int(math.ceil(x1 + margin_x))),
        min(height, int(math.ceil(y1 + margin_y))),
    ), (margin_x, margin_y)


def read_image(path):
    """One colour image as an ``uint8`` RGB array."""

    from PIL import Image

    try:
        with Image.open(path) as handle:
            return np.asarray(handle.convert("RGB"), dtype=np.uint8)
    except (OSError, ValueError) as error:
        raise WorkerError("AI_IMAGE_UNREADABLE", str(error)) from error


def letterbox_geometry(width: int, height: int, imgsz: int):
    """Ultralytics' ``LetterBox`` parameters for a ``width`` x ``height`` image.

    The prediction defaults are ``auto=False``, ``scaleup=True`` and
    ``center=True``, so the ratio is the smaller of the two and the padding is
    split in half.  ``round`` is Python's own, which is what the library uses,
    so a half pixel of padding falls on the same side here.

    The image is resized to the rounded ``new_unpad``, so the scale actually
    applied to each axis is ``new_unpad / original``; those two gains are what
    the caller inverts with.  They differ from ``ratio`` in the last bit
    whenever the rounding moved a side, and Ultralytics' own ``scale_boxes``
    inverts with the same two gains.  Returns ``(ratio, new_unpad,
    (left, top, right, bottom), (gain_x, gain_y))``.
    """

    ratio = min(imgsz / float(height), imgsz / float(width))
    new_unpad = (round(width * ratio), round(height * ratio))
    dw = (imgsz - new_unpad[0]) / 2.0
    dh = (imgsz - new_unpad[1]) / 2.0
    left, right = round(dw - 0.1), round(dw + 0.1)
    top, bottom = round(dh - 0.1), round(dh + 0.1)
    gains = (new_unpad[0] / float(width), new_unpad[1] / float(height))
    return ratio, new_unpad, (left, top, right, bottom), gains


def letterbox(image, imgsz: int):
    """Resize and pad one RGB crop exactly as Ultralytics' prediction does."""

    import cv2

    height, width = image.shape[:2]
    _, new_unpad, (left, top, right, bottom), gains = letterbox_geometry(
        width, height, imgsz
    )
    resized = (
        image
        if (width, height) == new_unpad
        else cv2.resize(image, new_unpad, interpolation=cv2.INTER_LINEAR)
    )
    padded = cv2.copyMakeBorder(
        resized, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(PADDING_VALUE,) * 3
    )
    return padded, gains, left, top


def model_input(image, imgsz: int):
    """The ``(1, 3, imgsz, imgsz)`` float tensor the network expects.

    Pillow already returned RGB and Ultralytics flips its BGR array to RGB
    before the forward pass, so the channels agree without a further swap.
    Returns the tensor and the gains and padding the boxes come back through.
    """

    padded, gains, left, top = letterbox(image, imgsz)
    tensor = padded.transpose(2, 0, 1)[None].astype(np.float32) / 255.0
    return np.ascontiguousarray(tensor), gains, left, top


def decode_rows(output, classes: int, score_min: float) -> list[dict]:
    """Read the end-to-end head output as rows in letterbox pixels.

    Rows at or below ``score_min`` are dropped, the way Ultralytics' prediction
    drops them.  A class index outside ``classes`` means the file is not the
    model the caller thinks it is, so the whole result is refused.
    """

    array = np.asarray(output)
    if array.ndim == 3 and array.shape[0] == 1:
        array = array[0]
    if array.ndim != 2 or array.shape[1] != OBB_ROW:
        raise WorkerError(
            "AI_OUTPUT_UNEXPECTED",
            "output shape %s is not (1, max_det, %d); the model was probably "
            "exported without the end-to-end head" % (list(np.shape(output)), OBB_ROW),
        )
    if not np.isfinite(array).all():
        raise WorkerError("AI_OUTPUT_UNEXPECTED", "output holds non-finite values")
    rows = []
    for row in array:
        score = float(row[4])
        if not score > float(score_min):
            continue
        class_index = int(row[5])
        if class_index < 0 or class_index >= int(classes) or score > 1.0 + 1e-6:
            raise WorkerError(
                "AI_OUTPUT_UNEXPECTED",
                "row %s does not fit %d classes" % (np.round(row, 4).tolist(), int(classes)),
            )
        rows.append(
            {
                "class_index": class_index,
                "score": score,
                "center_px": (float(row[0]), float(row[1])),
                "size_px": (float(row[2]), float(row[3])),
                "angle_rad": float(row[6]),
            }
        )
    return rows


def to_image_pixels(rows, gains, left: float, top: float, origin) -> list[dict]:
    """Map rows from letterbox pixels back to pixels of the whole image.

    The letterbox is a scale and a translation, so the centre and the two sides
    move together and the angle does not change, which is how Ultralytics'
    ``scale_boxes`` reads a rotated box back.  The corners come from the same
    ``xywhr`` reading (``xywhr2xyxyxyxy``), in the order a YOLO OBB label line
    lists them.
    """

    gain_x, gain_y = float(gains[0]), float(gains[1])
    if not (gain_x > 0 and gain_y > 0):
        raise WorkerError("AI_OUTPUT_UNEXPECTED", "letterbox gain is not positive")
    x0, y0 = origin
    detections = []
    for row in rows:
        centre_x = (row["center_px"][0] - left) / gain_x + x0
        centre_y = (row["center_px"][1] - top) / gain_y + y0
        width = row["size_px"][0] / gain_x
        height = row["size_px"][1] / gain_y
        angle = row["angle_rad"]
        cos, sin = math.cos(angle), math.sin(angle)
        along_x, along_y = width / 2.0 * cos, width / 2.0 * sin
        across_x, across_y = -height / 2.0 * sin, height / 2.0 * cos
        corners = [
            (centre_x + along_x + across_x, centre_y + along_y + across_y),
            (centre_x + along_x - across_x, centre_y + along_y - across_y),
            (centre_x - along_x - across_x, centre_y - along_y - across_y),
            (centre_x - along_x + across_x, centre_y - along_y + across_y),
        ]
        detections.append(
            {
                "class_index": row["class_index"],
                "score": round(float(row["score"]), 6),
                "center_px": [round(centre_x, 3), round(centre_y, 3)],
                "size_px": [round(width, 3), round(height, 3)],
                "angle_rad": round(angle, 6),
                "corners_px": [[round(u, 3), round(v, 3)] for u, v in corners],
            }
        )
    return detections


def load_model(path, imgsz: int):
    """One CPU ``onnxruntime`` session whose input is ``imgsz`` square."""

    model_path = Path(path)
    if not model_path.is_file():
        raise WorkerError("AI_MODEL_UNREADABLE", "model file is missing")
    try:
        import onnxruntime
    except ImportError as error:
        raise WorkerError("AI_MODEL_UNREADABLE", "onnxruntime is not available") from error
    try:
        session = onnxruntime.InferenceSession(
            str(model_path), providers=["CPUExecutionProvider"]
        )
    except Exception as error:  # onnxruntime raises its own C++ exception type
        raise WorkerError("AI_MODEL_UNREADABLE", str(error)) from error
    inputs = session.get_inputs()
    if len(inputs) != 1:
        raise WorkerError("AI_MODEL_UNREADABLE", "%d model inputs" % len(inputs))
    shape = list(inputs[0].shape)
    if len(shape) != 4 or shape[1] != 3:
        raise WorkerError("AI_MODEL_UNREADABLE", "input shape %s is not an image" % shape)
    # A dynamic axis comes through as a string and takes whatever is passed.
    for axis in (2, 3):
        value = shape[axis]
        if isinstance(value, int) and value != int(imgsz):
            raise WorkerError(
                "AI_MODEL_UNREADABLE",
                "input shape %s does not match --imgsz %d" % (shape, int(imgsz)),
            )
    return session


def run(args) -> dict:
    """The whole worker as one call, so a test needs no subprocess."""

    imgsz = int(args.imgsz)
    if imgsz < 1:
        raise WorkerError("AI_MODEL_UNREADABLE", "--imgsz must be positive")
    region = parse_region(args.region)
    margin_mm = float(getattr(args, "margin_mm", DEFAULT_MARGIN_MM))
    if not math.isfinite(margin_mm) or margin_mm < 0:
        raise WorkerError(
            "AI_MARGIN_INVALID", "margin must be a finite, non-negative number of millimetres"
        )
    image = read_image(args.image)
    height, width = image.shape[:2]
    (x0, y0, x1, y1), margin_px = crop_pixels(
        region, width, height, margin_mm, args.image
    )
    crop = np.ascontiguousarray(image[y0:y1, x0:x1])
    session = load_model(args.model, imgsz)
    tensor, gains, left, top = model_input(crop, imgsz)
    started = time.perf_counter()
    try:
        outputs = session.run(None, {session.get_inputs()[0].name: tensor})
    except Exception as error:
        raise WorkerError("AI_MODEL_UNREADABLE", str(error)) from error
    inference_ms = (time.perf_counter() - started) * 1000.0
    if len(outputs) != 1:
        raise WorkerError("AI_OUTPUT_UNEXPECTED", "%d model outputs" % len(outputs))
    rows = decode_rows(outputs[0], args.classes, args.score_min)
    return {
        "schema": SCHEMA,
        "passed": True,
        "region": region,
        "crop_px": [x0, y0, x1, y1],
        "margin_mm": margin_mm,
        "margin_px": [round(float(margin_px[0]), 3), round(float(margin_px[1]), 3)],
        "detections": to_image_pixels(rows, gains, left, top, (x0, y0)),
        "inference_ms": round(inference_ms, 3),
        "input_size": [imgsz, imgsz],
    }


def write_result(output, result) -> None:
    """Write the result file, creating its folder when the caller asked for one."""

    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True, help="exported ONNX model")
    parser.add_argument("--image", type=Path, required=True, help="colour image of the capture")
    parser.add_argument("--region", required=True, help="detection region x,y,w,h as fractions")
    parser.add_argument(
        "--margin-mm",
        type=float,
        default=DEFAULT_MARGIN_MM,
        help="millimetres at the plate the model crop grows by on every side",
    )
    parser.add_argument("--imgsz", type=int, required=True, help="square network input size")
    parser.add_argument("--classes", type=int, required=True, help="number of classes of the model")
    parser.add_argument("--output", type=Path, required=True, help="result file to write")
    parser.add_argument(
        "--score-min",
        type=float,
        default=DEFAULT_SCORE_MIN,
        help="score a detection has to exceed",
    )
    args = parser.parse_args()
    try:
        result = run(args)
    except WorkerError as error:
        result = {"schema": SCHEMA, "passed": False, "error": error.code}
        if error.detail:
            result["detail"] = str(error.detail)
    write_result(args.output, result)


def main_with_failure_file() -> None:
    """Run ``main`` and record an unexpected failure in the result file.

    The caller reads the file, so a bug must not leave it missing.  None of the
    four documented codes describes an internal error, and the caller treats
    every refusal the same way - no detection, nothing is picked - so the
    failure is reported as an unexpected result with the exception beside it.
    """

    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--output", type=Path)
    known, _ = parser.parse_known_args()
    try:
        main()
    except SystemExit:
        raise
    except Exception:
        if known.output is not None:
            write_result(
                known.output,
                {
                    "schema": SCHEMA,
                    "passed": False,
                    "error": "AI_OUTPUT_UNEXPECTED",
                    "detail": traceback.format_exc(limit=3).strip().splitlines()[-1],
                },
            )
            return
        raise


if __name__ == "__main__":
    main_with_failure_file()
