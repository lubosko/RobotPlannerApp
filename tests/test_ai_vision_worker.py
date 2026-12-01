"""The AI vision worker: decoding, letterbox maths, error codes and parity (T-039).

Most of this file runs with the server environment and needs no model: the
letterbox parameters, the decode of the NMS-free head output, the mapping of a
box back to the whole image and the refusal codes are all pure functions of the
worker module.  Two tests need the camera runtime (``.venv-camera``) because
only it has ``onnxruntime`` and OpenCV, and the parity test additionally needs
the training runtime (``.venv-yolo``) with the exported pretrained model at
``tmp/yolo26n-obb.onnx``; it skips itself when any of those is absent, or when
that file is not an end-to-end export.

The parity run is the one the card asks for: the same image goes through this
worker and through Ultralytics' own prediction, and the centres have to agree
within one pixel and the angles within one degree modulo 180.  The worker
rounds its pixels to three decimals and the reference goes through Ultralytics'
own box scaling, so the comparison carries a small tolerance rather than
demanding equality.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import os
import shutil
import subprocess
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
WORKER_PATH = ROOT / "robot_planner" / "ai_vision_worker.py"
RECORDINGS = ROOT / "recordings" / "preview_debug"
SCRATCH = ROOT / "tmp" / "test_ai_vision_worker"
CAMERA_PYTHON = ROOT / ".venv-camera" / "Scripts" / "python.exe"
YOLO_PYTHON = ROOT / ".venv-yolo" / "Scripts" / "python.exe"
# Ultralytics writes its settings into %APPDATA% by default, which the agent
# sandbox refuses; the training environment points it inside the project.
YOLO_CONFIG_DIR = ROOT / "vision_lab" / "runs" / "config"
MODEL = ROOT / "tmp" / "yolo26n-obb.onnx"
CLASSES = 15
IMGSZ = 640
SCORE_MIN = 0.25
# The fixed region the subprocess tests pass to the worker, independent of the
# capture's own region, so the command and its expectations cannot drift apart.
COMMAND_REGION = [0.25, 0.25, 0.5, 0.5]

# One Ultralytics session for every crop, so the parity test pays the torch
# import once.  The job file is a list of {"name", "crop"} and the answer is a
# list of detections in pixels of each crop.
REFERENCE_SCRIPT = """
import json
import sys

from ultralytics import YOLO

jobs = json.loads(open(sys.argv[2], encoding="utf-8").read())
model = YOLO(sys.argv[1])
answer = {}
for job in jobs:
    result = model.predict(source=job["crop"], imgsz=640, conf=float(sys.argv[3]), verbose=False)[0]
    obb = result.obb
    answer[job["name"]] = [
        {
            "xywhr": [float(value) for value in obb.xywhr[index]],
            "score": float(obb.conf[index]),
            "class_index": int(obb.cls[index]),
        }
        for index in range(len(obb))
    ]
print("REFERENCE_JSON " + json.dumps(answer))
"""


def load_worker():
    """The worker module, loaded by path because it is run as a script."""

    spec = importlib.util.spec_from_file_location("ai_vision_worker", WORKER_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


WORKER = load_worker()


def expected_corners(centre, size, angle):
    """``xywhr2xyxyxyxy`` of Ultralytics, written out for the test."""

    cos, sin = math.cos(angle), math.sin(angle)
    along = (size[0] / 2.0 * cos, size[0] / 2.0 * sin)
    across = (-size[1] / 2.0 * sin, size[1] / 2.0 * cos)
    corners = []
    for along_sign, across_sign in ((1, 1), (1, -1), (-1, -1), (-1, 1)):
        corners.append(
            [
                centre[0] + along_sign * along[0] + across_sign * across[0],
                centre[1] + along_sign * along[1] + across_sign * across[1],
            ]
        )
    return corners


def grown_pixels(bundle, region, margin_mm=WORKER.DEFAULT_MARGIN_MM):
    """The window the worker crops (T-044), computed here independently.

    The worker grows the detection region by a margin in millimetres at the
    plate, converted with the depth and intrinsics of the capture bundle.  The
    parity test has to feed Ultralytics the same window, so this repeats that
    arithmetic in the test instead of calling the worker's helper.
    """

    with Image.open(bundle / "color.png") as image:
        width, height = image.size
    x0, y0 = int(region[0] * width), int(region[1] * height)
    x1, y1 = int((region[0] + region[2]) * width), int((region[1] + region[3]) * height)
    report = json.loads((bundle / "report.json").read_text(encoding="utf-8"))
    raw = np.load(bundle / "depth_raw.npy")
    intr = report.get("projection_intrinsic") or (
        (report.get("intrinsics") or {}).get("depth_intrinsic") or {}
    )
    scale_mm = float((report.get("depth") or {})["scale_mm"])
    fx, fy = float(intr["fx"]), float(intr["fy"])
    values = raw[y0:y1, x0:x1]
    plate_m = float(np.median(values[values > 0])) * scale_mm / 1000.0
    margin_x = margin_mm / 1000.0 * fx / plate_m
    margin_y = margin_mm / 1000.0 * fy / plate_m
    return (
        max(0, int(math.floor(x0 - margin_x))),
        max(0, int(math.floor(y0 - margin_y))),
        min(width, int(math.ceil(x1 + margin_x))),
        min(height, int(math.ceil(y1 + margin_y))),
    )


def row(centre, size, score, class_index, angle):
    """One row of the end-to-end head as the model writes it."""

    return [centre[0], centre[1], size[0], size[1], score, class_index, angle]


class LetterboxGeometryTests(unittest.TestCase):
    """The parameters Ultralytics' LetterBox computes for prediction."""

    def test_a_recorded_crop_is_letterboxed_like_ultralytics(self):
        # 512 x 418 into 640: the width is the tight side, so the height is
        # rounded from 522.5 down to 522 (Python rounds to even) and the 118
        # remaining rows split into 59 above and 59 below.
        ratio, new_unpad, pads, gains = WORKER.letterbox_geometry(512, 418, IMGSZ)
        self.assertAlmostEqual(ratio, 1.25)
        self.assertEqual(new_unpad, (640, 522))
        self.assertEqual(pads, (0, 59, 0, 59))
        self.assertAlmostEqual(gains[0], 1.25)
        self.assertAlmostEqual(gains[1], 522.0 / 418.0)

    def test_half_a_pixel_of_padding_goes_to_the_lower_side(self):
        # 1234 x 800 into 640: the height rounds to 415, so the 225 padding rows
        # are split 112 above and 113 below, exactly as round(dh - 0.1) and
        # round(dh + 0.1) do.
        ratio, new_unpad, pads, gains = WORKER.letterbox_geometry(1234, 800, IMGSZ)
        self.assertAlmostEqual(ratio, 640.0 / 1234.0)
        self.assertEqual(new_unpad, (640, 415))
        self.assertEqual(pads, (0, 112, 0, 113))
        self.assertAlmostEqual(gains[0], 640.0 / 1234.0)
        self.assertAlmostEqual(gains[1], 415.0 / 800.0)

    def test_a_small_image_is_scaled_up_and_stays_centred(self):
        ratio, new_unpad, pads, gains = WORKER.letterbox_geometry(64, 48, IMGSZ)
        self.assertAlmostEqual(ratio, 10.0)
        self.assertEqual(new_unpad, (640, 480))
        self.assertEqual(pads, (0, 80, 0, 80))
        self.assertAlmostEqual(gains[0], 10.0)
        self.assertAlmostEqual(gains[1], 10.0)

    def test_the_padding_fills_the_network_input_exactly(self):
        for width, height in ((512, 418), (1234, 800), (64, 48), (100, 400), (640, 640)):
            with self.subTest(size=(width, height)):
                _, new_unpad, (left, top, right, bottom), _ = WORKER.letterbox_geometry(
                    width, height, IMGSZ
                )
                self.assertEqual(new_unpad[0] + left + right, IMGSZ)
                self.assertEqual(new_unpad[1] + top + bottom, IMGSZ)
                self.assertGreaterEqual(new_unpad[0], 1)
                self.assertGreaterEqual(new_unpad[1], 1)


class DecodeTests(unittest.TestCase):
    """Reading the rows of the NMS-free head."""

    def test_rows_above_the_score_are_read(self):
        output = np.asarray(
            [
                [
                    row((10.0, 20.0), (30.0, 40.0), 0.9, 2, 0.5),
                    row((1.0, 2.0), (3.0, 4.0), 0.4, 7, -0.5),
                    row((5.0, 6.0), (7.0, 8.0), 0.1, 1, 0.0),
                ]
            ],
            dtype=np.float32,
        )
        rows = WORKER.decode_rows(output, CLASSES, SCORE_MIN)
        self.assertEqual(len(rows), 2)
        self.assertEqual(rows[0]["class_index"], 2)
        self.assertAlmostEqual(rows[0]["score"], 0.9, places=6)
        self.assertEqual(rows[0]["center_px"], (10.0, 20.0))
        self.assertEqual(rows[0]["size_px"], (30.0, 40.0))
        self.assertAlmostEqual(rows[0]["angle_rad"], 0.5)
        self.assertEqual(rows[1]["class_index"], 7)

    def test_the_threshold_is_the_one_ultralytics_uses(self):
        # ``non_max_suppression`` keeps ``score > conf``; a row exactly on the
        # threshold is dropped, and so is everything below it.
        output = np.asarray(
            [
                [
                    row((1.0, 1.0), (2.0, 2.0), SCORE_MIN, 0, 0.0),
                    row((2.0, 2.0), (2.0, 2.0), SCORE_MIN + 1e-6, 0, 0.0),
                ]
            ],
            dtype=np.float32,
        )
        rows = WORKER.decode_rows(output, CLASSES, SCORE_MIN)
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["center_px"], (2.0, 2.0))

    def test_a_two_dimensional_output_is_read_as_one_image(self):
        output = np.asarray(
            [row((1.0, 2.0), (3.0, 4.0), 0.8, 1, 0.25)], dtype=np.float32
        )
        rows = WORKER.decode_rows(output, CLASSES, SCORE_MIN)
        self.assertEqual(len(rows), 1)

    def test_a_plain_export_is_refused_instead_of_guessed(self):
        # (1, 4 + classes + 1, anchors) is what the same checkpoint exports
        # without the end-to-end head; it needs NMS and must never be read as
        # detections.
        output = np.zeros((1, CLASSES + 5, 8400), dtype=np.float32)
        with self.assertRaises(WORKER.WorkerError) as caught:
            WORKER.decode_rows(output, CLASSES, SCORE_MIN)
        self.assertEqual(caught.exception.code, "AI_OUTPUT_UNEXPECTED")
        self.assertIn("8400", caught.exception.detail)

    def test_a_non_finite_output_is_refused(self):
        output = np.asarray(
            [[row((1.0, 2.0), (3.0, 4.0), float("nan"), 1, 0.0)]], dtype=np.float32
        )
        with self.assertRaises(WORKER.WorkerError) as caught:
            WORKER.decode_rows(output, CLASSES, SCORE_MIN)
        self.assertEqual(caught.exception.code, "AI_OUTPUT_UNEXPECTED")

    def test_a_class_outside_the_model_is_refused(self):
        output = np.asarray(
            [[row((1.0, 2.0), (3.0, 4.0), 0.9, CLASSES, 0.0)]], dtype=np.float32
        )
        with self.assertRaises(WORKER.WorkerError) as caught:
            WORKER.decode_rows(output, CLASSES, SCORE_MIN)
        self.assertEqual(caught.exception.code, "AI_OUTPUT_UNEXPECTED")

    def test_a_score_that_is_not_a_probability_is_refused(self):
        # A raw logit column would mean the file is not the exported head.
        output = np.asarray([[row((1.0, 2.0), (3.0, 4.0), 4.5, 1, 0.0)]], dtype=np.float32)
        with self.assertRaises(WORKER.WorkerError) as caught:
            WORKER.decode_rows(output, CLASSES, SCORE_MIN)
        self.assertEqual(caught.exception.code, "AI_OUTPUT_UNEXPECTED")


class BackMappingTests(unittest.TestCase):
    """From letterbox pixels to pixels of the whole image."""

    GEOMETRY = WORKER.letterbox_geometry(512, 418, IMGSZ)
    ORIGIN = (384, 273)

    def map_rows(self, rows, origin=None):
        _, _, (left, top, _, _), gains = self.GEOMETRY
        return WORKER.to_image_pixels(
            WORKER.decode_rows(np.asarray([rows], dtype=np.float32), CLASSES, SCORE_MIN),
            gains,
            left,
            top,
            self.ORIGIN if origin is None else origin,
        )

    def test_the_crop_origin_is_added_and_the_letterbox_is_undone(self):
        detections = self.map_rows([row((320.0, 320.0), (50.0, 25.0), 0.9, 3, 0.0)])
        self.assertEqual(len(detections), 1)
        detection = detections[0]
        # The centre of the letterboxed input is not the centre of the crop: the
        # crop is 512 wide but only 522 of the 640 input rows are image, so the
        # vertical centre sits at (320 - 59) / (522/418) = 209.0 crop pixels.
        self.assertAlmostEqual(detection["center_px"][0], 320.0 / 1.25 + 384, places=3)
        self.assertAlmostEqual(
            detection["center_px"][1], (320.0 - 59.0) / (522.0 / 418.0) + 273, places=3
        )
        self.assertAlmostEqual(detection["size_px"][0], 50.0 / 1.25, places=3)
        self.assertAlmostEqual(detection["size_px"][1], 25.0 / (522.0 / 418.0), places=3)
        self.assertEqual(detection["angle_rad"], 0.0)
        self.assertEqual(detection["class_index"], 3)

    def test_a_quarter_turn_puts_the_long_side_on_the_other_axis(self):
        detections = self.map_rows(
            [row((100.0, 200.0), (40.0, 20.0), 0.9, 0, math.pi / 2.0)]
        )
        centre = detections[0]["center_px"]
        corners = detections[0]["corners_px"]
        self.assertAlmostEqual(detections[0]["angle_rad"], math.pi / 2.0, places=6)
        for expected in expected_corners(centre, detections[0]["size_px"], math.pi / 2.0):
            distance = min(
                math.dist(corner, expected) for corner in corners
            )
            self.assertLess(distance, 1e-3)

    def test_the_corners_are_in_the_order_of_a_yolo_obb_line(self):
        rows = [row((260.0, 300.0), (60.0, 30.0), 0.9, 1, 0.4)]
        detection = self.map_rows(rows)[0]
        wanted = expected_corners(
            detection["center_px"], detection["size_px"], detection["angle_rad"]
        )
        self.assertEqual(len(detection["corners_px"]), 4)
        for corner, target in zip(detection["corners_px"], wanted):
            self.assertLess(math.dist(corner, target), 1e-3)

    def test_an_angle_and_the_same_angle_plus_half_a_turn_give_the_same_box(self):
        first = self.map_rows([row((200.0, 250.0), (40.0, 20.0), 0.9, 0, 0.3)])[0]
        second = self.map_rows([row((200.0, 250.0), (40.0, 20.0), 0.9, 0, 0.3 + math.pi)])[0]
        self.assertAlmostEqual(first["center_px"][0], second["center_px"][0])
        # The half turn rotates the corner list onto itself, so the two orders
        # differ; the rectangle is the same one, corner for corner.
        for corner in second["corners_px"]:
            self.assertLess(
                min(math.dist(corner, target) for target in first["corners_px"]), 1e-3
            )

    def test_a_non_positive_gain_is_refused(self):
        with self.assertRaises(WORKER.WorkerError) as caught:
            WORKER.to_image_pixels([], (0.0, 1.0), 0, 0, (0, 0))
        self.assertEqual(caught.exception.code, "AI_OUTPUT_UNEXPECTED")


class ErrorCodeTests(unittest.TestCase):
    """Every refusal has a code, and the region is the caller's contract."""

    def setUp(self):
        SCRATCH.mkdir(parents=True, exist_ok=True)
        self.addCleanup(shutil.rmtree, SCRATCH, ignore_errors=True)
        Image.new("RGB", (64, 48), "gray").save(SCRATCH / "image.png")

    def arguments(self, **overrides):
        values = {
            "model": SCRATCH / "missing.onnx",
            "image": SCRATCH / "image.png",
            "region": "0.25,0.25,0.5,0.5",
            "imgsz": IMGSZ,
            "classes": CLASSES,
            "score_min": SCORE_MIN,
        }
        values.update(overrides)
        return argparse.Namespace(**values)

    def test_a_region_that_is_not_four_numbers_is_refused(self):
        for text in ("1,2,3", "a,b,c,d", "0.1,0.1,0.1,0.1,0.1"):
            with self.subTest(region=text):
                with self.assertRaises(WORKER.WorkerError) as caught:
                    WORKER.parse_region(text)
                self.assertEqual(caught.exception.code, "AI_REGION_INVALID")

    def test_a_region_outside_the_image_is_refused(self):
        for text in ("-0.1,0.0,0.5,0.5", "0.8,0.0,0.5,0.5", "0.0,0.9,0.5,0.5", "0.1,0.1,0,0.5"):
            with self.subTest(region=text):
                with self.assertRaises(WORKER.WorkerError) as caught:
                    WORKER.parse_region(text)
                self.assertEqual(caught.exception.code, "AI_REGION_INVALID")

    def test_a_region_that_crops_to_nothing_is_refused(self):
        # A valid fraction can still be thinner than one pixel of a small image.
        with self.assertRaises(WORKER.WorkerError) as caught:
            WORKER.region_pixels([0.0, 0.0, 0.001, 0.001], 64, 48)
        self.assertEqual(caught.exception.code, "AI_REGION_INVALID")

    def test_the_region_pixels_are_the_ones_the_detector_cuts(self):
        # ``int`` truncation, exactly as ``rgbd._region_pixels`` does it.
        self.assertEqual(WORKER.region_pixels([0.0, 0.0, 1.0, 1.0], 64, 48), (0, 0, 64, 48))
        self.assertEqual(
            WORKER.region_pixels([0.25, 0.25, 0.5, 0.5], 64, 48), (16, 12, 48, 36)
        )

    def test_a_missing_image_is_reported(self):
        with self.assertRaises(WORKER.WorkerError) as caught:
            WORKER.run(self.arguments(image=SCRATCH / "nope.png"))
        self.assertEqual(caught.exception.code, "AI_IMAGE_UNREADABLE")

    def test_an_image_that_is_not_an_image_is_reported(self):
        broken = SCRATCH / "broken.png"
        broken.write_text("not a png", encoding="utf-8")
        with self.assertRaises(WORKER.WorkerError) as caught:
            WORKER.run(self.arguments(image=broken))
        self.assertEqual(caught.exception.code, "AI_IMAGE_UNREADABLE")

    def test_a_missing_model_is_reported(self):
        with self.assertRaises(WORKER.WorkerError) as caught:
            WORKER.run(self.arguments())
        self.assertEqual(caught.exception.code, "AI_MODEL_UNREADABLE")


class CameraRuntimeTests(unittest.TestCase):
    """The worker as the caller starts it, in the camera runtime."""

    def setUp(self):
        SCRATCH.mkdir(parents=True, exist_ok=True)
        self.addCleanup(shutil.rmtree, SCRATCH, ignore_errors=True)
        Image.new("RGB", (64, 48), "gray").save(SCRATCH / "image.png")

    def command(self, output, model=None, image=None):
        return [
            str(CAMERA_PYTHON),
            str(WORKER_PATH),
            "--model",
            str(model if model is not None else SCRATCH / "missing.onnx"),
            "--image",
            str(image if image is not None else SCRATCH / "image.png"),
            "--region",
            ",".join(str(value) for value in COMMAND_REGION),
            "--imgsz",
            str(IMGSZ),
            "--classes",
            str(CLASSES),
            "--output",
            str(output),
        ]

    def test_a_missing_model_leaves_a_failure_file_and_exit_code_zero(self):
        if not CAMERA_PYTHON.is_file():
            self.skipTest("the camera runtime is absent")
        output = SCRATCH / "result.json"
        finished = subprocess.run(self.command(output), capture_output=True, timeout=180)
        self.assertEqual(finished.returncode, 0, finished.stderr.decode(errors="replace"))
        value = json.loads(output.read_text(encoding="utf-8"))
        self.assertFalse(value["passed"])
        self.assertEqual(value["error"], "AI_MODEL_UNREADABLE")
        self.assertEqual(value["schema"], "AiVisionResult.v1")

    def test_the_worker_answers_with_the_full_image_pixels(self):
        if not CAMERA_PYTHON.is_file() or not MODEL.is_file():
            self.skipTest("the camera runtime or the exported model is absent")
        _, bundle, region = first_capture()
        output = SCRATCH / "capture.json"
        finished = subprocess.run(
            self.command(output, model=MODEL, image=bundle / "color.png"),
            capture_output=True,
            timeout=300,
            cwd=str(ROOT),
        )
        self.assertEqual(finished.returncode, 0, finished.stderr.decode(errors="replace"))
        value = json.loads(output.read_text(encoding="utf-8"))
        if not value["passed"] and value.get("error") == "AI_OUTPUT_UNEXPECTED":
            self.skipTest(f"{MODEL} is not an end-to-end export: {value.get('detail')}")
        self.assertTrue(value["passed"], value)
        # T-044: the worker crops the region grown by a margin, and says which
        # window it used.  The detections are full-image pixels inside it.
        x0, y0, x1, y1 = grown_pixels(bundle, COMMAND_REGION)
        self.assertEqual(value["crop_px"], [x0, y0, x1, y1])
        for detection in value["detections"]:
            self.assertGreater(detection["center_px"][0], x0 - 1)
            self.assertGreater(detection["center_px"][1], y0 - 1)
            self.assertLessEqual(detection["center_px"][0], x1)
            self.assertLessEqual(detection["center_px"][1], y1)


def first_capture():
    """The first exported capture with its detector region."""

    for folder in sorted(path for path in RECORDINGS.iterdir() if path.is_dir()):
        bundle = folder / f"{folder.name}.rgbd"
        if bundle.is_dir() and (folder / "cell_inspect_a.json").is_file():
            cell = json.loads((folder / "cell_inspect_a.json").read_text(encoding="utf-8"))
            return folder.name, bundle, cell["detection_region"]
    raise unittest.SkipTest("the exported captures are absent")


class ParityTests(unittest.TestCase):
    """The same image through this worker and through Ultralytics itself."""

    def setUp(self):
        SCRATCH.mkdir(parents=True, exist_ok=True)
        self.addCleanup(shutil.rmtree, SCRATCH, ignore_errors=True)

    def captures(self):
        found = []
        for folder in sorted(path for path in RECORDINGS.iterdir() if path.is_dir()):
            bundle = folder / f"{folder.name}.rgbd"
            if bundle.is_dir() and (folder / "cell_inspect_a.json").is_file():
                found.append(folder)
        if not found:
            self.skipTest("the exported captures are absent")
        return found

    def reference(self, jobs):
        """Ultralytics' own prediction for every crop, in crop pixels."""

        job_file = SCRATCH / "jobs.json"
        job_file.write_text(json.dumps(jobs), encoding="utf-8")
        environment = dict(os.environ)
        environment["YOLO_CONFIG_DIR"] = str(YOLO_CONFIG_DIR)
        finished = subprocess.run(
            [
                str(YOLO_PYTHON),
                "-c",
                REFERENCE_SCRIPT,
                str(MODEL),
                str(job_file),
                str(SCORE_MIN),
            ],
            capture_output=True,
            timeout=900,
            cwd=str(ROOT),
            env=environment,
        )
        self.assertEqual(finished.returncode, 0, finished.stderr.decode(errors="replace"))
        for line in finished.stdout.decode(errors="replace").splitlines():
            if line.startswith("REFERENCE_JSON "):
                return json.loads(line[len("REFERENCE_JSON ") :])
        self.fail("the reference run printed no result")

    def test_the_worker_matches_ultralytics_on_the_exported_captures(self):
        if not CAMERA_PYTHON.is_file() or not YOLO_PYTHON.is_file():
            self.skipTest("the camera or the training runtime is absent")
        if not MODEL.is_file():
            self.skipTest(f"the exported pretrained model {MODEL} is absent")
        jobs = []
        images = {}
        origins = {}
        for folder in self.captures():
            name = folder.name
            bundle = folder / f"{name}.rgbd"
            cell = json.loads((folder / "cell_inspect_a.json").read_text(encoding="utf-8"))
            region = cell["detection_region"]
            image = Image.open(bundle / "color.png").convert("RGB")
            # T-044: the worker crops the region grown by its margin, so the
            # reference has to predict on the same grown window.
            x0, y0, x1, y1 = grown_pixels(bundle, region)
            crop = SCRATCH / f"{name}.png"
            image.crop((x0, y0, x1, y1)).save(crop)
            jobs.append({"name": name, "crop": str(crop)})
            images[name] = (bundle / "color.png", region)
            origins[name] = (x0, y0)
        wanted = self.reference(jobs)
        compared = 0
        for job in jobs:
            name = job["name"]
            image, region = images[name]
            output = SCRATCH / f"{name}.json"
            finished = subprocess.run(
                [
                    str(CAMERA_PYTHON),
                    str(WORKER_PATH),
                    "--model",
                    str(MODEL),
                    "--image",
                    str(image),
                    "--region",
                    ",".join(str(value) for value in region),
                    "--imgsz",
                    str(IMGSZ),
                    "--classes",
                    str(CLASSES),
                    "--score-min",
                    str(SCORE_MIN),
                    "--output",
                    str(output),
                ],
                capture_output=True,
                timeout=600,
                cwd=str(ROOT),
            )
            self.assertEqual(finished.returncode, 0, finished.stderr.decode(errors="replace"))
            value = json.loads(output.read_text(encoding="utf-8"))
            if not value["passed"] and value["error"] == "AI_OUTPUT_UNEXPECTED":
                self.skipTest(f"{MODEL} is not an end-to-end export: {value.get('detail')}")
            self.assertTrue(value["passed"], f"{name}: {value}")
            x0, y0 = origins[name]
            observed = sorted(
                (
                    detection["center_px"][0] - x0,
                    detection["center_px"][1] - y0,
                    detection["size_px"][0],
                    detection["size_px"][1],
                    detection["angle_rad"],
                    detection["score"],
                    detection["class_index"],
                )
                for detection in value["detections"]
            )
            reference = sorted(
                (
                    detection["xywhr"][0],
                    detection["xywhr"][1],
                    detection["xywhr"][2],
                    detection["xywhr"][3],
                    detection["xywhr"][4],
                    detection["score"],
                    detection["class_index"],
                )
                for detection in wanted[name]
            )
            with self.subTest(capture=name):
                self.assertEqual(len(observed), len(reference))
                for ours, theirs in zip(observed, reference):
                    compared += 1
                    self.assertLess(
                        math.dist(ours[:2], theirs[:2]), 1.0, f"{name} centre {ours} {theirs}"
                    )
                    self.assertLess(
                        max(abs(ours[2] - theirs[2]), abs(ours[3] - theirs[3])),
                        1.0,
                        f"{name} size {ours} {theirs}",
                    )
                    difference = (ours[4] - theirs[4] + math.pi / 2) % math.pi - math.pi / 2
                    self.assertLess(
                        abs(math.degrees(difference)), 1.0, f"{name} angle {ours} {theirs}"
                    )
                    # The two runs read the same graph through different
                    # onnxruntime builds and the worker rounds its numbers, so
                    # the score is close rather than identical.
                    self.assertLess(abs(ours[5] - theirs[5]), 1e-3, f"{name} score")
                    self.assertEqual(ours[6], theirs[6], f"{name} class")
        self.assertGreater(compared, 0, "no capture produced a detection to compare")


if __name__ == "__main__":
    unittest.main()
