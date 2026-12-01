# SPDX-License-Identifier: Apache-2.0
from copy import deepcopy
import json
from pathlib import Path
import unittest
from unittest.mock import patch
import struct
import zlib

import numpy as np

from rp_driver_kit import DriverError, depth_statistics, validate_bundle, write_bundle
from rp_driver_kit.bundle import depth_preview
from rp_driver_kit.png import read_png, write_png, _chunk, SIGNATURE
from rp_driver_kit._workspace import TemporaryWorkspace
from tests.assertions import assert_array_equal


class BundleTests(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryWorkspace(parent=Path(__file__).parent)
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.color = np.arange(36, dtype=np.uint8).reshape(3, 4, 3)
        self.depth = np.array([[0, 1, 2, 3], [4, 5, 6, 7], [8, 9, 10, 11]], np.uint16)
        self.metadata = {"projection_intrinsic": {"width": 4, "height": 3, "fx": 4, "fy": 4, "cx": 1.5, "cy": 1},
                         "rgb_distortion": {"model": "NONE"},
                         "camera": {"vendor": "Tests", "model": "Synthetic", "serial": "1", "driver": "synthetic-camera", "driver_version": "0.1.0"},
                         "camera_settings": {"requested": {}, "applied": {}, "ranges": {}, "unsupported": []}}

    def write(self, name="bundle.rgbd", depth=None, **metadata):
        return write_bundle(self.root / name, self.color, self.depth if depth is None else depth, **(self.metadata | metadata))

    def test_roundtrip_both_depth_types_and_exact_statistics(self):
        for dtype in (np.uint16, np.float32):
            depth = self.depth.astype(dtype)
            if dtype == np.float32:
                depth[0, 0] = np.nan
            report_path = self.write(dtype.__name__, depth, scale_mm=0.5 if dtype == np.uint16 else 1.0)
            report = validate_bundle(Path(report_path).parent)
            saved = np.load(Path(report_path).parent / "depth_raw.npy", allow_pickle=False)
            self.assertEqual({k: report["depth"][k] for k in depth_statistics(saved, report["depth"]["scale_mm"])}, depth_statistics(saved, report["depth"]["scale_mm"]))
            assert_array_equal(read_png(Path(report_path).parent / "color.png"), self.color)
            assert_array_equal(read_png(Path(report_path).parent / "depth_preview.png")[0, 0], [0, 0, 0])

    def test_reject_inputs_before_creating_folder(self):
        changes = [{"scale_mm": 0}, {"scale_mm": float("nan")}, {"rgb_distortion": {"model": "NONE", "k1": float("inf")}},
                   {"camera": {}}, {"timestamp": "2026-01-01T00:00:00"}, {"camera_settings": {}},
                   {"averaged_frames": 2, "averaging_min_samples": 3}]
        for change in changes:
            with self.subTest(change=change), self.assertRaises(DriverError):
                self.write(**change)
            self.assertFalse((self.root / "bundle.rgbd").exists())
        for depth in (np.zeros((3, 4), np.uint16), self.depth.astype(np.float64), np.ones((1, 1), np.uint16),
                      np.full((3, 4), -1, np.float32), np.full((3, 4), np.inf, np.float32)):
            with self.assertRaises(DriverError):
                self.write(depth=depth)
            self.assertFalse((self.root / "bundle.rgbd").exists())

    def test_output_guard_and_partial_cleanup(self):
        with self.assertRaises(DriverError) as error:
            write_bundle(self.root, self.color, self.depth, **self.metadata)
        self.assertEqual(error.exception.code, "OUTPUT_INVALID")
        with self.assertRaises(DriverError):
            self.write("missing/bundle.rgbd")
        original = write_png
        calls = []

        def failing_write(path, image):
            calls.append(Path(path).name)
            self.assertFalse((Path(path).parent / "report.json").exists())
            if len(calls) == 2:
                raise OSError("Synthetic disk failure")
            original(path, image)

        with patch("rp_driver_kit.bundle.write_png", side_effect=failing_write), self.assertRaises(OSError):
            self.write()
        self.assertFalse((self.root / "bundle.rgbd").exists())
        self.assertEqual(calls, ["color.png", "depth_preview.png"])

    def test_validator_detects_inconsistencies(self):
        report_path = Path(self.write())
        original = json.loads(report_path.read_text())
        changes = [("depth", "dtype", "float32"), ("depth", "valid_fraction", 0.1), ("depth", "p05_mm", 100),
                   ("projection_intrinsic", "cx", 4), ("projection_intrinsic", "fx", 0),
                   ("rgb_distortion", "k1", float("nan")), ("color", "width", 9)]
        for section, key, value in changes:
            report = deepcopy(original)
            report[section][key] = value
            report_path.write_text(json.dumps(report))
            with self.subTest(key=key), self.assertRaises(ValueError):
                validate_bundle(report_path.parent)
        report_path.write_text(json.dumps(original | {"passed": False}))
        with self.assertRaises(ValueError):
            validate_bundle(report_path.parent)
        report_path.write_text(json.dumps(original))
        (report_path.parent / "depth_raw.npy").write_bytes(b"not an array")
        with self.assertRaises(ValueError):
            validate_bundle(report_path.parent)

    def test_early_v1_fallback_and_legacy_alignment_preserved(self):
        path = Path(self.write())
        report = json.loads(path.read_text())
        report.pop("contract")
        report.pop("camera")
        report["device"] = "Legacy camera"
        report["firmware"] = "legacy"
        report["intrinsics"] = {"depth_intrinsic": report.pop("projection_intrinsic")}
        report.pop("rgb_distortion")
        report["aligned"] = False
        report["depth"].pop("dtype")
        report["depth"]["median_frames"] = 10
        report["depth"]["median_min_samples"] = 5
        path.write_text(json.dumps(report))
        normalized = validate_bundle(path.parent)
        self.assertEqual(normalized["contract"], 1)
        self.assertFalse(normalized["aligned"])
        self.assertIsNone(normalized["camera"]["serial"])
        self.assertEqual(normalized["depth"]["averaging_min_samples"], 5)
        self.assertEqual(normalized["rgb_distortion"], {"model": "NONE"})

    def test_real_v1_reference(self):
        reference = Path(__file__).resolve().parents[2] / "recordings/preview_debug/ed4807e278c441078bdf05adb9b52273/sample-cc3c22f0874d43cfa1c471944b441701.rgbd"
        if not reference.exists():
            self.skipTest("Repository v1 fixture is not part of the standalone package")
        before = (reference / "report.json").read_bytes()
        report = validate_bundle(reference)
        self.assertEqual(report["depth"]["dtype"], "uint16")
        self.assertEqual(report["depth"]["averaging_min_samples"], 5)
        self.assertEqual(report["projection_intrinsic"]["width"], 1280)
        self.assertEqual(report["rgb_distortion"]["model"], "BROWN_CONRADY_K6")
        self.assertEqual((reference / "report.json").read_bytes(), before)

    def test_png_rgb_grey_roundtrip_and_corruption(self):
        for image in (self.color, self.color[:, :, 0]):
            write_png(self.root / "image.png", image)
            assert_array_equal(read_png(self.root / "image.png"), image)
        path = self.root / "image.png"
        data = bytearray(path.read_bytes())
        data[-5] ^= 1
        path.write_bytes(data)
        with self.assertRaises(ValueError):
            read_png(path)

    def test_png_all_filters(self):
        # Encode two RGB rows independently of the reader.
        image = self.color[:2]
        for mode in range(5):
            raw = bytearray()
            for y, row in enumerate(image.reshape(2, -1)):
                raw.append(mode)
                for x, value in enumerate(row):
                    left = int(row[x - 3]) if x >= 3 else 0
                    up = int(image.reshape(2, -1)[y - 1, x]) if y else 0
                    corner = int(image.reshape(2, -1)[y - 1, x - 3]) if y and x >= 3 else 0
                    p = left + up - corner
                    distances = [abs(p - left), abs(p - up), abs(p - corner)]
                    predictor = [0, left, up, (left + up) // 2, (left, up, corner)[distances.index(min(distances))]][mode]
                    raw.append((int(value) - predictor) & 255)
            path = self.root / "filtered.png"
            path.write_bytes(SIGNATURE + _chunk(b"IHDR", struct.pack(">IIBBBBB", 4, 2, 8, 2, 0, 0, 0)) + _chunk(b"IDAT", zlib.compress(raw)) + _chunk(b"IEND", b""))
            assert_array_equal(read_png(path), image)

    def test_turbo_clamps_and_invalid_pixels_are_black(self):
        image = depth_preview(np.array([[0, np.nan, 3000, 5000]], np.float32))
        assert_array_equal(image[0, :2], 0)
        assert_array_equal(image[0, 2], image[0, 3])
