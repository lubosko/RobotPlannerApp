"""Capture bundle contract v2 beside the v1 and older bundles (T-089).

The phase A5 readers must accept a v2 bundle before the first driver writes
one, and they must give every existing bundle exactly the result it has today.
The tests copy the recorded bundles into ``tmp`` and never modify them in
``recordings`` or ``artifacts``.

The v1 bundle is a real Orbbec capture (1280 x 720, ``uint16`` depth,
``projection_intrinsic`` present).  The older bundle (2026-09, 848 x 480 depth
next to a 1280 x 720 colour image, unaligned) has no ``projection_intrinsic``
and no ``rgb_distortion``.  Synthetic bundles cover the consistency checks.
"""

from __future__ import annotations

import json
import math
import os
import shutil
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from robot_planner.bundle import (
    load_depth,
    read_report,
    sanitize_depth,
    validate_bundle,
)
from robot_planner.charuco_worker import projection_distortion
from robot_planner.lens import distortion_from_report
from robot_planner.lighting import _load_depth, assess
from robot_planner.rgbd import RgbdError, _read_bundle, detect_parts, verify_new_object

REPOSITORY_ROOT = Path(__file__).resolve().parent.parent
V1_BUNDLE = (
    REPOSITORY_ROOT
    / "recordings"
    / "preview_debug"
    / "ed4807e278c441078bdf05adb9b52273"
    / "sample-cc3c22f0874d43cfa1c471944b441701.rgbd"
)
CELL_INSPECT = V1_BUNDLE.parent / "cell_inspect_a.json"
OLD_BUNDLE = (
    REPOSITORY_ROOT
    / "artifacts"
    / "out-evidence-archive"
    / "camera-api-validation"
    / "e332bea35e2244c7a255a82975b9bc15.rgbd"
)

_SCRATCH_COUNTER = 0


def make_temporary_directory(prefix):
    """Make a writable scratch folder; tempfile.mkdtemp inherits a denied ACL."""

    global _SCRATCH_COUNTER
    _SCRATCH_COUNTER += 1
    directory = REPOSITORY_ROOT / "tmp" / f"{prefix}{os.getpid()}-{_SCRATCH_COUNTER}"
    directory.mkdir(parents=True, exist_ok=False)
    return directory


def copy_bundle(source, target):
    """A private copy of a recorded bundle, so the fixture stays read-only."""

    shutil.copytree(source, target)
    return target


def rewrite_report(bundle, change):
    path = bundle / "report.json"
    report = json.loads(path.read_text(encoding="utf-8"))
    change(report)
    path.write_text(json.dumps(report, indent=2), encoding="utf-8")


def as_v2(dtype):
    """Turn a copied v1 report into what a v2 driver writes."""

    def change(report):
        report["contract"] = 2
        report["camera"] = {
            "vendor": "Orbbec",
            "model": "Gemini 335",
            "serial": "CP-TEST-089",
            "firmware": "1.4.60",
            "driver": "orbbec-gemini",
            "driver_version": "1.0.0",
        }
        report["depth"]["dtype"] = dtype
        report["depth"]["averaged_frames"] = report["depth"]["median_frames"]
        report["depth"]["averaging_min_samples"] = report["depth"]["median_min_samples"]
        report["rgb_distortion"]["model"] = "BROWN_CONRADY_K6"

    return change


def build_float32_twin(source, target, samples=4000):
    """The same capture with float32 millimetres and NaN in the depth holes."""

    shutil.copytree(source, target)
    depth = np.load(source / "depth_raw.npy", allow_pickle=False).astype(np.float32)
    holes = np.argwhere(depth == 0)
    if len(holes):
        rng = np.random.default_rng(89)
        picked = holes[
            rng.choice(len(holes), size=min(samples, len(holes)), replace=False)
        ]
        depth[picked[:, 0], picked[:, 1]] = np.nan
    np.save(target / "depth_raw.npy", depth)
    rewrite_report(target, as_v2("float32"))
    return target


@unittest.skipUnless(V1_BUNDLE.is_dir(), "Recorded v1 RGB-D bundle is unavailable")
class RecordedBundleTests(unittest.TestCase):
    """The real v1 capture beside its v2 copies."""

    @classmethod
    def setUpClass(cls):
        cls.directory = make_temporary_directory("bundle-v2-")
        cls.addClassCleanup(shutil.rmtree, cls.directory, ignore_errors=True)
        cls.v1 = copy_bundle(V1_BUNDLE, cls.directory / "v1.rgbd")
        cls.v2_uint16 = copy_bundle(cls.v1, cls.directory / "v2-uint16.rgbd")
        rewrite_report(cls.v2_uint16, as_v2("uint16"))
        cls.v2_float32 = build_float32_twin(cls.v1, cls.directory / "v2-float32.rgbd")

    def test_v1_bundle_keeps_the_pre_v2_result(self):
        raw, scale_mm, intrinsics = _read_bundle(self.v1)
        expected = np.load(self.v1 / "depth_raw.npy", allow_pickle=False)
        np.testing.assert_array_equal(raw, expected)
        self.assertEqual(raw.dtype, np.dtype(np.uint16))
        self.assertEqual(raw.shape, expected.shape)
        self.assertEqual(scale_mm, 1.0)
        projection = json.loads(
            (self.v1 / "report.json").read_text(encoding="utf-8")
        )["projection_intrinsic"]
        self.assertEqual(
            intrinsics,
            (projection["fx"], projection["fy"], projection["cx"], projection["cy"]),
        )

    def test_read_report_presents_v1_fields_under_v2_names(self):
        report = read_report(self.v1)

        self.assertEqual(report["contract"], 1)
        # The original fields stay.
        self.assertEqual(report["device"], "Orbbec Gemini 335")
        self.assertEqual(report["depth"]["median_frames"], 10)
        # And the v2 names are available.
        self.assertEqual(report["camera"]["model"], "Orbbec Gemini 335")
        self.assertEqual(report["camera"]["firmware"], "1.4.60")
        self.assertEqual(report["camera"]["connection"], "USB3.2")
        self.assertEqual(report["camera"]["sdk"], "2.1.2")
        self.assertEqual(report["depth"]["dtype"], "uint16")
        self.assertEqual(report["depth"]["averaged_frames"], 10)
        self.assertEqual(report["depth"]["averaging_min_samples"], 5)
        self.assertEqual(report["rgb_distortion"]["model"], "BROWN_CONRADY_K6")

    def test_v1_bundle_passes_the_consistency_checks(self):
        self.assertEqual(validate_bundle(self.v1), [])

    def test_v2_uint16_bundle_gives_the_v1_result(self):
        old_raw, old_scale, old_intrinsics = _read_bundle(self.v1)
        raw, scale_mm, intrinsics = _read_bundle(self.v2_uint16)

        np.testing.assert_array_equal(raw, old_raw)
        self.assertEqual(raw.dtype, old_raw.dtype)
        self.assertEqual(scale_mm, old_scale)
        self.assertEqual(intrinsics, old_intrinsics)
        self.assertEqual(validate_bundle(self.v2_uint16), [])

    def test_v2_float32_bundle_with_nan_gives_the_v1_result(self):
        stored = np.load(self.v2_float32 / "depth_raw.npy", allow_pickle=False)
        self.assertGreater(int(np.count_nonzero(np.isnan(stored))), 0)

        raw, scale_mm, _ = _read_bundle(self.v2_float32)
        self.assertEqual(raw.dtype, np.dtype(np.float32))
        self.assertFalse(bool(np.isnan(raw).any()))
        self.assertEqual(scale_mm, 1.0)
        expected = np.load(self.v1 / "depth_raw.npy", allow_pickle=False).astype(np.float32)
        np.testing.assert_array_equal(raw, expected)
        self.assertEqual(validate_bundle(self.v2_float32), [])

    def test_v2_float32_detection_matches_the_uint16_twin(self):
        metadata = json.loads(CELL_INSPECT.read_text(encoding="utf-8"))
        calibration = {"camera_to_base": metadata["camera_to_base"]}
        region = metadata["detection_region"]

        reference = detect_parts(self.v1, calibration, region)
        candidate = detect_parts(self.v2_float32, calibration, region)

        self.assertGreaterEqual(len(reference["candidates"]), 1)
        self.assertEqual(len(candidate["candidates"]), len(reference["candidates"]))
        for expected, actual in zip(reference["candidates"], candidate["candidates"]):
            self.assertEqual(actual["candidate_id"], expected["candidate_id"])
            self.assertLessEqual(
                math.dist(expected["centroid_px"], actual["centroid_px"]), 0.5
            )

    def test_all_nan_float32_depth_is_reported_as_empty(self):
        bundle = self.directory / "empty-float32.rgbd"
        bundle.mkdir()
        np.save(bundle / "depth_raw.npy", np.full((4, 4), np.nan, np.float32))
        (bundle / "report.json").write_text(
            json.dumps(
                {
                    "depth": {"scale_mm": 1.0},
                    "projection_intrinsic": {"fx": 1.0, "fy": 1.0, "cx": 1.0, "cy": 1.0},
                }
            ),
            encoding="utf-8",
        )
        with self.assertRaisesRegex(RgbdError, "RGBD_DEPTH_EMPTY"):
            _read_bundle(bundle)


@unittest.skipUnless(OLD_BUNDLE.is_dir(), "Archived 2026-09 RGB-D bundle is unavailable")
class OlderBundleTests(unittest.TestCase):
    """The 2026-09 bundle without ``projection_intrinsic`` and ``rgb_distortion``."""

    @classmethod
    def setUpClass(cls):
        cls.directory = make_temporary_directory("bundle-old-")
        cls.addClassCleanup(shutil.rmtree, cls.directory, ignore_errors=True)
        cls.bundle = copy_bundle(OLD_BUNDLE, cls.directory / "old.rgbd")

    def test_bundle_without_projection_intrinsic_still_reads(self):
        raw, scale_mm, intrinsics = _read_bundle(self.bundle)
        expected = np.load(self.bundle / "depth_raw.npy", allow_pickle=False)

        np.testing.assert_array_equal(raw, expected)
        self.assertEqual(raw.shape, (480, 848))
        self.assertEqual(scale_mm, 1.0)
        fallback = json.loads(
            (self.bundle / "report.json").read_text(encoding="utf-8")
        )["intrinsics"]["depth_intrinsic"]
        self.assertEqual(
            intrinsics,
            (fallback["fx"], fallback["fy"], fallback["cx"], fallback["cy"]),
        )

    def test_read_report_fills_the_missing_v2_fields(self):
        report = read_report(self.bundle)

        self.assertEqual(report["contract"], 1)
        self.assertEqual(report["projection_intrinsic"], report["intrinsics"]["depth_intrinsic"])
        self.assertEqual(report["rgb_distortion"]["model"], "NONE")
        self.assertEqual(report["depth"]["dtype"], "uint16")

    def test_unaligned_v1_bundle_is_checked_against_the_depth_intrinsics(self):
        # Contract section 2.5: the colour-to-depth size check does not apply
        # to the earliest unaligned bundles; the depth is checked against
        # ``intrinsics.depth_intrinsic`` instead.  The depth is 848 x 480 next
        # to a 1280 x 720 colour image, so a colour check would fail here.
        self.assertEqual(validate_bundle(self.bundle), [])


WIDTH, HEIGHT = 40, 20
FX = FY = 50.0
CX, CY = WIDTH / 2.0, HEIGHT / 2.0


def default_depth(dtype="uint16"):
    """A sloped plane with a depth hole, so every percentile is a real number."""

    ramp = 400.0 + np.arange(WIDTH, dtype=np.float32)[None, :] * 10.0
    depth = np.repeat(ramp, HEIGHT, axis=0)
    depth[: HEIGHT // 4, : WIDTH // 4] = 0
    if dtype == "float32":
        depth = depth.astype(np.float32)
        depth[: HEIGHT // 8, : WIDTH // 8] = np.nan
        return depth
    return depth.astype(np.uint16)


def build_report(depth, dtype, scale_mm):
    floating = np.issubdtype(depth.dtype, np.floating)
    valid = (np.isfinite(depth) & (depth > 0)) if floating else depth > 0
    values = depth[valid].astype(float)
    if not floating:
        values = values * scale_mm
    return {
        "contract": 2,
        "passed": True,
        "timestamp": "2026-11-24T10:15:00.000000+00:00",
        "camera": {
            "vendor": "Test",
            "model": "Synthetic",
            "serial": "CP-TEST-089",
            "driver": "test-driver",
            "driver_version": "1.0.0",
        },
        "aligned": True,
        "color": {"width": WIDTH, "height": HEIGHT, "format": "PNG"},
        "depth": {
            "width": WIDTH,
            "height": HEIGHT,
            "dtype": dtype,
            "scale_mm": scale_mm,
            "averaged_frames": 1,
            "averaging_min_samples": 1,
            "valid_fraction": float(np.mean(valid)),
            "p05_mm": float(np.percentile(values, 5)),
            "median_mm": float(np.median(values)),
            "p95_mm": float(np.percentile(values, 95)),
        },
        "projection_intrinsic": {
            "width": WIDTH,
            "height": HEIGHT,
            "fx": FX,
            "fy": FY,
            "cx": CX,
            "cy": CY,
        },
        "rgb_distortion": {
            "model": "BROWN_CONRADY_K6",
            "k1": 0.01,
            "k2": -0.02,
            "k3": 0.0,
            "k4": 0.0,
            "k5": 0.0,
            "k6": 0.0,
            "p1": 0.001,
            "p2": -0.001,
        },
        "camera_settings": {"requested": {}, "applied": {}, "ranges": {}, "unsupported": []},
    }


def write_bundle(directory, depth=None, dtype="uint16", scale_mm=1.0):
    directory.mkdir(parents=True, exist_ok=True)
    if depth is None:
        depth = default_depth(dtype)
    Image.fromarray(np.full((HEIGHT, WIDTH, 3), 128, np.uint8), mode="RGB").save(
        directory / "color.png"
    )
    np.save(directory / "depth_raw.npy", depth)
    (directory / "report.json").write_text(
        json.dumps(build_report(depth, dtype, scale_mm), indent=2), encoding="utf-8"
    )
    return directory


def problem_codes(problems):
    return [problem["code"] for problem in problems]


class SyntheticBundleTests(unittest.TestCase):
    def setUp(self):
        self.directory = make_temporary_directory("bundle-synthetic-")
        self.addCleanup(shutil.rmtree, self.directory, ignore_errors=True)

    def bundle(self, **kwargs):
        return write_bundle(self.directory / "bundle.rgbd", **kwargs)

    def mutate(self, bundle, change):
        rewrite_report(bundle, change)


class ValidateBundleTests(SyntheticBundleTests):
    def test_a_consistent_uint16_v2_bundle_is_valid(self):
        self.assertEqual(validate_bundle(self.bundle()), [])

    def test_a_consistent_float32_v2_bundle_with_nan_is_valid(self):
        bundle = self.bundle(depth=default_depth("float32"), dtype="float32")

        self.assertEqual(validate_bundle(bundle), [])

    def test_size_mismatch_is_reported(self):
        bundle = self.bundle()
        self.mutate(
            bundle,
            lambda report: report["projection_intrinsic"].__setitem__("width", WIDTH + 1),
        )

        self.assertEqual(problem_codes(validate_bundle(bundle)), ["BUNDLE_SIZE_MISMATCH"])

    def test_declared_dtype_mismatch_is_reported(self):
        bundle = self.bundle()
        self.mutate(bundle, lambda report: report["depth"].__setitem__("dtype", "float32"))

        self.assertEqual(problem_codes(validate_bundle(bundle)), ["BUNDLE_DEPTH_DTYPE"])

    def test_empty_depth_is_reported(self):
        bundle = self.bundle()
        np.save(bundle / "depth_raw.npy", np.zeros((HEIGHT, WIDTH), np.uint16))

        self.assertEqual(problem_codes(validate_bundle(bundle)), ["BUNDLE_DEPTH_EMPTY"])

    def test_statistics_mismatch_is_reported(self):
        bundle = self.bundle()
        self.mutate(
            bundle,
            lambda report: report["depth"].__setitem__(
                "median_mm", report["depth"]["median_mm"] + 5.0
            ),
        )

        self.assertEqual(problem_codes(validate_bundle(bundle)), ["BUNDLE_STATS_MISMATCH"])

    def test_principal_point_outside_the_image_is_reported(self):
        bundle = self.bundle()
        self.mutate(
            bundle,
            lambda report: report["projection_intrinsic"].__setitem__("cx", WIDTH + 1.0),
        )

        self.assertEqual(problem_codes(validate_bundle(bundle)), ["BUNDLE_INTRINSICS_INVALID"])

    def test_non_positive_focal_length_is_reported(self):
        bundle = self.bundle()
        self.mutate(
            bundle,
            lambda report: report["projection_intrinsic"].__setitem__("fx", 0.0),
        )

        self.assertEqual(problem_codes(validate_bundle(bundle)), ["BUNDLE_INTRINSICS_INVALID"])

    def test_non_finite_distortion_coefficient_is_reported(self):
        bundle = self.bundle()
        self.mutate(bundle, lambda report: report["rgb_distortion"].__setitem__("k1", math.nan))

        self.assertEqual(problem_codes(validate_bundle(bundle)), ["BUNDLE_DISTORTION_INVALID"])

    def test_negative_float_depth_value_is_reported(self):
        depth = default_depth("float32")
        depth[0, -1] = -1.0
        bundle = self.bundle(depth=depth, dtype="float32")

        self.assertEqual(problem_codes(validate_bundle(bundle)), ["BUNDLE_DEPTH_VALUES"])

    def test_float32_scale_other_than_one_is_reported(self):
        bundle = self.bundle(
            depth=default_depth("float32"), dtype="float32", scale_mm=2.0
        )

        self.assertEqual(problem_codes(validate_bundle(bundle)), ["BUNDLE_DEPTH_SCALE"])

    def test_failed_capture_is_reported(self):
        bundle = self.bundle()
        self.mutate(bundle, lambda report: report.__setitem__("passed", False))

        self.assertEqual(problem_codes(validate_bundle(bundle)), ["BUNDLE_NOT_PASSED"])

    def test_missing_color_image_is_reported(self):
        bundle = self.bundle()
        (bundle / "color.png").unlink()

        self.assertEqual(problem_codes(validate_bundle(bundle)), ["BUNDLE_COLOR_INVALID"])

    def test_missing_report_is_reported(self):
        bundle = self.bundle()
        (bundle / "report.json").unlink()

        self.assertEqual(problem_codes(validate_bundle(bundle)), ["BUNDLE_REPORT_INVALID"])

    def unaligned_bundle(self):
        """A 2026-09-style bundle that also carries ``projection_intrinsic``.

        The colour image is 40 x 20 while the depth is 20 x 10 with its own
        ``intrinsics.depth_intrinsic``; the report has no ``contract``, so it
        is a v1 bundle (contract section 2.5).
        """

        depth = default_depth()[: HEIGHT // 2, : WIDTH // 2]
        bundle = self.bundle(depth=depth)

        def change(report):
            report.pop("contract")
            report["aligned"] = False
            report["intrinsics"] = {
                "depth_intrinsic": {
                    "width": WIDTH // 2,
                    "height": HEIGHT // 2,
                    "fx": 25.0,
                    "fy": 25.0,
                    "cx": WIDTH / 4.0,
                    "cy": HEIGHT / 4.0,
                }
            }

        self.mutate(bundle, change)
        return bundle

    def test_unaligned_v1_bundle_with_projection_intrinsic_is_valid(self):
        # Contract 2.5 (2026-11-24): the colour-to-depth size check depends
        # only on ``aligned: false``, whether or not the report also has
        # ``projection_intrinsic``.  Before T-092 the exception needed the
        # field to be absent, so this bundle failed with BUNDLE_SIZE_MISMATCH.
        self.assertEqual(validate_bundle(self.unaligned_bundle()), [])

    def test_unaligned_bundle_depth_is_checked_against_its_depth_intrinsics(self):
        bundle = self.unaligned_bundle()
        self.mutate(
            bundle,
            lambda report: report["intrinsics"]["depth_intrinsic"].__setitem__(
                "width", WIDTH // 2 + 1
            ),
        )

        self.assertEqual(problem_codes(validate_bundle(bundle)), ["BUNDLE_SIZE_MISMATCH"])


class LoadDepthTests(SyntheticBundleTests):
    def test_uint16_depth_is_returned_unchanged(self):
        bundle = self.bundle()
        stored = np.load(bundle / "depth_raw.npy", allow_pickle=False)

        depth, scale_mm = load_depth(bundle, read_report(bundle))

        np.testing.assert_array_equal(depth, stored)
        self.assertEqual(depth.dtype, np.dtype(np.uint16))
        self.assertEqual(scale_mm, 1.0)

    def test_float32_holes_and_infinities_become_zero(self):
        bundle = self.directory / "raw-float32.rgbd"
        bundle.mkdir()
        np.save(
            bundle / "depth_raw.npy",
            np.array([[np.nan, -5.0, 0.0, np.inf, 1234.5]], dtype=np.float32),
        )

        depth, scale_mm = load_depth(bundle, {"depth": {"scale_mm": 1.0}})

        self.assertEqual(depth.dtype, np.dtype(np.float32))
        np.testing.assert_array_equal(
            depth, np.array([[0.0, 0.0, 0.0, 0.0, 1234.5]], dtype=np.float32)
        )
        self.assertEqual(scale_mm, 1.0)

    def test_sanitize_leaves_integer_depth_alone(self):
        depth = np.array([[0, 10]], dtype=np.uint16)

        self.assertIs(sanitize_depth(depth), depth)


class ReadBundleErrorTests(SyntheticBundleTests):
    """The five error codes of ``_read_bundle`` keep their meaning."""

    def test_missing_report_is_a_bundle_error(self):
        bundle = self.bundle()
        (bundle / "report.json").unlink()

        with self.assertRaisesRegex(RgbdError, "RGBD_BUNDLE_INVALID"):
            _read_bundle(bundle)

    def test_missing_depth_scale_is_reported(self):
        bundle = self.bundle()
        self.mutate(bundle, lambda report: report["depth"].pop("scale_mm"))

        with self.assertRaisesRegex(RgbdError, "RGBD_DEPTH_SCALE_INVALID"):
            _read_bundle(bundle)

    def test_missing_intrinsics_are_reported(self):
        bundle = self.bundle()
        self.mutate(bundle, lambda report: report.pop("projection_intrinsic"))

        with self.assertRaisesRegex(RgbdError, "RGBD_INTRINSICS_MISSING"):
            _read_bundle(bundle)

    def test_non_positive_focal_length_is_reported(self):
        bundle = self.bundle()
        self.mutate(
            bundle,
            lambda report: report["projection_intrinsic"].__setitem__("fx", 0.0),
        )

        with self.assertRaisesRegex(RgbdError, "RGBD_INTRINSICS_INVALID"):
            _read_bundle(bundle)


class VerifyNewObjectDepthTests(SyntheticBundleTests):
    """``verify_new_object`` reads depth through ``bundle.py`` (T-092).

    A ``float32`` depth map with NaN must give the same answer as its ``uint16``
    twin: NaN is "no measurement", exactly like 0 in the integer map.
    """

    def write_pair(self, dtype, moved):
        before = np.full((HEIGHT, WIDTH), 1000.0, dtype=np.float32)
        after = before.copy()
        if moved:
            # Closer to the camera by 20 mm over a 10 x 20 pixel block.
            after[4:14, 8:28] -= 20.0
        # The same one-pixel hole in both views, so both formats see the same
        # valid pixels: 0 in uint16 and NaN in float32 are "no measurement".
        before[0, 0] = np.nan
        after[0, 0] = np.nan
        if dtype == "uint16":
            before = np.nan_to_num(before, nan=0.0).astype(np.uint16)
            after = np.nan_to_num(after, nan=0.0).astype(np.uint16)
        first = write_bundle(
            self.directory / f"before-{dtype}-{moved}.rgbd", depth=before, dtype=dtype
        )
        second = write_bundle(
            self.directory / f"after-{dtype}-{moved}.rgbd", depth=after, dtype=dtype
        )
        return first, second

    def test_float32_depth_gives_the_uint16_result(self):
        for moved in (False, True):
            with self.subTest(moved=moved):
                reference = verify_new_object(
                    *self.write_pair("uint16", moved), [0, 0, 1, 1], minimum_pixels=50
                )
                candidate = verify_new_object(
                    *self.write_pair("float32", moved), [0, 0, 1, 1], minimum_pixels=50
                )

                self.assertEqual(candidate, reference)
                self.assertEqual(candidate["verified"], moved)
                self.assertEqual(candidate["new_object_pixels"], 200 if moved else 0)


class Float32LightingTests(unittest.TestCase):
    def setUp(self):
        self.directory = make_temporary_directory("bundle-lighting-")
        self.addCleanup(shutil.rmtree, self.directory, ignore_errors=True)

    def test_nan_depth_counts_as_invalid(self):
        bundle = self.directory / "float32.rgbd"
        bundle.mkdir()
        Image.fromarray(np.full((HEIGHT, WIDTH, 3), 100, np.uint8), mode="RGB").save(
            bundle / "color.png"
        )
        depth = np.full((HEIGHT, WIDTH), 1000.0, dtype=np.float32)
        depth[:, : WIDTH // 2] = np.nan
        np.save(bundle / "depth_raw.npy", depth)

        loaded = _load_depth(bundle)
        self.assertEqual(loaded.dtype, np.dtype(np.float32))
        self.assertTrue(bool(np.isfinite(loaded).all()))

        result = assess(bundle)
        self.assertAlmostEqual(result["depth_valid_fraction"], 0.5, places=6)


class LensModelTests(unittest.TestCase):
    def test_v2_brown_conrady_k6_may_omit_zero_coefficients(self):
        coefficients, source = projection_distortion(
            {
                "rgb_distortion": {
                    "model": "BROWN_CONRADY_K6",
                    "k1": 1.0,
                    "k2": 2.0,
                    "k3": 3.0,
                    "p1": 7.0,
                    "p2": 8.0,
                }
            }
        )

        self.assertEqual(coefficients, [1.0, 2.0, 7.0, 8.0, 3.0, 0.0, 0.0, 0.0])
        self.assertEqual(source, "sdk_rgb")

    def test_lens_reader_accepts_the_v2_model_names(self):
        self.assertIsNone(distortion_from_report({"rgb_distortion": {"model": "NONE"}}))
        self.assertEqual(
            distortion_from_report({"rgb_distortion": {"model": "BROWN_CONRADY_K6"}}),
            {
                "k1": 0.0,
                "k2": 0.0,
                "k3": 0.0,
                "k4": 0.0,
                "k5": 0.0,
                "k6": 0.0,
                "p1": 0.0,
                "p2": 0.0,
            },
        )


if __name__ == "__main__":
    unittest.main()
