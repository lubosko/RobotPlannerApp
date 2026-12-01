"""Lighting assessment on synthetic images and on a recorded RGB-D bundle."""

from pathlib import Path
import os
import shutil
import unittest

import numpy as np
from PIL import Image

from robot_planner.lighting import DEFAULT_TOLERANCE, LightingError, assess, compare

REPOSITORY_ROOT = Path(__file__).resolve().parent.parent
_SCRATCH_COUNTER = 0


def make_temporary_directory(prefix):
    """Make a writable scratch folder; tempfile.mkdtemp inherits a denied ACL."""

    global _SCRATCH_COUNTER
    _SCRATCH_COUNTER += 1
    directory = REPOSITORY_ROOT / "tmp" / f"{prefix}{os.getpid()}-{_SCRATCH_COUNTER}"
    directory.mkdir(parents=True, exist_ok=False)
    return directory


# recordings/ is untracked, so the recorded-bundle tests skip themselves when
# the folder is absent.
RECORDED_BUNDLE = (
    REPOSITORY_ROOT
    / "recordings"
    / "preview_debug"
    / "1825078ada6548fa8341a01b642bcdbe"
    / "1825078ada6548fa8341a01b642bcdbe.rgbd"
)
# The detection region recorded beside that bundle in cell_inspect_a.json.
RECORDED_REGION = [0.43, 0.5, 0.225, 0.44]


def write_bundle(directory, color, depth):
    """Write the minimum files assess() reads: color.png and depth_raw.npy."""

    bundle = Path(directory)
    Image.fromarray(np.asarray(color, dtype=np.uint8), mode="RGB").save(
        bundle / "color.png"
    )
    np.save(bundle / "depth_raw.npy", np.asarray(depth, dtype=np.uint16))
    return bundle


def solid(height, width, value):
    return np.full((height, width, 3), value, dtype=np.uint8)


class LightingAssessTests(unittest.TestCase):
    def setUp(self):
        self.directory = make_temporary_directory("lighting-test-")
        self.addCleanup(shutil.rmtree, self.directory, ignore_errors=True)

    def test_all_black_image(self):
        color = solid(10, 20, 0)

        result = assess(
            write_bundle(self.directory, color, np.full((10, 20), 1000, np.uint16))
        )

        self.assertEqual(result["width"], 20)
        self.assertEqual(result["height"], 10)
        self.assertEqual(result["region"], [0.0, 0.0, 1.0, 1.0])
        self.assertEqual(result["mean_luminance"], 0.0)
        self.assertEqual(result["median_luminance"], 0.0)
        self.assertEqual(result["overexposed_fraction"], 0.0)
        self.assertEqual(result["underexposed_fraction"], 1.0)
        self.assertEqual(result["contrast"], 0.0)
        self.assertEqual(result["depth_valid_fraction"], 1.0)

    def test_all_white_image(self):
        color = solid(10, 20, 255)

        result = assess(
            write_bundle(self.directory, color, np.full((10, 20), 1000, np.uint16))
        )

        self.assertEqual(result["mean_luminance"], 255.0)
        self.assertEqual(result["median_luminance"], 255.0)
        self.assertEqual(result["overexposed_fraction"], 1.0)
        self.assertEqual(result["underexposed_fraction"], 0.0)
        self.assertEqual(result["contrast"], 0.0)

    def test_half_black_half_white_image(self):
        color = solid(10, 20, 0)
        color[:, :10] = 255

        result = assess(
            write_bundle(self.directory, color, np.full((10, 20), 1000, np.uint16))
        )

        self.assertAlmostEqual(result["mean_luminance"], 127.5, places=4)
        self.assertAlmostEqual(result["median_luminance"], 127.5, places=4)
        self.assertAlmostEqual(result["overexposed_fraction"], 0.5, places=6)
        self.assertAlmostEqual(result["underexposed_fraction"], 0.5, places=6)
        # Both halves hold 100 pixels, so the 5th and 95th percentiles are the
        # pure black and pure white levels.
        self.assertAlmostEqual(result["contrast"], 255.0, places=4)

    def test_depth_valid_fraction_counts_zero_samples(self):
        depth = np.full((10, 20), 1000, dtype=np.uint16)
        depth[:5] = 0

        result = assess(write_bundle(self.directory, solid(10, 20, 128), depth))

        self.assertAlmostEqual(result["depth_valid_fraction"], 0.5, places=6)

    def test_region_limits_the_measurement(self):
        color = solid(10, 20, 0)
        color[:5] = 255

        bundle = write_bundle(
            self.directory, color, np.full((10, 20), 1000, np.uint16)
        )
        top = assess(bundle, [0.0, 0.0, 1.0, 0.5])
        bottom = assess(bundle, [0.0, 0.5, 1.0, 0.5])

        self.assertEqual(top["mean_luminance"], 255.0)
        self.assertEqual(top["region"], [0.0, 0.0, 1.0, 0.5])
        self.assertEqual(bottom["mean_luminance"], 0.0)

    def test_invalid_region_is_rejected(self):
        bundle = write_bundle(
            self.directory, solid(10, 20, 100), np.full((10, 20), 1000, np.uint16)
        )

        for region in ([0.5, 0.5, 0.6, 0.1], [0.0, 0.0, 0.0, 0.5], [0.0, 0.0, 1.0]):
            with self.assertRaisesRegex(LightingError, "LIGHTING_REGION_INVALID"):
                assess(bundle, region)

    def test_missing_files_are_reported_as_unreadable(self):
        empty = Path(self.directory)

        with self.assertRaisesRegex(LightingError, "LIGHTING_COLOR_UNREADABLE"):
            assess(empty)

        Image.fromarray(solid(10, 20, 10), mode="RGB").save(empty / "color.png")
        with self.assertRaisesRegex(LightingError, "LIGHTING_DEPTH_UNREADABLE"):
            assess(empty)

    def test_size_mismatch_is_rejected(self):
        color = solid(10, 20, 100)
        bundle = write_bundle(self.directory, color, np.full((8, 20), 1, np.uint16))

        with self.assertRaisesRegex(LightingError, "LIGHTING_SIZE_MISMATCH"):
            assess(bundle)


class LightingCompareTests(unittest.TestCase):
    REFERENCE = {
        "mean_luminance": 120.0,
        "median_luminance": 118.0,
        "overexposed_fraction": 0.01,
        "underexposed_fraction": 0.02,
        "contrast": 150.0,
        "depth_valid_fraction": 0.9,
    }

    def test_identical_results_pass(self):
        self.assertEqual(compare(self.REFERENCE, dict(self.REFERENCE)), {"ok": True, "failures": []})

    def test_deviation_inside_the_tolerance_passes(self):
        current = dict(self.REFERENCE, mean_luminance=120.0 + DEFAULT_TOLERANCE["mean_luminance"])

        self.assertTrue(compare(self.REFERENCE, current)["ok"])

    def test_deviation_outside_the_tolerance_names_the_measure(self):
        current = dict(self.REFERENCE, mean_luminance=200.0)

        result = compare(self.REFERENCE, current)

        self.assertFalse(result["ok"])
        self.assertEqual(len(result["failures"]), 1)
        failure = result["failures"][0]
        self.assertEqual(failure["measure"], "mean_luminance")
        self.assertEqual(failure["reference"], 120.0)
        self.assertEqual(failure["current"], 200.0)
        self.assertEqual(failure["allowed_deviation"], DEFAULT_TOLERANCE["mean_luminance"])

    def test_underexposed_fraction_uses_the_fraction_tolerance(self):
        current = dict(self.REFERENCE, underexposed_fraction=0.5)

        result = compare(self.REFERENCE, current)

        self.assertFalse(result["ok"])
        self.assertEqual(result["failures"][0]["measure"], "underexposed_fraction")
        self.assertEqual(
            result["failures"][0]["allowed_deviation"],
            DEFAULT_TOLERANCE["underexposed_fraction"],
        )

    def test_custom_tolerance_overrides_the_default(self):
        current = dict(self.REFERENCE, mean_luminance=170.0)

        self.assertTrue(compare(self.REFERENCE, current, {"mean_luminance": 60.0})["ok"])

    def test_measure_missing_from_either_side_is_skipped(self):
        reference = {"mean_luminance": 120.0}
        current = {"contrast": 10.0}

        self.assertEqual(compare(reference, current), {"ok": True, "failures": []})

    def test_unknown_tolerance_key_is_rejected(self):
        with self.assertRaisesRegex(LightingError, "LIGHTING_TOLERANCE_UNKNOWN"):
            compare(self.REFERENCE, dict(self.REFERENCE), {"sharpness": 1.0})


@unittest.skipUnless(RECORDED_BUNDLE.is_dir(), "Recorded RGB-D bundle is unavailable")
class RecordedBundleLightingTests(unittest.TestCase):
    def test_full_frame_assessment_and_self_comparison(self):
        result = assess(RECORDED_BUNDLE)

        self.assertEqual((result["width"], result["height"]), (1280, 720))
        self.assertEqual(result["region"], [0.0, 0.0, 1.0, 1.0])
        self.assertAlmostEqual(result["mean_luminance"], 116.321, places=3)
        self.assertAlmostEqual(result["median_luminance"], 113.0, places=3)
        self.assertAlmostEqual(result["contrast"], 165.608, places=3)
        self.assertAlmostEqual(result["depth_valid_fraction"], 0.918422, places=5)
        self.assertEqual(compare(result, result), {"ok": True, "failures": []})

    def test_recorded_region_is_brighter_than_the_whole_frame(self):
        full = assess(RECORDED_BUNDLE)
        region = assess(RECORDED_BUNDLE, RECORDED_REGION)

        self.assertEqual(region["region"], RECORDED_REGION)
        self.assertAlmostEqual(region["mean_luminance"], 175.0446, places=3)
        self.assertAlmostEqual(region["depth_valid_fraction"], 0.950455, places=5)
        self.assertGreater(region["mean_luminance"], full["mean_luminance"])

        result = compare(full, region)

        self.assertFalse(result["ok"])
        self.assertEqual(
            [failure["measure"] for failure in result["failures"]],
            ["mean_luminance", "median_luminance", "contrast"],
        )


if __name__ == "__main__":
    unittest.main()
