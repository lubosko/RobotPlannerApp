"""Synthetic symbols, independent affine placement and decoder failure paths."""

import math
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

try:
    import cv2
except ImportError:
    cv2 = None
try:
    import zxingcpp
except (ImportError, OSError):
    zxingcpp = None

if cv2 is not None:
    from robot_planner.vision_tools import barcode
    from robot_planner.vision_tools.children import run_children, validate_child_tools
    from robot_planner.vision_tools.common import VisionError


def symbol(format_name, text, module=3):
    """Make a unit-module symbol, then give every module a known pixel size."""
    raw = np.asarray(zxingcpp.write_barcode(getattr(zxingcpp.BarcodeFormat, format_name),
                                          text, quiet_zone=0)).copy()
    if format_name not in ("QRCode", "MicroQRCode", "DataMatrix") and raw.shape[0] < 20:
        raw = cv2.resize(raw, (raw.shape[1], 40), interpolation=cv2.INTER_NEAREST)
    return cv2.resize(raw, None, fx=module, fy=module, interpolation=cv2.INTER_NEAREST)


def place(image, code, center, degrees=0, scale=1):
    """Place code pixel centres using a transform independent of window sampling."""
    theta = math.radians(degrees)
    rotation = np.array([[math.cos(theta), -math.sin(theta)],
                         [math.sin(theta), math.cos(theta)]]) * scale
    translation = np.asarray(center) - rotation @ ((np.asarray(code.shape[::-1]) - 1) / 2)
    matrix = np.column_stack((rotation, translation))
    warped = cv2.warpAffine(code, matrix, image.shape[::-1], flags=cv2.INTER_LINEAR,
                            borderMode=cv2.BORDER_CONSTANT, borderValue=255)
    np.minimum(image, warped, out=image)
    return matrix


@unittest.skipIf(cv2 is None, "OpenCV is unavailable")
class BarcodeContractTests(unittest.TestCase):
    window = {"center_px": [100, 80], "size_px": [160, 100], "angle_rad": .2}

    def test_decoder_missing_is_a_child_result(self):
        tool = {"type": "barcode_1d", "name": "Label", "window": self.window,
                "parent_ref": None, "params": {"formats": ["code128"]}}
        image = np.full((160, 200, 3), 255, np.uint8)
        with patch.object(barcode.importlib, "import_module", side_effect=ImportError("missing decoder")):
            result = run_children(image, {"reader": True, "model_id": 1}, [tool])
        child = result["children"][0]
        self.assertFalse(child["found"])
        self.assertEqual(child["error"], "VISION_BARCODE_DECODER_MISSING")
        self.assertEqual(child["count"], 0)
        self.assertFalse(result["invalidated"])

    def test_validation_and_reader_parent_rules(self):
        tool = {"type": "barcode_2d", "name": "Code", "window": self.window,
                "parent_ref": None, "params": {"formats": ["qr"]}}
        validate_child_tools([tool], reader=True)
        for params in ({}, {"formats": []}, {"formats": "qr"}, {"formats": [None]},
                       {"formats": ["code128"]}, {"formats": ["qr"], "try_rotate": 1},
                       {"formats": ["qr"], "try_downscale": "true"}):
            with self.subTest(params=params), self.assertRaises(VisionError):
                validate_child_tools([{**tool, "params": params}], reader=True)
        with self.assertRaises(VisionError):
            validate_child_tools([tool])
        tool["parent_ref"] = {"center_px": [100, 80], "scale": 1}
        validate_child_tools([tool])

    def test_inverted_retry_upscale_pixel_centres_and_error_result(self):
        points = [[40, 30], [100, 30], [100, 70], [40, 70]]

        def code(valid=True, factor=1):
            position = SimpleNamespace(**{name: SimpleNamespace(x=(xy[0] + .5) * factor - .5,
                                                                 y=(xy[1] + .5) * factor - .5)
                                          for name, xy in zip(("top_left", "top_right", "bottom_right", "bottom_left"), points)})
            return SimpleNamespace(position=position, valid=valid, text="RP-0042",
                                   format=SimpleNamespace(name="QRCode"),
                                   error=None if valid else "Checksum error")

        calls = []

        def decode(pixels, **kwargs):
            calls.append((pixels.copy(), kwargs))
            return [code(factor=2)] if len(calls) == 4 else []

        fake = SimpleNamespace(BarcodeFormats=list, BarcodeFormat=SimpleNamespace(QRCode=1, MicroQRCode=2),
                               read_barcodes=decode)
        image = np.full((160, 200), 220, np.uint8)
        with patch.object(barcode.importlib, "import_module", return_value=fake):
            result = barcode.read_window(image, self.window, {"formats": ["qr"], "try_downscale": False}, "barcode_2d")
        self.assertTrue(result["found"])
        self.assertEqual(len(calls), 4)
        np.testing.assert_array_equal(calls[1][0], 255 - calls[0][0])
        self.assertEqual(calls[2][0].shape, (200, 320))
        self.assertEqual(calls[0][1], {"formats": [1, 2], "try_rotate": True, "try_downscale": False,
                                      "try_invert": False, "return_errors": True})
        theta = self.window["angle_rad"]
        rotation = np.array([[math.cos(theta), -math.sin(theta)], [math.sin(theta), math.cos(theta)]])
        expected = (np.asarray(points) - [79.5, 49.5]) @ rotation.T + [100, 80]
        np.testing.assert_allclose(result["corners_px"], expected, atol=1e-10)
        self.assertAlmostEqual(result["angle_rad"], theta)
        fake.read_barcodes = lambda *args, **kwargs: [code(valid=False)]
        with patch.object(barcode.importlib, "import_module", return_value=fake):
            result = barcode.read_window(image, self.window, {"formats": ["qr"]}, "barcode_2d")
        self.assertFalse(result["found"])
        self.assertEqual(result["error"], "Checksum error")
        self.assertEqual(result["count"], 0)
        self.assertIsNone(result["text"])


@unittest.skipIf(cv2 is None or zxingcpp is None, "OpenCV or zxingcpp is unavailable")
class BarcodeImageTests(unittest.TestCase):
    def read(self, code, formats, tool_type="barcode_2d", degrees=0, scale=1, window_angle=0,
             inverted=False, degrade=False):
        image = np.full((720, 1280), 255, np.uint8)
        matrix = place(image, code, [640, 360], degrees, scale)
        if degrade:
            image = cv2.GaussianBlur(image, (3, 3), .5)
            image = np.clip(image.astype(float) + np.random.default_rng(84).normal(0, 2, image.shape),
                            0, 255).astype(np.uint8)
        if inverted:
            image = 255 - image
        window = {"center_px": [640, 360], "size_px": [901, 651], "angle_rad": math.radians(window_angle)}
        return barcode.read_window(cv2.cvtColor(image, cv2.COLOR_GRAY2BGR), window,
                                   {"formats": formats}, tool_type), matrix

    def test_every_selected_format_and_module_size(self):
        cases = [("ITF", "12345678", "12345678", "itf"),
                 ("Code39", "RP42", "RP42", "code39"),
                 # zxing-cpp 3.1 reports Codabar with its start/stop characters and
                 # UPC-A/UPC-E as the 13-digit GTIN (orchestrator review of T-084).
                 ("Codabar", "A12345A", "A12345A", "codabar"),
                 ("EAN8", "96385074", "96385074", "ean_upc"),
                 ("EAN13", "5901234123457", "5901234123457", "ean_upc"),
                 ("UPCA", "012345678905", "0012345678905", "ean_upc"),
                 ("UPCE", "01234565", "0012345000065", "ean_upc"),
                 ("Code128", "RP-0042", "RP-0042", "code128"),
                 ("DataMatrix", "RP-0042", "RP-0042", "data_matrix"),
                 ("QRCode", "RP-0042", "RP-0042", "qr"),
                 ("MicroQRCode", "12345", "12345", "qr")]
        for format_name, text, expected, selected in cases:
            with self.subTest(format=format_name):
                kind = "barcode_2d" if selected in ("data_matrix", "qr") else "barcode_1d"
                result, _ = self.read(symbol(format_name, text), [selected], kind)
                self.assertTrue(result["found"], result)
                self.assertEqual(result["text"], expected)
                self.assertEqual(result["count"], 1)
                self.assertIsNone(result["error"])
                self.assertAlmostEqual(result["module_px"], 3, delta=.9)

    def test_rotations_scale_noise_and_image_corners(self):
        code = symbol("QRCode", "RP-0042", 4)
        height, width = code.shape
        for degrees in (0, 37, 90, 180):
            for scale in (.75, 1):
                with self.subTest(degrees=degrees, scale=scale):
                    result, matrix = self.read(code, ["qr"], degrees=degrees, scale=scale,
                                               window_angle=17, degrade=True)
                    self.assertTrue(result["found"], result)
                    self.assertEqual(result["text"], "RP-0042")
                    expected = np.array([[0, 0, 1], [width - 1, 0, 1], [width - 1, height - 1, 1],
                                         [0, height - 1, 1]]) @ matrix.T
                    actual = np.asarray(result["corners_px"])
                    # zxing-cpp places QR corners to about one module (4 px * scale).
                    self.assertLessEqual(np.max(np.min(np.linalg.norm(actual[:, None] - expected[None, :], axis=2), axis=1)),
                                         4 * scale + 1)
                    self.assertAlmostEqual(result["module_px"], 4 * scale, delta=1.2 * scale)
                    error = (result["angle_rad"] - math.radians(degrees) + math.pi) % (2 * math.pi) - math.pi
                    self.assertLess(abs(error), math.radians(3))

    def test_linear_rotations(self):
        code = symbol("Code128", "RP-0042", 3)
        for degrees in (0, 37, 90, 180):
            with self.subTest(degrees=degrees):
                result, _ = self.read(code, ["code128"], "barcode_1d", degrees=degrees, degrade=True)
                self.assertTrue(result["found"], result)
                self.assertEqual(result["text"], "RP-0042")
                self.assertAlmostEqual(result["module_px"], 3, delta=.9)

    def test_small_modules_and_inverted_codes(self):
        for name, selected, kind in (("QRCode", "qr", "barcode_2d"),
                                      ("DataMatrix", "data_matrix", "barcode_2d"),
                                      ("Code128", "code128", "barcode_1d")):
            for inverted in (False, True):
                with self.subTest(format=name, inverted=inverted):
                    # Data Matrix needs 2 px per module; QR and Code 128 still read at 1 px.
                    module = 2 if name == "DataMatrix" else 1
                    result, _ = self.read(symbol(name, "RP-0042", module), [selected], kind, inverted=inverted)
                    self.assertTrue(result["found"], result)
                    self.assertEqual(result["text"], "RP-0042")
                    self.assertAlmostEqual(result["module_px"], module, delta=.3 * module)

    def test_nearest_center_count_and_unselected_format(self):
        image = np.full((720, 1280), 255, np.uint8)
        place(image, symbol("QRCode", "NEAR"), [640, 360])
        place(image, symbol("QRCode", "FAR"), [950, 360])
        window = {"center_px": [600, 360], "size_px": [1000, 600]}
        result = barcode.read_window(image, window, {"formats": ["qr"]}, "barcode_2d")
        self.assertTrue(result["found"], result)
        self.assertEqual(result["text"], "NEAR")
        self.assertEqual(result["count"], 2)
        missing = barcode.read_window(image, window, {"formats": ["data_matrix"]}, "barcode_2d")
        self.assertFalse(missing["found"])
        self.assertEqual(missing["count"], 0)
        self.assertIsNone(missing["error"])


if __name__ == "__main__":
    unittest.main()
