"""Check the preview the ChArUco worker reports for the calibration tab.

The worker runs in the camera interpreter, which is the only interpreter with
OpenCV; these tests are skipped when that interpreter's packages are missing.

Run with::

    .venv-camera\\Scripts\\python.exe -m unittest tests.test_charuco_preview
"""

import json
from pathlib import Path
import os
import shutil
import sys
import unittest
from unittest import mock

REPOSITORY_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPOSITORY_ROOT))

try:
    import cv2
    import numpy as np
except ImportError:  # pragma: no cover - depends on the interpreter
    cv2 = None
    np = None

from robot_planner import charuco_worker

SQUARES_X = 7
SQUARES_Y = 5
SQUARE_LENGTH_M = 0.03
MARKER_LENGTH_M = 0.022
DICTIONARY = "DICT_4X4_50"
_SCRATCH_COUNTER = 0


def make_scratch_directory(prefix):
    """Make a writable scratch folder; tempfile.mkdtemp inherits a denied ACL."""

    global _SCRATCH_COUNTER
    _SCRATCH_COUNTER += 1
    directory = REPOSITORY_ROOT / "tmp" / f"{prefix}{os.getpid()}-{_SCRATCH_COUNTER}"
    directory.mkdir(parents=True, exist_ok=False)
    return directory


@unittest.skipIf(cv2 is None, "OpenCV is not installed in this interpreter")
class CharucoPreviewTests(unittest.TestCase):
    def board_config(self, squares_x=SQUARES_X, squares_y=SQUARES_Y):
        return {
            "squares_x": squares_x,
            "squares_y": squares_y,
            "square_length_m": SQUARE_LENGTH_M,
            "marker_length_m": MARKER_LENGTH_M,
            "dictionary": DICTIONARY,
        }

    def bundle(self, root, image):
        """Store a capture the worker can read: one colour image and a report."""

        bundle = root / "bundle"
        bundle.mkdir()
        cv2.imwrite(str(bundle / "color.png"), image)
        height, width = image.shape[:2]
        (bundle / "report.json").write_text(
            json.dumps(
                {
                    "projection_intrinsic": {
                        "fx": 900.0,
                        "fy": 900.0,
                        "cx": width / 2,
                        "cy": height / 2,
                    },
                    "rgb_distortion": {"model": "OBCameraDistortionModel.NONE"},
                }
            ),
            encoding="utf-8",
        )
        return bundle

    def board_image(self, squares_x=SQUARES_X, squares_y=SQUARES_Y):
        """Render a printed board seen straight on, filling a 1280 x 720 frame."""

        dictionary = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, DICTIONARY))
        board = cv2.aruco.CharucoBoard(
            (squares_x, squares_y), SQUARE_LENGTH_M, MARKER_LENGTH_M, dictionary
        )
        rendered = board.generateImage((1280, 720))
        return cv2.cvtColor(rendered, cv2.COLOR_GRAY2BGR)

    def run_worker(self, bundle, board, output):
        """Run the worker's command line as ``camera.py`` starts it."""

        with mock.patch.object(
            sys,
            "argv",
            [
                "charuco_worker.py",
                "--bundle",
                str(bundle),
                "--board",
                json.dumps(board),
                "--output",
                str(output),
            ],
        ):
            charuco_worker.main()
        return json.loads(output.read_text(encoding="utf-8"))

    def setUp(self):
        self.root = make_scratch_directory("charuco-preview-")
        self.addCleanup(shutil.rmtree, self.root, ignore_errors=True)
        self.output = self.root / "result.json"

    def test_success_reports_a_corner_for_every_match_inside_the_image(self):
        image = self.board_image()
        result = self.run_worker(
            self.bundle(self.root, image), self.board_config(), self.output
        )

        self.assertTrue(result["passed"])
        self.assertEqual(result["image_size"], [1280, 720])
        self.assertEqual(result["marker_count"], 17)
        self.assertEqual(len(result["corners_px"]), result["corner_count"])
        self.assertGreater(result["corner_count"], 0)
        self.assertEqual(len(result["marker_corners_px"]), result["marker_count"])
        for marker in result["marker_corners_px"]:
            self.assertEqual(len(marker), 4)
        for x, y in result["corners_px"]:
            self.assertTrue(0 <= x < 1280, f"corner x {x} outside the image")
            self.assertTrue(0 <= y < 720, f"corner y {y} outside the image")

    def test_swapped_square_counts_are_reported_as_a_board_mismatch(self):
        image = self.board_image()
        result = self.run_worker(
            self.bundle(self.root, image),
            self.board_config(SQUARES_Y, SQUARES_X),
            self.output,
        )

        self.assertFalse(result["passed"])
        self.assertEqual(result["error"], "CHARUCO_BOARD_MISMATCH")
        self.assertGreater(result["marker_count"], 0)
        self.assertEqual(result["corners_px"], [])
        self.assertEqual(len(result["marker_corners_px"]), result["marker_count"])
        self.assertEqual(result["image_size"], [1280, 720])

    def test_blank_image_is_reported_as_no_markers(self):
        blank = np.full((720, 1280, 3), 255, dtype="uint8")
        result = self.run_worker(
            self.bundle(self.root, blank), self.board_config(), self.output
        )

        self.assertFalse(result["passed"])
        self.assertEqual(result["error"], "CHARUCO_NO_MARKERS")
        self.assertEqual(result["marker_count"], 0)
        self.assertEqual(result["marker_corners_px"], [])
        self.assertEqual(result["corners_px"], [])

    def test_rejected_board_configuration_is_reported_in_the_file(self):
        board = self.board_config()
        board["marker_length_m"] = SQUARE_LENGTH_M
        result = self.run_worker(
            self.bundle(self.root, self.board_image()), board, self.output
        )

        self.assertFalse(result["passed"])
        self.assertEqual(result["error"], "CHARUCO_BOARD_INVALID")


if __name__ == "__main__":
    unittest.main()
