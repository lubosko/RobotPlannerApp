"""Check the FANUC dot grid worker against a rendered grid with a known pose.

The worker runs in the camera interpreter, the only one with OpenCV, so these
tests skip cleanly when that interpreter's package is missing.

Run with::

    .venv-camera\\Scripts\\python.exe -m unittest tests.test_dot_grid_worker -v
"""

import json
import math
import os
import shutil
import sys
import unittest
from pathlib import Path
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

WIDTH = 1280
HEIGHT = 720
FX = 900.0
FY = 900.0
CX = 640.0
CY = 360.0
ROWS = 7
COLS = 7
PITCH = 0.015
SMALL_DOT_RADIUS_M = 0.0032
LARGE_DOT_RADIUS_M = 0.0046
GRID = {"rows": ROWS, "cols": COLS, "pitch_m": PITCH, "layout": "fanuc"}
_SCRATCH_COUNTER = 0


def make_scratch_directory(prefix):
    """Make a writable scratch folder; tempfile.mkdtemp inherits a denied ACL."""

    global _SCRATCH_COUNTER
    _SCRATCH_COUNTER += 1
    directory = REPOSITORY_ROOT / "tmp" / f"{prefix}{os.getpid()}-{_SCRATCH_COUNTER}"
    directory.mkdir(parents=True, exist_ok=False)
    return directory


def grid_object_points(rows=ROWS, cols=COLS, pitch=PITCH):
    """Target-frame dot centres, origin on the centre dot, +X and +Y in the grid."""

    centre_i, centre_j = cols // 2, rows // 2
    return np.array(
        [
            [(i - centre_i) * pitch, (j - centre_j) * pitch, 0.0]
            for j in range(rows)
            for i in range(cols)
        ],
        dtype=np.float64,
    )


def large_dot_indices(rows=ROWS, cols=COLS):
    centre_i, centre_j = cols // 2, rows // 2
    return {
        centre_j * cols + centre_i,
        centre_j * cols + centre_i + 1,
        centre_j * cols + centre_i + 2,
        (centre_j + 1) * cols + centre_i,
    }


def rotation(rvec):
    return cv2.Rodrigues(rvec)[0]


def draw_dot(image, u, v, radius, colour):
    """Anti-aliased filled disc at a sub-pixel centre, drawn with coverage.

    OpenCV's ``circle`` rasterises on integer pixel centres and a resize would
    bias the centroid by a fraction of a pixel, so the test draws the dots
    itself with a one-pixel coverage ramp.  The centre then stays within a
    hundredth of a pixel of the true projection.
    """

    x0 = max(0, int(math.floor(u - radius - 1.0)))
    x1 = min(WIDTH, int(math.ceil(u + radius + 1.0)))
    y0 = max(0, int(math.floor(v - radius - 1.0)))
    y1 = min(HEIGHT, int(math.ceil(v + radius + 1.0)))
    if x1 <= x0 or y1 <= y0:
        return
    ys, xs = np.mgrid[y0:y1, x0:x1]
    distance = np.hypot(xs - u, ys - v)
    coverage = np.clip(radius + 0.5 - distance, 0.0, 1.0)[..., None]
    patch = image[y0:y1, x0:x1]
    image[y0:y1, x0:x1] = patch * (1.0 - coverage) + np.asarray(
        colour, dtype=float
    ) * coverage


def render_grid(
    rvec,
    tvec,
    hidden=(),
    hide_left_columns=False,
    all_small=False,
    draw_line=False,
    draw_squares=False,
    background=180,
):
    """Render the grid as the camera would see it, with sub-pixel dot centres."""

    image = np.full((HEIGHT, WIDTH, 3), float(background), dtype=np.float64)
    camera_matrix = np.array(
        [
            [FX, 0.0, CX],
            [0.0, FY, CY],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    points = grid_object_points()
    projected, _ = cv2.projectPoints(points, rvec, tvec, camera_matrix, None)
    projected = projected.reshape(-1, 2)
    transform = rotation(rvec)
    camera_points = (transform @ points.T).T + np.asarray(tvec, dtype=float).reshape(1, 3)
    large = large_dot_indices()
    for index, (u, v) in enumerate(projected):
        if index in hidden:
            continue
        if index in large and not all_small:
            radius_m = LARGE_DOT_RADIUS_M
        else:
            radius_m = SMALL_DOT_RADIUS_M
        radius = FX * radius_m / float(camera_points[index, 2])
        draw_dot(image, float(u), float(v), radius, (0.0, 0.0, 0.0))
    rendered = np.clip(np.rint(image), 0.0, 255.0).astype(np.uint8)
    if hide_left_columns:
        # Cover the three leftmost grid columns, which is 21 of the 49 dots and
        # leaves every large orientation dot visible.
        corners = np.array(
            [
                [(-3.6) * PITCH, (-3.6) * PITCH, 0.0],
                [(-0.5) * PITCH, (-3.6) * PITCH, 0.0],
                [(-0.5) * PITCH, (3.6) * PITCH, 0.0],
                [(-3.6) * PITCH, (3.6) * PITCH, 0.0],
            ],
            dtype=np.float64,
        )
        projected_corners, _ = cv2.projectPoints(
            corners, rvec, tvec, camera_matrix, None
        )
        cv2.fillPoly(
            rendered,
            [np.rint(projected_corners.reshape(-1, 2)).astype(np.int32)],
            (background, background, background),
        )
    if draw_line:
        cv2.line(
            rendered,
            (int(CX) - 6, 0),
            (int(CX) + 6, HEIGHT - 1),
            (0, 0, 255),
            4,
            cv2.LINE_AA,
        )
    if draw_squares:
        for corner in ((120, 120), (1080, 520)):
            cv2.rectangle(
                rendered,
                corner,
                (corner[0] + 44, corner[1] + 44),
                (0, 0, 0),
                -1,
            )
            cv2.rectangle(
                rendered,
                (corner[0] + 12, corner[1] + 12),
                (corner[0] + 32, corner[1] + 32),
                (255, 255, 255),
                -1,
            )
    return rendered


def tilted_pose():
    """A 30 degree in-plane rotation and a 10 degree tilt about X."""

    angle_z = math.radians(30.0)
    angle_x = math.radians(10.0)
    rotate_z = np.array(
        [
            [math.cos(angle_z), -math.sin(angle_z), 0.0],
            [math.sin(angle_z), math.cos(angle_z), 0.0],
            [0.0, 0.0, 1.0],
        ]
    )
    rotate_x = np.array(
        [
            [1.0, 0.0, 0.0],
            [0.0, math.cos(angle_x), -math.sin(angle_x)],
            [0.0, math.sin(angle_x), math.cos(angle_x)],
        ]
    )
    rvec = cv2.Rodrigues(rotate_z @ rotate_x)[0].reshape(3)
    return rvec, np.array([0.02, 0.01, 0.47])


@unittest.skipIf(cv2 is None, "OpenCV is not installed in this interpreter")
class DotGridWorkerTests(unittest.TestCase):
    def setUp(self):
        self.root = make_scratch_directory("dot-grid-")
        self.addCleanup(shutil.rmtree, self.root, ignore_errors=True)
        self.output = self.root / "result.json"

    def bundle(self, image, fx=FX, fy=FY, cx=CX, cy=CY):
        """Store a capture the worker can read: one colour image and a report."""

        bundle = self.root / "bundle"
        bundle.mkdir()
        cv2.imwrite(str(bundle / "color.png"), image)
        (bundle / "report.json").write_text(
            json.dumps(
                {
                    "projection_intrinsic": {
                        "fx": fx,
                        "fy": fy,
                        "cx": cx,
                        "cy": cy,
                    },
                    "rgb_distortion": {"model": "OBCameraDistortionModel.NONE"},
                }
            ),
            encoding="utf-8",
        )
        return bundle

    def run_worker(self, bundle, spec, output=None):
        """Run the worker's command line as ``camera.py`` starts it."""

        output = self.output if output is None else output
        with mock.patch.object(
            sys,
            "argv",
            [
                "charuco_worker.py",
                "--bundle",
                str(bundle),
                "--dot-grid",
                json.dumps(spec),
                "--output",
                str(output),
            ],
        ):
            charuco_worker.main()
        self.assertTrue(output.is_file(), "the worker did not write its result")
        return json.loads(output.read_text(encoding="utf-8"))

    def assert_pose(self, result, rvec, tvec):
        self.assertTrue(result["passed"], result.get("error"))
        self.assertIsNone(result["error"])
        transform = np.asarray(result["camera_to_target"], dtype=float)
        self.assertEqual(transform.shape, (4, 4))
        truth = rotation(rvec)
        error = transform[:3, :3] @ truth.T
        angle = math.acos(max(-1.0, min(1.0, (float(np.trace(error)) - 1.0) / 2.0)))
        self.assertLess(angle, math.radians(0.1))
        self.assertLess(
            float(np.linalg.norm(transform[:3, 3] - np.asarray(tvec, dtype=float))),
            2e-4,
        )
        self.assertEqual(result["schema"], "DotGridObservation.v1")
        self.assertEqual(result["image_size"], [WIDTH, HEIGHT])
        self.assertGreaterEqual(result["dot_count"], 30)
        self.assertEqual(len(result["dots_px"]), result["dot_count"])
        self.assertEqual(len(result["large_dots_px"]), 4)
        self.assertLess(result["reprojection_rms_px"], 0.5)
        self.assertEqual(result["grid"], GRID)

    def real_image(self, name):
        """One photo of the cell, or a skip when the fixture is not present."""

        path = REPOSITORY_ROOT / "tests" / "data" / "laser_real" / name
        if not path.is_file():
            self.skipTest(f"real capture fixture is missing: {path}")
        image = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if image is None:
            self.skipTest(f"real capture fixture cannot be read: {path}")
        return image

    def assert_real_grid(self, result, width, height):
        """A solved real photo: most dots, the L found and +X up in the image.

        There is no ground-truth pose for a photo, so the checks are the ones
        the task card names: the observation passed, at least 45 of the 49 dots
        were assigned, the four large dots are the recovered L (the projected
        origin, X1, X2 and Y1 lie on them), and the target +X axis points up
        in the image as the printed card is oriented on the plate.
        """

        self.assertTrue(result["passed"], result.get("error"))
        self.assertIsNone(result["error"])
        self.assertEqual(result["schema"], "DotGridObservation.v1")
        self.assertGreaterEqual(result["dot_count"], 45)
        self.assertEqual(len(result["dots_px"]), result["dot_count"])
        self.assertEqual(len(result["large_dots_px"]), 4)
        self.assertEqual(result["image_size"], [width, height])
        self.assertEqual(result["grid"], GRID)
        self.assertIsNotNone(result["camera_to_target"])

        transform = np.asarray(result["camera_to_target"], dtype=np.float64)
        self.assertEqual(transform.shape, (4, 4))
        camera_matrix = np.array(
            [
                [FX, 0.0, width / 2.0],
                [0.0, FY, height / 2.0],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )
        rotation_vector = cv2.Rodrigues(transform[:3, :3])[0]
        projection = cv2.projectPoints(
            np.array(
                [
                    [0.0, 0.0, 0.0],
                    [PITCH, 0.0, 0.0],
                    [2.0 * PITCH, 0.0, 0.0],
                    [0.0, PITCH, 0.0],
                ],
                dtype=np.float64,
            ),
            rotation_vector,
            transform[:3, 3].reshape(3),
            camera_matrix,
            None,
        )[0].reshape(-1, 2)
        origin, x1 = projection[0], projection[1]
        # On the plate the four large dots place +X towards the top of the
        # image; a pose that turned the L around would fail here.
        self.assertLess(float(x1[1]), float(origin[1]) - 10.0)
        self.assertLess(abs(float(x1[0] - origin[0])), 10.0)
        large_dots = np.asarray(result["large_dots_px"], dtype=np.float64)
        four_dot_error = np.linalg.norm(projection - large_dots, axis=1)
        self.assertLess(float(np.max(four_dot_error)), 2.0)

    def test_frontal_pose_is_recovered(self):
        rvec = np.zeros(3)
        tvec = np.array([0.01, -0.005, 0.48])
        result = self.run_worker(self.bundle(render_grid(rvec, tvec)), GRID)
        self.assert_pose(result, rvec, tvec)

    def test_rotated_tilted_pose_with_line_and_squares_is_recovered(self):
        rvec, tvec = tilted_pose()
        image = render_grid(
            rvec, tvec, draw_line=True, draw_squares=True
        )
        result = self.run_worker(self.bundle(image), GRID)
        self.assert_pose(result, rvec, tvec)

    def test_hidden_large_dots_report_unknown_orientation(self):
        rvec, tvec = tilted_pose()
        image = render_grid(rvec, tvec, all_small=True)
        result = self.run_worker(self.bundle(image), GRID)

        self.assertFalse(result["passed"])
        self.assertEqual(result["error"], "DOT_GRID_ORIENTATION_UNKNOWN")
        self.assertEqual(result["schema"], "DotGridObservation.v1")
        self.assertEqual(result["dots_px"], [])
        self.assertIsNone(result["camera_to_target"])

    def test_half_covered_grid_is_incomplete(self):
        rvec, tvec = tilted_pose()
        image = render_grid(rvec, tvec, hide_left_columns=True)
        result = self.run_worker(self.bundle(image), GRID)

        self.assertFalse(result["passed"])
        self.assertEqual(result["error"], "DOT_GRID_INCOMPLETE")
        self.assertLess(result["dot_count"], 30)
        self.assertEqual(len(result["dots_px"]), result["dot_count"])
        self.assertEqual(len(result["large_dots_px"]), 4)
        self.assertIsNone(result["camera_to_target"])

    def test_invalid_grid_specification_is_written(self):
        rvec, tvec = tilted_pose()
        result = self.run_worker(
            self.bundle(render_grid(rvec, tvec)),
            {"rows": 2, "cols": 7, "pitch_m": PITCH, "layout": "fanuc"},
        )

        self.assertFalse(result["passed"])
        self.assertEqual(result["error"], "DOT_GRID_INVALID")
        self.assertEqual(result["schema"], "DotGridObservation.v1")

    def test_unknown_layout_is_rejected(self):
        rvec, tvec = tilted_pose()
        result = self.run_worker(
            self.bundle(render_grid(rvec, tvec)),
            {"rows": 7, "cols": 7, "pitch_m": PITCH, "layout": "checker"},
        )

        self.assertFalse(result["passed"])
        self.assertEqual(result["error"], "DOT_GRID_INVALID")

    def test_blank_image_reports_not_found(self):
        blank = np.full((HEIGHT, WIDTH, 3), 180, dtype=np.uint8)
        result = self.run_worker(self.bundle(blank), GRID)

        self.assertFalse(result["passed"])
        self.assertEqual(result["error"], "DOT_GRID_NOT_FOUND")
        self.assertEqual(result["schema"], "DotGridObservation.v1")

    def test_real_wide_view_finds_the_grid(self):
        # 616 x 349 screenshot: a small dot is only about 5 px across, and the
        # dark frame around the plate nests the dots in the threshold mask.
        image = self.real_image("inspect_a_grid_wide.png")
        height, width = image.shape[:2]
        bundle = self.bundle(image, cx=width / 2.0, cy=height / 2.0)
        result = self.run_worker(bundle, GRID)
        self.assert_real_grid(result, width, height)

    def test_real_small_view_finds_the_grid(self):
        image = self.real_image("inspect_a_grid_small.png")
        height, width = image.shape[:2]
        bundle = self.bundle(image, cx=width / 2.0, cy=height / 2.0)
        result = self.run_worker(bundle, GRID)
        self.assert_real_grid(result, width, height)


if __name__ == "__main__":
    unittest.main()
