"""Estimate one ChArUco target pose, or find ArUco reference markers, in a stored RGB-D asset.

The result file is written even when the board is not found, so that the
calibration tab can draw what the detector saw over the captured image. In
those cases ``passed`` is false, ``error`` names the reason and the exit code
stays zero, because the caller reads the file instead of the exit code.
"""

import argparse
import json
import math
import traceback
from pathlib import Path


def point_rows(points):
    """Pixel positions of one detector output as ``[x, y]`` rows.

    The caller imports OpenCV, so ``numpy`` is available by then. OpenCV wraps
    the corners of one marker in an extra axis on some versions; reshaping to
    pixel pairs reads both shapes.
    """

    import numpy as np

    flat = np.asarray(points, dtype=float).reshape(-1, 2)
    return [[float(x), float(y)] for x, y in flat]


def marker_corner_rows(marker_corners):
    """The four pixel corners of every detected marker."""

    rows = []
    for marker in [] if marker_corners is None else marker_corners:
        pixels = point_rows(marker)
        if len(pixels) == 4:
            rows.append(pixels)
    return rows


def marker_spec(value):
    """Parse and check the JSON specification of the requested markers."""

    spec = json.loads(value)
    if not isinstance(spec, dict):
        raise ValueError("Marker specification is not an object")
    dictionary_name = str(spec["dictionary"])
    ids = spec["ids"]
    if (
        not isinstance(ids, list)
        or not ids
        or any(
            isinstance(marker_id, bool)
            or not isinstance(marker_id, int)
            or marker_id < 0
            for marker_id in ids
        )
    ):
        raise ValueError("Marker ids are invalid")
    return dictionary_name, ids


def detect_markers(image, dictionary_name, ids):
    """Detect the requested ArUco markers in one colour image array.

    Returns ``{"passed": True, "markers": [...]}`` with one entry for every
    requested id the detector found; a requested marker that is absent from the
    image is simply left out.  The corners are refined to sub-pixel accuracy and
    ``centre_px`` is the mean of the four refined corners, the same point the
    caller converts to a base point through the depth of the bundle.
    """

    import cv2
    import numpy as np

    if not hasattr(cv2.aruco, dictionary_name):
        raise ValueError("Unsupported ArUco dictionary")
    wanted = {int(value) for value in ids}
    dictionary = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, dictionary_name))
    parameters = cv2.aruco.DetectorParameters()
    parameters.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    detector = cv2.aruco.ArucoDetector(dictionary, parameters)
    corners, detected_ids, _ = detector.detectMarkers(image)
    markers = []
    if detected_ids is not None:
        for marker_id, detected in zip(detected_ids.reshape(-1), corners):
            marker_id = int(marker_id)
            if marker_id not in wanted:
                continue
            pixels = point_rows(detected)
            if len(pixels) != 4:
                continue
            sides = [
                float(
                    np.linalg.norm(
                        np.asarray(pixels[(index + 1) % 4]) - np.asarray(pixels[index])
                    )
                )
                for index in range(4)
            ]
            markers.append(
                {
                    "id": marker_id,
                    "corners_px": [[round(x, 2), round(y, 2)] for x, y in pixels],
                    "centre_px": [
                        round(sum(x for x, _ in pixels) / 4.0, 2),
                        round(sum(y for _, y in pixels) / 4.0, 2),
                    ],
                    "side_px": round(float(np.mean(sides)), 2),
                }
            )
    markers.sort(key=lambda marker: marker["id"])
    return {"passed": True, "markers": markers}


def write_result(output, result):
    """Write the result file, creating its folder when the caller asked for one."""

    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2), encoding="utf-8")


def projection_distortion(report):
    """Map a recorded SDK RGB lens model to OpenCV coefficients.

    The bundle v2 contract keeps the field and the model names of the worker
    and says that a coefficient missing from ``rgb_distortion`` counts as 0,
    so a v2 driver may write only the non-zero ones.
    """

    value = report.get("rgb_distortion")
    if value is None:
        return [0.0] * 5, "unrecorded_assumed_zero"
    model = str(value.get("model", "")).rsplit(".", 1)[-1]
    if model == "NONE":
        return [0.0] * 5, "sdk_none"
    if model not in ("BROWN_CONRADY", "BROWN_CONRADY_K6"):
        raise ValueError("Unsupported RGB distortion model")
    names = ["k1", "k2", "p1", "p2", "k3"]
    if model == "BROWN_CONRADY_K6":
        names += ["k4", "k5", "k6"]
    try:
        coefficients = [float(value.get(name, 0.0) or 0.0) for name in names]
    except (TypeError, ValueError) as error:
        raise ValueError("RGB distortion coefficients are invalid") from error
    if not all(math.isfinite(coefficient) for coefficient in coefficients):
        raise ValueError("RGB distortion coefficients are invalid")
    return coefficients, "sdk_rgb"


# A dot whose area is clearly above the median is one of the four large FANUC
# orientation dots; the median is taken over every dark round blob found.
LARGE_DOT_AREA_RATIO = 1.6
# The L shape of the four large dots must fit within this error (in pitches),
# and the assignment needs at least a share of the printed dots to be a pose.
LARGE_DOT_FIT_ERROR = 0.6
ASSIGNED_DOT_SHARE = 0.6


def dot_grid_spec(value):
    """Parse and check the JSON description of the FANUC dot grid."""

    try:
        spec = json.loads(value)
    except (TypeError, ValueError) as error:
        raise ValueError("Dot grid specification is not JSON") from error
    if not isinstance(spec, dict):
        raise ValueError("Dot grid specification is not an object")
    layout = str(spec.get("layout", ""))
    if layout != "fanuc":
        raise ValueError("Unsupported dot grid layout")
    rows = spec.get("rows")
    cols = spec.get("cols")
    if any(
        isinstance(number, bool)
        or not isinstance(number, (int, float))
        or float(number) != int(number)
        for number in (rows, cols)
    ):
        raise ValueError("Dot grid rows and columns are invalid")
    rows, cols = int(rows), int(cols)
    if not 3 <= rows <= 15 or not 3 <= cols <= 15:
        raise ValueError("Dot grid rows or columns are out of range")
    try:
        pitch = float(spec.get("pitch_m"))
    except (TypeError, ValueError) as error:
        raise ValueError("Dot grid pitch is invalid") from error
    if not math.isfinite(pitch) or not 0.003 <= pitch <= 0.1:
        raise ValueError("Dot grid pitch is out of range")
    return {"rows": rows, "cols": cols, "pitch_m": pitch, "layout": layout}


def dot_grid_failure(
    spec,
    error,
    image_size=None,
    distortion_source="unrecorded_assumed_zero",
    dots_px=None,
    large_dots_px=None,
):
    """A complete ``DotGridObservation.v1`` for a grid that was not solved."""

    return {
        "schema": "DotGridObservation.v1",
        "passed": False,
        "error": error,
        "camera_to_target": None,
        "dot_count": 0 if dots_px is None else len(dots_px),
        "reprojection_rms_px": None,
        "dots_px": [] if dots_px is None else dots_px,
        "large_dots_px": [] if large_dots_px is None else large_dots_px,
        "image_size": image_size,
        "distortion_source": distortion_source,
        "grid": spec,
    }


def _intensity_centre(green, centre_u, centre_v, radius):
    """Intensity-weighted centre of one dark disc around a rough centre.

    The local background is the median of the green values just outside the
    disc, and only pixels within two pixels of the disc edge take part, so a
    dark stripe crossing beside the dot changes the weight of a few pixels
    rather than pulling the centre.
    """

    import numpy as np

    half = radius + 3.0
    x0 = max(0, int(math.floor(centre_u - half)))
    x1 = min(green.shape[1], int(math.ceil(centre_u + half)))
    y0 = max(0, int(math.floor(centre_v - half)))
    y1 = min(green.shape[0], int(math.ceil(centre_v + half)))
    if x1 - x0 < 3 or y1 - y0 < 3:
        return None
    ys, xs = np.mgrid[y0:y1, x0:x1]
    distance = np.hypot(xs - centre_u, ys - centre_v)
    patch = green[y0:y1, x0:x1].astype(np.float64)
    outside = distance > radius + 1.0
    if not np.any(outside):
        return None
    background = float(np.median(patch[outside]))
    weights = np.clip(background - patch, 0.0, None)
    weights[distance > radius + 2.0] = 0.0
    total = float(weights.sum())
    if total <= 0.0:
        return None
    return (
        float((xs * weights).sum() / total),
        float((ys * weights).sum() / total),
    )


def detect_dot_blobs(image):
    """Dark round blobs with sub-pixel centres from the green channel.

    The red laser line has almost no green, so it appears here as a narrow
    dark stripe; the square ArUco plate markers are rejected by their fill
    ratio, which is about 0.64 for a square against nearly 1 for a round dot.
    The centre of a dot is its intensity-weighted centroid, which is four
    times steadier than the ellipse fit alone on the synthetic grid.
    """

    import cv2

    height, width = image.shape[:2]
    green = image[:, :, 1]
    blurred = cv2.GaussianBlur(green, (5, 5), 0)
    binary = cv2.adaptiveThreshold(
        blurred,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        31,
        8,
    )
    # RETR_LIST, not RETR_EXTERNAL: on a real capture the dark surroundings of
    # the plate can form one outer dark region, and the dots printed inside the
    # bright plate are then nested inside its hole, where RETR_EXTERNAL never
    # returns them.  The area and shape filters below still keep only the dots.
    contours, _ = cv2.findContours(binary, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    blobs = []
    for contour in contours:
        area = float(cv2.contourArea(contour))
        if area < 12.0 or area > 0.01 * width * height:
            continue
        x, y, box_width, box_height = cv2.boundingRect(contour)
        # A dot cut by the image border has no usable centre.
        if x <= 0 or y <= 0 or x + box_width >= width or y + box_height >= height:
            continue
        if box_width < 3 or box_height < 3:
            continue
        if max(box_width, box_height) > 2.2 * min(box_width, box_height):
            continue
        perimeter = float(cv2.arcLength(contour, True))
        if perimeter <= 0.0:
            continue
        circularity = 4.0 * math.pi * area / (perimeter * perimeter)
        if circularity < 0.80:
            continue
        _, radius = cv2.minEnclosingCircle(contour)
        if radius <= 0.0:
            continue
        fill = area / (math.pi * radius * radius)
        if fill < 0.68:
            continue
        if len(contour) >= 5:
            (centre_u, centre_v), (major, minor), _ = cv2.fitEllipse(contour)
            if major <= 0.0 or minor <= 0.0:
                continue
            if max(major, minor) > 2.2 * min(major, minor):
                continue
            dot_radius = 0.5 * max(major, minor)
        else:
            moments = cv2.moments(contour)
            if moments["m00"] <= 0.0:
                continue
            centre_u = moments["m10"] / moments["m00"]
            centre_v = moments["m01"] / moments["m00"]
            dot_radius = math.sqrt(area / math.pi)
        refined = _intensity_centre(green, centre_u, centre_v, dot_radius)
        if refined is not None:
            centre_u, centre_v = refined
        blobs.append(
            {"u": float(centre_u), "v": float(centre_v), "area": float(area)}
        )
    return blobs


def _distance(first, second):
    return math.hypot(first["u"] - second["u"], first["v"] - second["v"])


def _unit(vector):
    length = math.hypot(vector[0], vector[1])
    if length <= 0.0:
        return (0.0, 0.0)
    return (vector[0] / length, vector[1] / length)


def large_dot_candidates(blobs):
    """Blobs clearly larger than the median dot, largest first."""

    import numpy as np

    if not blobs:
        return []
    median = float(np.median([blob["area"] for blob in blobs]))
    if median <= 0.0:
        return []
    large = [blob for blob in blobs if blob["area"] > LARGE_DOT_AREA_RATIO * median]
    large.sort(key=lambda blob: blob["area"], reverse=True)
    return large[:8]


def l_shape(points):
    """Match four large dots to the FANUC L: origin, X1, X2 and Y1.

    Distances from the origin are one pitch to X1, two to X2 and one to Y1, so
    only the origin has two near neighbours and one at twice the pitch.  The
    straight chain then tells X1 from Y1: O - X1 - X2 is collinear.
    """

    if len(points) != 4:
        return None
    best = None
    for origin_index in range(4):
        origin = points[origin_index]
        others = [index for index in range(4) if index != origin_index]
        ordered = sorted(others, key=lambda index: _distance(origin, points[index]))
        near = ordered[:2]
        far = ordered[2]
        near_distances = [_distance(origin, points[index]) for index in near]
        far_distance = _distance(origin, points[far])
        pitch = 0.5 * (near_distances[0] + near_distances[1])
        if pitch <= 0.0:
            continue
        if abs(far_distance - 2.0 * pitch) > 0.35 * pitch:
            continue
        if abs(near_distances[0] - near_distances[1]) > 0.3 * pitch:
            continue
        for y_index, x1_index in ((near[0], near[1]), (near[1], near[0])):
            y_dot = points[y_index]
            x1_dot = points[x1_index]
            x2_dot = points[far]
            y_direction = _unit((y_dot["u"] - origin["u"], y_dot["v"] - origin["v"]))
            x_direction = _unit(
                (x1_dot["u"] - origin["u"], x1_dot["v"] - origin["v"])
            )
            far_direction = _unit(
                (x2_dot["u"] - origin["u"], x2_dot["v"] - origin["v"])
            )
            cosine_axes = y_direction[0] * x_direction[0] + y_direction[1] * x_direction[1]
            if abs(cosine_axes) > 0.35:
                continue
            cosine_chain = (
                x_direction[0] * far_direction[0] + x_direction[1] * far_direction[1]
            )
            if cosine_chain < 0.8:
                continue
            error = (
                2.0 * abs(cosine_axes)
                + abs(far_distance - 2.0 * pitch) / pitch
                + abs(near_distances[0] - near_distances[1]) / pitch
            )
            if best is None or error < best["error"]:
                best = {
                    "origin": origin,
                    "x1": x1_dot,
                    "x2": x2_dot,
                    "y1": y_dot,
                    "error": float(error),
                }
    if best is None or best["error"] > LARGE_DOT_FIT_ERROR:
        return None
    return best


def select_l_shape(large):
    """The best FANUC L among the large dot candidates, if one fits."""

    import itertools

    best = None
    for combination in itertools.combinations(range(len(large)), 4):
        shape = l_shape([large[index] for index in combination])
        if shape is not None and (best is None or shape["error"] < best["error"]):
            best = shape
    return best


def assign_grid(blobs, shape, rows, cols):
    """Grid index of every dot, from the large dots and a refined homography.

    An affine fit through the origin, X2 and Y1 gives the first nearest-index
    assignment; a homography over all assigned dots then refines it and the
    nearest-index assignment is repeated.  The origin sits on the centre dot
    of an odd grid, which is where the FANUC card has it.
    """

    import cv2
    import numpy as np

    origin = shape["origin"]
    x2_dot = shape["x2"]
    y1_dot = shape["y1"]
    ex = np.array(
        [(x2_dot["u"] - origin["u"]) / 2.0, (x2_dot["v"] - origin["v"]) / 2.0]
    )
    ey = np.array([y1_dot["u"] - origin["u"], y1_dot["v"] - origin["v"]])
    matrix = np.array([[ex[0], ey[0]], [ex[1], ey[1]]])
    if abs(float(np.linalg.det(matrix))) < 1.0:
        return {}
    inverse = np.linalg.inv(matrix)
    centre_i, centre_j = cols // 2, rows // 2
    pitch_px = 0.5 * (float(np.linalg.norm(ex)) + float(np.linalg.norm(ey)))
    tolerance = 0.4 * pitch_px
    assignment = {}
    distances = {}
    for blob in blobs:
        delta = np.array([blob["u"] - origin["u"], blob["v"] - origin["v"]])
        i, j = inverse @ delta
        index_i, index_j = int(round(i)), int(round(j))
        if not -centre_i <= index_i <= cols - 1 - centre_i:
            continue
        if not -centre_j <= index_j <= rows - 1 - centre_j:
            continue
        predicted = np.array([origin["u"], origin["v"]]) + index_i * ex + index_j * ey
        distance = float(
            np.hypot(blob["u"] - predicted[0], blob["v"] - predicted[1])
        )
        if distance > tolerance:
            continue
        key = (index_i, index_j)
        if key in distances and distances[key] <= distance:
            continue
        distances[key] = distance
        assignment[key] = blob
    grid = [
        (i, j)
        for j in range(-centre_j, rows - centre_j)
        for i in range(-centre_i, cols - centre_i)
    ]
    for _ in range(3):
        if len(assignment) < 4:
            break
        source = np.array([[key[0], key[1]] for key in assignment], dtype=float)
        target = np.array(
            [[assignment[key]["u"], assignment[key]["v"]] for key in assignment],
            dtype=float,
        )
        homography, _ = cv2.findHomography(source, target, 0)
        if homography is None:
            break
        projected = cv2.perspectiveTransform(
            np.array(grid, dtype=float).reshape(-1, 1, 2), homography
        ).reshape(-1, 2)
        refined = {}
        refined_distances = {}
        for blob in blobs:
            offsets = np.hypot(
                projected[:, 0] - blob["u"], projected[:, 1] - blob["v"]
            )
            index = int(np.argmin(offsets))
            distance = float(offsets[index])
            if distance > tolerance:
                continue
            key = grid[index]
            if key in refined_distances and refined_distances[key] <= distance:
                continue
            refined_distances[key] = distance
            refined[key] = blob
        assignment = refined
    return assignment


def dot_grid_observation(image, report, spec):
    """Solve the FANUC dot grid pose in one colour image."""

    import cv2
    import numpy as np

    height, width = image.shape[:2]
    image_size = [int(width), int(height)]
    intrinsic = report.get("projection_intrinsic") or report["intrinsics"]["rgb_intrinsic"]
    camera_matrix = np.asarray(
        [
            [float(intrinsic["fx"]), 0.0, float(intrinsic["cx"])],
            [0.0, float(intrinsic["fy"]), float(intrinsic["cy"])],
            [0.0, 0.0, 1.0],
        ]
    )
    distortion, distortion_source = projection_distortion(report)
    distortion = np.asarray(distortion, dtype=float)
    blobs = detect_dot_blobs(image)
    if not blobs:
        return dot_grid_failure(
            spec, "DOT_GRID_NOT_FOUND", image_size, distortion_source
        )
    large = large_dot_candidates(blobs)
    shape = select_l_shape(large)
    if shape is None:
        return dot_grid_failure(
            spec,
            "DOT_GRID_ORIENTATION_UNKNOWN",
            image_size,
            distortion_source,
            large_dots_px=[
                [round(blob["u"], 2), round(blob["v"], 2)] for blob in large[:4]
            ],
        )
    assignment = assign_grid(blobs, shape, spec["rows"], spec["cols"])
    keys = sorted(assignment, key=lambda key: (key[1], key[0]))
    dots_px = [
        [round(assignment[key]["u"], 2), round(assignment[key]["v"], 2)]
        for key in keys
    ]
    large_dots_px = [
        [round(shape[name]["u"], 2), round(shape[name]["v"], 2)]
        for name in ("origin", "x1", "x2", "y1")
    ]
    required = max(
        4, min(30, math.ceil(ASSIGNED_DOT_SHARE * spec["rows"] * spec["cols"]))
    )
    if len(keys) < required:
        return dot_grid_failure(
            spec,
            "DOT_GRID_INCOMPLETE",
            image_size,
            distortion_source,
            dots_px=dots_px,
            large_dots_px=large_dots_px,
        )
    object_points = np.asarray(
        [
            [key[0] * spec["pitch_m"], key[1] * spec["pitch_m"], 0.0]
            for key in keys
        ],
        dtype=np.float64,
    )
    image_points = np.asarray(
        [[assignment[key]["u"], assignment[key]["v"]] for key in keys],
        dtype=np.float64,
    )
    try:
        passed, rotation_vector, translation_vector = cv2.solvePnP(
            object_points,
            image_points,
            camera_matrix,
            distortion,
            flags=cv2.SOLVEPNP_ITERATIVE,
        )
    except cv2.error:
        passed = False
    if not passed:
        return dot_grid_failure(
            spec,
            "DOT_GRID_NOT_FOUND",
            image_size,
            distortion_source,
            dots_px=dots_px,
            large_dots_px=large_dots_px,
        )
    rotation, _ = cv2.Rodrigues(rotation_vector)
    projected, _ = cv2.projectPoints(
        object_points, rotation_vector, translation_vector, camera_matrix, distortion
    )
    error_px = float(
        np.sqrt(
            np.mean(
                np.sum(
                    (projected.reshape(-1, 2) - image_points.reshape(-1, 2)) ** 2,
                    axis=1,
                )
            )
        )
    )
    transform = np.eye(4)
    transform[:3, :3] = rotation
    transform[:3, 3] = translation_vector.reshape(3)
    return {
        "schema": "DotGridObservation.v1",
        "passed": True,
        "error": None,
        "camera_to_target": transform.round(10).tolist(),
        "dot_count": len(keys),
        "reprojection_rms_px": round(error_px, 5),
        "dots_px": dots_px,
        "large_dots_px": large_dots_px,
        "image_size": image_size,
        "distortion_source": distortion_source,
        "grid": spec,
    }


def run_dot_grid(bundle, spec_value, output):
    """Run the dot grid mode and write ``DotGridObservation.v1``."""

    import cv2

    try:
        spec = dot_grid_spec(spec_value)
    except ValueError:
        write_result(output, dot_grid_failure(None, "DOT_GRID_INVALID"))
        return
    image = cv2.imread(str(bundle / "color.png"), cv2.IMREAD_COLOR)
    if image is None:
        write_result(output, dot_grid_failure(spec, "DOT_GRID_NOT_FOUND"))
        return
    report = json.loads((bundle / "report.json").read_text(encoding="utf-8"))
    write_result(output, dot_grid_observation(image, report, spec))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--board")
    parser.add_argument("--markers")
    parser.add_argument("--dot-grid")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    modes = [args.board is not None, args.markers is not None, args.dot_grid is not None]
    if sum(modes) != 1:
        parser.error("exactly one of --board, --markers and --dot-grid must be given")

    import cv2
    import numpy as np

    if args.dot_grid is not None:
        run_dot_grid(args.bundle, args.dot_grid, args.output)
        return

    if args.markers is not None:
        dictionary_name, ids = marker_spec(args.markers)
        image = cv2.imread(str(args.bundle / "color.png"), cv2.IMREAD_COLOR)
        if image is None:
            write_result(
                args.output,
                {
                    "schema": "MarkerObservation.v1",
                    "passed": False,
                    "error": "MARKER_IMAGE_INVALID",
                },
            )
            return
        result = detect_markers(image, dictionary_name, ids)
        write_result(args.output, {"schema": "MarkerObservation.v1", **result})
        return

    board_config = json.loads(args.board)
    squares_x = int(board_config["squares_x"])
    squares_y = int(board_config["squares_y"])
    square_length_m = float(board_config["square_length_m"])
    marker_length_m = float(board_config["marker_length_m"])
    dictionary_name = str(board_config["dictionary"])
    if not (
        3 <= squares_x <= 30
        and 3 <= squares_y <= 30
        and 0.005 <= square_length_m <= 0.2
        and 0.003 <= marker_length_m < square_length_m
        and hasattr(cv2.aruco, dictionary_name)
    ):
        write_result(
            args.output,
            {
                "schema": "CharucoObservation.v1",
                "passed": False,
                "error": "CHARUCO_BOARD_INVALID",
                "board": board_config,
            },
        )
        return

    report = json.loads((args.bundle / "report.json").read_text(encoding="utf-8"))
    image = cv2.imread(str(args.bundle / "color.png"), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("RGB image is missing")
    height, width = image.shape[:2]
    intrinsic = report.get("projection_intrinsic") or report["intrinsics"]["rgb_intrinsic"]
    camera_matrix = np.asarray(
        [
            [float(intrinsic["fx"]), 0.0, float(intrinsic["cx"])],
            [0.0, float(intrinsic["fy"]), float(intrinsic["cy"])],
            [0.0, 0.0, 1.0],
        ]
    )
    distortion, distortion_source = projection_distortion(report)
    distortion = np.asarray(distortion, dtype=float)
    dictionary = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, dictionary_name))
    board = cv2.aruco.CharucoBoard(
        (squares_x, squares_y), square_length_m, marker_length_m, dictionary
    )
    # Sub-pixel refinement of the marker corners, so that the analysis the tab
    # draws matches the corners the pose is solved from.
    parameters = cv2.aruco.DetectorParameters()
    parameters.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    detector = cv2.aruco.CharucoDetector(board, cv2.aruco.CharucoParameters(), parameters)
    charuco_corners, charuco_ids, marker_corners, _ = detector.detectBoard(image)
    # What the detector saw, for the picture in the calibration tab.
    preview = {
        "image_size": [int(width), int(height)],
        "marker_count": len(marker_corners or []),
        "marker_corners_px": [
            [[round(x, 2), round(y, 2)] for x, y in marker]
            for marker in marker_corner_rows(marker_corners)
        ],
        "corners_px": [
            [round(x, 2), round(y, 2)]
            for x, y in point_rows([] if charuco_corners is None else charuco_corners)
        ],
    }
    minimum_corners = max(6, min(12, (squares_x - 1) * (squares_y - 1) // 3))
    if charuco_ids is None or len(charuco_ids) < minimum_corners:
        # Markers without a chessboard means the board was described wrongly,
        # most often with the X and Y square counts swapped.
        write_result(
            args.output,
            {
                "schema": "CharucoObservation.v1",
                "passed": False,
                "error": (
                    "CHARUCO_BOARD_MISMATCH"
                    if preview["marker_count"]
                    else "CHARUCO_NO_MARKERS"
                ),
                "corner_count": 0 if charuco_ids is None else int(len(charuco_ids)),
                "board": board_config,
                **preview,
            },
        )
        return
    try:
        object_points, image_points = board.matchImagePoints(charuco_corners, charuco_ids)
        passed, rotation_vector, translation_vector = cv2.solvePnP(
            object_points,
            image_points,
            camera_matrix,
            distortion,
            flags=cv2.SOLVEPNP_ITERATIVE,
        )
    except cv2.error:
        passed = False
    if not passed:
        write_result(
            args.output,
            {
                "schema": "CharucoObservation.v1",
                "passed": False,
                "error": "CHARUCO_BOARD_MISMATCH",
                "corner_count": int(len(charuco_ids)),
                "board": board_config,
                **preview,
            },
        )
        return
    rotation, _ = cv2.Rodrigues(rotation_vector)
    projected, _ = cv2.projectPoints(
        object_points, rotation_vector, translation_vector, camera_matrix, distortion
    )
    error_px = float(
        np.sqrt(np.mean(np.sum((projected.reshape(-1, 2) - image_points.reshape(-1, 2)) ** 2, axis=1)))
    )
    transform = np.eye(4)
    transform[:3, :3] = rotation
    transform[:3, 3] = translation_vector.reshape(3)
    result = {
        "schema": "CharucoObservation.v1",
        "passed": True,
        "camera_to_target": transform.round(10).tolist(),
        "corner_count": int(len(charuco_ids)),
        "reprojection_rms_px": round(error_px, 5),
        "distortion_source": distortion_source,
        "board": board_config,
    }
    result.update(preview)
    write_result(args.output, result)


def main_with_failure_file():
    """Run ``main`` and record an unexpected failure in the result file."""

    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--markers")
    parser.add_argument("--dot-grid")
    known, _ = parser.parse_known_args()
    try:
        main()
    except SystemExit:
        raise
    except Exception:
        if known.output is not None:
            detail = traceback.format_exc(limit=3).strip().splitlines()[-1]
            if known.dot_grid is not None:
                result = dot_grid_failure(None, "DOT_GRID_DETECTION_FAILED")
                result["detail"] = detail
            else:
                marker_mode = known.markers is not None
                result = {
                    "schema": (
                        "MarkerObservation.v1"
                        if marker_mode
                        else "CharucoObservation.v1"
                    ),
                    "passed": False,
                    "error": (
                        "MARKER_DETECTION_FAILED"
                        if marker_mode
                        else "CHARUCO_DETECTION_FAILED"
                    ),
                    "detail": detail,
                }
            write_result(known.output, result)
            return
        raise


if __name__ == "__main__":
    main_with_failure_file()
