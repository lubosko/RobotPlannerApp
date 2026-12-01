"""Bin-picking grip spots on parts in a pile (T-112).

The scenes are rendered as depth bundles with a known ``camera_to_base``: the
camera looks straight down from 400 mm, one pixel is about 0.58 mm and the floor
is base Z 0.  Every disc is the measured ear-tag button: a 29.5 mm disc 5 mm
thick with a conical pin of 9 mm base diameter and 9 mm height on its top face.
The depth is blurred over about 3 mm at the edges, as the camera smears them.
"""

from __future__ import annotations

import json
import math
import shutil
import unittest
from pathlib import Path

import numpy as np

from robot_planner.bin_picking import (
    BinPickingError,
    candidate_remains,
    detect_bin_parts,
)
from robot_planner.rgbd import RgbdError

ROOT = Path(__file__).resolve().parents[1]
SCRATCH = ROOT / "tmp" / "T-112" / "tests"
RECORDINGS = ROOT / "recordings" / "bin_picking_2026-12-01"

WIDTH, HEIGHT = 640, 360
FX = FY = 690.0
CX, CY = WIDTH / 2.0, HEIGHT / 2.0
CAMERA_MM = 400.0
ORIGIN_X_MM = 200.0
ORIGIN_Y_MM = 200.0
# Camera looking down: base X = camera X + 0.2, base Y = -camera Y + 0.2,
# base Z = 0.4 - camera Z.  The floor at base Z 0 is 400 mm from the camera.
CAMERA_TO_BASE = [
    [1.0, 0.0, 0.0, 0.2],
    [0.0, -1.0, 0.0, 0.2],
    [0.0, 0.0, -1.0, 0.4],
    [0.0, 0.0, 0.0, 1.0],
]

DISC_RADIUS_MM = 14.75
DISC_TOP_MM = 5.0
PIN_RADIUS_MM = 4.5
PIN_HEIGHT_MM = 9.0
# A Gaussian with this sigma makes a depth edge change over about 3 mm, which
# is what the measurements of the real capture found.
BLUR_SIGMA_MM = 1.2

FULL_REGION = [0.0, 0.0, 1.0, 1.0]


def _surface_grid():
    u = np.arange(WIDTH, dtype=float)
    v = np.arange(HEIGHT, dtype=float)
    xd = (u - CX) / FX
    yd = (v - CY) / FY
    return np.meshgrid(xd, yd)


XD, YD = _surface_grid()


def _ray_xml(xd, yd, z_mm):
    """Base XY of the camera ray through ``(xd, yd)`` at base height ``z_mm``."""

    drop = CAMERA_MM - z_mm
    with np.errstate(invalid="ignore"):
        return ORIGIN_X_MM + xd * drop, ORIGIN_Y_MM - yd * drop


def _floor():
    def surface(xd, yd):
        return np.zeros_like(xd)

    return surface


def _disc(centre, top_mm=DISC_TOP_MM, radius_mm=DISC_RADIUS_MM):
    """A horizontal disc top; the side wall is invisible from straight above."""

    centre_x, centre_y = centre

    def surface(xd, yd):
        x, y = _ray_xml(xd, yd, top_mm)
        hit = (x - centre_x) ** 2 + (y - centre_y) ** 2 <= radius_mm ** 2
        return np.where(hit, top_mm, -np.inf)

    return surface


def _tilted_disc(centre, top_mm, slope_x, slope_y):
    """A disc top on the plane ``z = top + slope_x * (x - cx) + slope_y * (y - cy)``.

    The footprint is the disc's circle seen from above.  A disc tilted by 15
    degrees projects to a slightly smaller ellipse, but the seal ring (12 mm at
    most) stays well inside either, so the circle is a close enough render of
    the top face.
    """

    centre_x, centre_y = centre

    def plane_z(x, y):
        return top_mm + slope_x * (x - centre_x) + slope_y * (y - centre_y)

    def surface(xd, yd):
        denominator = 1.0 + slope_x * xd - slope_y * yd
        numerator = (
            top_mm
            + slope_x * (ORIGIN_X_MM + xd * CAMERA_MM - centre_x)
            + slope_y * (ORIGIN_Y_MM - yd * CAMERA_MM - centre_y)
        )
        with np.errstate(divide="ignore", invalid="ignore"):
            z = numerator / denominator
        x, y = _ray_xml(xd, yd, z)
        hit = (
            np.isfinite(z)
            & (np.abs(denominator) > 1e-6)
            & ((x - centre_x) ** 2 + (y - centre_y) ** 2 <= DISC_RADIUS_MM ** 2)
        )
        return np.where(hit, z, -np.inf)

    return surface, plane_z


def _pin(centre, plane_z, height_mm=PIN_HEIGHT_MM, radius_mm=PIN_RADIUS_MM):
    """A cone standing on the disc's top face, solved along the viewing ray."""

    centre_x, centre_y = centre

    def surface(xd, yd):
        z = plane_z(ORIGIN_X_MM, ORIGIN_Y_MM) + height_mm
        for _ in range(10):
            x, y = _ray_xml(xd, yd, z)
            r = np.hypot(x - centre_x, y - centre_y)
            z = plane_z(x, y) + height_mm * np.clip(1.0 - r / radius_mm, 0.0, 1.0)
        x, y = _ray_xml(xd, yd, z)
        hit = np.hypot(x - centre_x, y - centre_y) <= radius_mm
        return np.where(hit, z, -np.inf)

    return surface


def _wall(x_mm, height_mm=60.0, y_min_mm=0.0, y_max_mm=400.0):
    """A vertical wall at base X, from the floor up to ``height_mm``."""

    def surface(xd, yd):
        with np.errstate(divide="ignore", invalid="ignore"):
            drop = (x_mm - ORIGIN_X_MM) / xd
            z = CAMERA_MM - drop
        _, y = _ray_xml(xd, yd, z)
        hit = (
            np.isfinite(z)
            & (np.abs(xd) > 1e-6)
            & (z >= 0.0)
            & (z <= height_mm)
            & (y >= y_min_mm)
            & (y <= y_max_mm)
        )
        return np.where(hit, z, -np.inf)

    return surface


def _blur(image, sigma_px):
    """Separable Gaussian blur with edge padding (numpy only)."""

    radius = int(math.ceil(3.0 * sigma_px))
    offsets = np.arange(-radius, radius + 1, dtype=float)
    kernel = np.exp(-0.5 * (offsets / sigma_px) ** 2)
    kernel /= kernel.sum()

    def along(rows):
        padded = np.pad(rows, ((radius, radius), (0, 0)), mode="edge")
        total = np.zeros_like(rows)
        for index, weight in enumerate(kernel):
            total += weight * padded[index:index + rows.shape[0], :]
        return total

    def across(rows):
        padded = np.pad(rows, ((0, 0), (radius, radius)), mode="edge")
        total = np.zeros_like(rows)
        for index, weight in enumerate(kernel):
            total += weight * padded[:, index:index + rows.shape[1]]
        return total

    return across(along(image))


def render(surfaces):
    """Depth in millimetres of the nearest surface under every pixel."""

    best = np.full((HEIGHT, WIDTH), -np.inf, dtype=float)
    for surface in surfaces:
        best = np.maximum(best, surface(XD, YD))
    depth = np.where(np.isfinite(best), CAMERA_MM - best, 0.0)
    depth = _blur(depth, BLUR_SIGMA_MM / (CAMERA_MM / FX))
    return np.clip(np.round(depth), 0, 65535).astype(np.uint16)


def _flat_top(x, y):
    """The plane function of a horizontal disc top, for :func:`_pin`."""

    return np.full_like(np.asarray(x, dtype=float), DISC_TOP_MM)


def button_scene(centres, tilts=None, pins=True):
    """A floor and one button per centre; ``tilts`` gives (slope_x, slope_y)."""

    surfaces = [_floor()]
    tilts = tilts or [(0.0, 0.0)] * len(centres)
    for centre, (slope_x, slope_y) in zip(centres, tilts):
        if slope_x == 0.0 and slope_y == 0.0:
            top = _disc(centre)
            plane_z = _flat_top
        else:
            top, plane_z = _tilted_disc(centre, DISC_TOP_MM, slope_x, slope_y)
        surfaces.append(top)
        if pins:
            surfaces.append(_pin(centre, plane_z))
    return render(surfaces)


class SyntheticSceneTests(unittest.TestCase):
    def setUp(self):
        SCRATCH.mkdir(parents=True, exist_ok=True)
        self.addCleanup(shutil.rmtree, SCRATCH / self._testMethodName, ignore_errors=True)

    def bundle(self, name, depth):
        folder = SCRATCH / self._testMethodName / name / f"{name}.rgbd"
        folder.mkdir(parents=True, exist_ok=True)
        np.save(folder / "depth_raw.npy", depth)
        (folder / "report.json").write_text(
            json.dumps(
                {
                    "contract": 1,
                    "passed": True,
                    "depth": {"scale_mm": 1.0},
                    "projection_intrinsic": {
                        "width": WIDTH,
                        "height": HEIGHT,
                        "fx": FX,
                        "fy": FY,
                        "cx": CX,
                        "cy": CY,
                    },
                }
            ),
            encoding="utf-8",
        )
        return folder

    def detect(self, name, depth, cup_mm=30.0, params=None, region=FULL_REGION):
        folder = self.bundle(name, depth)
        return detect_bin_parts(
            folder, {"camera_to_base": CAMERA_TO_BASE}, region, cup_mm, params
        )

    def nearest(self, candidates, x_mm, y_mm):
        return min(
            candidates,
            key=lambda candidate: math.hypot(
                candidate["position_base_m"][0] * 1000.0 - x_mm,
                candidate["position_base_m"][1] * 1000.0 - y_mm,
            ),
        )

    def test_six_touching_discs_are_all_found_on_their_pins(self):
        centres = [(125.0 + 29.5 * index, 200.0) for index in range(6)]
        depth = button_scene(centres)
        result = self.detect("six_discs", depth, params={"inner_rise_max_mm": 12})
        self.assertEqual(len(result["candidates"]), 6, result["rejected"])
        for x_mm, y_mm in centres:
            candidate = self.nearest(result["candidates"], x_mm, y_mm)
            offset = math.hypot(
                candidate["position_base_m"][0] * 1000.0 - x_mm,
                candidate["position_base_m"][1] * 1000.0 - y_mm,
            )
            self.assertLessEqual(offset, 1.0)
            self.assertAlmostEqual(candidate["position_base_m"][2] * 1000.0, DISC_TOP_MM, delta=0.5)
        self.assertFalse(result["empty_confirmed"])
        self.assertLess(result["timing_ms"], 1500.0)

        wide = self.detect("six_discs_40", depth, cup_mm=40.0, params={"inner_rise_max_mm": 12})
        self.assertEqual(wide["candidates"], [], wide["rejected"])

    def test_a_disc_on_two_others_is_first_and_a_tilted_one_is_refused(self):
        lower = [(154.4, 202.5), (205.6, 202.5)]
        surfaces = [_floor()]
        for x_mm, y_mm in lower:
            surfaces.append(_disc((x_mm, y_mm)))
            surfaces.append(_pin((x_mm, y_mm), _flat_top))
        # A disc above them, clear of their 12 mm seal ring but inside their
        # 15-20 mm outer ring.  Its low edge is 8 mm above their tops at 4
        # degrees and 5 mm at 15 degrees, so the overlap rises clearly more than
        # 2 mm even after the edge is blurred; a disc resting directly on their
        # rim would rise too little for the outer check to see it.
        upper = (180.0, 220.0)
        top, plane_z = _tilted_disc(upper, 14.0, math.tan(math.radians(4.0)), 0.0)
        surfaces.append(top)
        surfaces.append(_pin(upper, plane_z))
        flat = render(surfaces)
        result = self.detect("stack_4", flat, params={"inner_rise_max_mm": 12})
        self.assertGreaterEqual(len(result["candidates"]), 1)
        best = result["candidates"][0]
        self.assertLessEqual(
            math.hypot(
                best["position_base_m"][0] * 1000.0 - upper[0],
                best["position_base_m"][1] * 1000.0 - upper[1],
            ),
            2.0,
        )
        self.assertAlmostEqual(best["position_base_m"][2] * 1000.0, 14.0, delta=0.6)

        top, plane_z = _tilted_disc(upper, 14.0, math.tan(math.radians(15.0)), 0.0)
        surfaces = [_floor()]
        for x_mm, y_mm in lower:
            surfaces.append(_disc((x_mm, y_mm)))
            surfaces.append(_pin((x_mm, y_mm), _flat_top))
        surfaces.append(top)
        surfaces.append(_pin(upper, plane_z))
        steep = render(surfaces)
        result = self.detect("stack_15", steep, params={"inner_rise_max_mm": 12})
        self.assertEqual(result["candidates"], [], result["rejected"])
        self.assertGreaterEqual(result["rejected"]["tilt"], 1)
        self.assertGreaterEqual(result["rejected"]["outer_rise"], 1)

    def test_an_upside_down_disc_has_no_pin_and_is_refused_or_found(self):
        depth = button_scene([(200.0, 200.0)], pins=False)
        refused = self.detect(
            "back_pin_required", depth, params={"inner_rise_min_mm": 3, "inner_rise_max_mm": 12}
        )
        self.assertEqual(refused["candidates"], [])
        self.assertGreaterEqual(refused["rejected"]["pin_missing"], 1)
        found = self.detect(
            "back_any", depth, params={"inner_rise_min_mm": 0, "inner_rise_max_mm": 12}
        )
        self.assertEqual(len(found["candidates"]), 1)
        self.assertAlmostEqual(
            found["candidates"][0]["position_base_m"][2] * 1000.0, DISC_TOP_MM, delta=0.5
        )

    def test_a_near_box_wall_refuses_the_spot_and_a_far_one_does_not(self):
        centre = (160.0, 200.0)
        near = render([_floor(), _disc(centre), _pin(centre, _flat_top),
                       _wall(179.75)])
        result = self.detect("wall_near", near, params={"inner_rise_max_mm": 12})
        self.assertEqual(result["candidates"], [])
        self.assertGreaterEqual(result["rejected"]["outer_rise"], 1)
        far = render([_floor(), _disc(centre), _pin(centre, _flat_top),
                      _wall(194.75)])
        result = self.detect("wall_far", far, params={"inner_rise_max_mm": 12})
        self.assertEqual(len(result["candidates"]), 1)
        candidate = result["candidates"][0]
        self.assertLessEqual(
            math.hypot(
                candidate["position_base_m"][0] * 1000.0 - centre[0],
                candidate["position_base_m"][1] * 1000.0 - centre[1],
            ),
            1.0,
        )

    def test_a_disc_centred_outside_the_region_is_not_a_candidate(self):
        centre = (250.0, 200.0)
        depth = button_scene([centre])
        # The region ends at base X 235 mm, left of the disc's centre (250 mm).
        border_px = CX + (235.0 - ORIGIN_X_MM) / (CAMERA_MM - DISC_TOP_MM) * FX
        result = self.detect(
            "outside_region",
            depth,
            params={"inner_rise_max_mm": 12},
            region=[0.0, 0.0, border_px / WIDTH, 1.0],
        )
        self.assertEqual(result["candidates"], [])

    def test_a_bare_floor_is_confirmed_empty(self):
        floor = render([_floor()])
        result = self.detect("bare_floor", floor)
        self.assertEqual(result["candidates"], [])
        self.assertTrue(result["empty_confirmed"])
        self.assertFalse(result["uncertain"])

    def test_parameters_are_validated(self):
        depth = render([_floor()])
        for invalid in (
            {"max_tilt_deg": -1},
            {"max_tilt_deg": 31},
            {"inner_rise_max_mm": -0.1},
            {"inner_rise_max_mm": 41},
            {"inner_rise_min_mm": 5, "inner_rise_max_mm": 4},
            {"outer_margin_mm": 31},
            {"inner_rise_min_mm": "3"},
        ):
            with self.assertRaises(BinPickingError) as caught:
                self.detect("invalid", depth, params=invalid)
            self.assertEqual(caught.exception.code, "BIN_PARAMS_INVALID")
        for cup in (0.0, -30.0):
            with self.assertRaises(BinPickingError) as caught:
                self.detect("invalid", depth, cup_mm=cup)
            self.assertEqual(caught.exception.code, "BIN_CUP_DIAMETER_REQUIRED")
        with self.assertRaises(BinPickingError) as caught:
            self.detect("invalid", depth, cup_mm=101.0)
        self.assertEqual(caught.exception.code, "BIN_CUP_DIAMETER_INVALID")

    def test_bundle_and_region_errors_keep_their_rgbd_codes(self):
        with self.assertRaises(RgbdError) as caught:
            detect_bin_parts(
                SCRATCH / "missing_bundle",
                {"camera_to_base": CAMERA_TO_BASE},
                FULL_REGION,
                30.0,
            )
        self.assertEqual(caught.exception.code, "RGBD_BUNDLE_INVALID")
        folder = self.bundle("bad_region", render([_floor()]))
        with self.assertRaises(RgbdError) as caught:
            detect_bin_parts(
                folder, {"camera_to_base": CAMERA_TO_BASE}, [0.9, 0.9, 0.2, 0.2], 30.0
            )
        self.assertEqual(caught.exception.code, "DETECTION_REGION_INVALID")


class CandidateRemainsTests(unittest.TestCase):
    @staticmethod
    def candidate(x_mm, y_mm, z_mm):
        return {"position_base_m": [x_mm / 1000.0, y_mm / 1000.0, z_mm / 1000.0]}

    def test_a_disc_four_millimetres_lower_has_left(self):
        selected = self.candidate(100.0, 100.0, 10.0)
        self.assertFalse(candidate_remains(selected, [self.candidate(100.0, 100.0, 6.0)]))

    def test_the_same_disc_one_millimetre_away_remains(self):
        selected = self.candidate(100.0, 100.0, 10.0)
        self.assertTrue(candidate_remains(selected, [self.candidate(101.0, 100.0, 10.0)]))

    def test_a_disc_far_away_is_not_the_picked_one(self):
        selected = self.candidate(100.0, 100.0, 10.0)
        self.assertFalse(candidate_remains(selected, [self.candidate(120.0, 100.0, 10.0)]))
        self.assertFalse(candidate_remains(selected, []))


class RealCaptureTests(unittest.TestCase):
    """The one capture of the pile, skipped when the folder is absent."""

    REGION = [520 / 1280, 170 / 720, 440 / 1280, 530 / 720]
    BACKS_PX = ((712, 362), (750, 540))

    def capture(self):
        bundle = RECORDINGS / "1e4ecf637fc64254a6e671079879f5e0.rgbd"
        if not bundle.is_dir():
            self.skipTest("the bin-picking capture is absent")
        cell = json.loads((RECORDINGS / "cell_inspect_a.json").read_text(encoding="utf-8"))
        return bundle, {"camera_to_base": cell["inspect_a"]["camera_to_base"]}

    def test_the_pile_is_found_from_the_highest_button_down(self):
        bundle, calibration = self.capture()
        result = detect_bin_parts(
            bundle,
            calibration,
            self.REGION,
            30.0,
            {"inner_rise_min_mm": 3, "inner_rise_max_mm": 12},
        )
        self.assertFalse(result["uncertain"])
        self.assertFalse(result["empty_confirmed"])
        self.assertGreaterEqual(len(result["candidates"]), 8, result["rejected"])
        # Highest lip plane first; spots within 1 mm of a group's top come out
        # by lower lip RMS, as the card orders them.
        by_height = sorted(
            result["candidates"],
            key=lambda candidate: -candidate["position_base_m"][2],
        )
        expected = []
        start = 0
        while start < len(by_height):
            top = by_height[start]["position_base_m"][2]
            end = start
            while end < len(by_height) and by_height[end]["position_base_m"][2] >= top - 0.001:
                end += 1
            expected.extend(
                sorted(by_height[start:end], key=lambda candidate: candidate["lip_rms_mm"])
            )
            start = end
        self.assertEqual(
            [candidate["position_base_m"] for candidate in result["candidates"]],
            [candidate["position_base_m"] for candidate in expected],
        )
        for candidate in result["candidates"]:
            self.assertGreaterEqual(candidate["inner_rise_mm"], 3.0)
            u, v = candidate["centroid_px"]
            for back_u, back_v in self.BACKS_PX:
                self.assertGreater(math.hypot(u - back_u, v - back_v), 8.0)
        print(f"\nreal capture: {len(result['candidates'])} candidates, "
              f"{result['timing_ms']} ms, rejected {result['rejected']}")
        for candidate in result["candidates"]:
            print(
                f"  {candidate['candidate_id']} xy=({candidate['position_base_m'][0]*1000:.1f},"
                f"{candidate['position_base_m'][1]*1000:.1f}) "
                f"z={candidate['position_base_m'][2]*1000:.1f} "
                f"px=({candidate['centroid_px'][0]:.0f},{candidate['centroid_px'][1]:.0f}) "
                f"tilt={candidate['tilt_deg']} rms={candidate['lip_rms_mm']}"
            )


if __name__ == "__main__":
    unittest.main()
