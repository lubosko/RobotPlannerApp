"""Label proposals from depth: the oriented rectangle of every detected object (T-039).

The dataset for the AI vision model is labelled with YOLO OBB lines drawn into
the colour image cropped to the detection region.  ``propose_obb_labels`` gives
the rectangle from the same depth segmentation the classic method uses, so the
operator confirms a proposal instead of drawing it.

The synthetic scenes put the plate at 400 mm with the intrinsics of the real
aligned colour stream and a 15 mm tall part on it, exactly as
``tests/test_oriented_footprint.py`` does; the tests over
``recordings/preview_debug`` skip themselves when the exported captures are
absent.
"""

from __future__ import annotations

import json
import math
import shutil
import unittest
from pathlib import Path

import numpy as np

from robot_planner.rgbd import detect_parts, propose_obb_labels

ROOT = Path(__file__).resolve().parents[1]
RECORDINGS = ROOT / "recordings" / "preview_debug"
SCRATCH = ROOT / "tmp" / "test_obb_labels"

WIDTH, HEIGHT = 640, 360
FX = FY = 690.0
CX, CY = WIDTH / 2.0, HEIGHT / 2.0
PLANE_MM = 400
OBJECT_MM = PLANE_MM - 15
# The detector measures a part at the depth of its own top face, so the drawing
# has to use that scale or a drawn 120 mm part would come out short.
PIXEL_MM = OBJECT_MM / FX
CALIBRATION = {"camera_to_base": np.eye(4).tolist()}
FULL_REGION = [0.0, 0.0, 1.0, 1.0]
# A window that is not the whole image, to check the crop coordinates.  It
# leaves the plate the majority of the window: the detector fits the support
# plane on the region itself, so a part covering most of a small window would
# become the plane and stop being foreground.
INNER_REGION = [0.1, 0.1, 0.8, 0.8]
INNER_ORIGIN = (64, 36)


def write_bundle(folder, depth):
    """A minimal aligned bundle: raw depth in millimetres plus its report."""

    folder.mkdir(parents=True, exist_ok=True)
    np.save(folder / "depth_raw.npy", np.asarray(depth, dtype=np.uint16))
    (folder / "report.json").write_text(
        json.dumps(
            {
                "depth": {"scale_mm": 1.0},
                "projection_intrinsic": {"fx": FX, "fy": FY, "cx": CX, "cy": CY},
            }
        ),
        encoding="utf-8",
    )
    return folder


def rectangle(depth, centre, long_mm, short_mm, degrees, value=OBJECT_MM):
    """Paint a rotated rectangle; returns its pixel mask."""

    y, x = np.indices(depth.shape)
    dx = x - centre[0]
    dy = y - centre[1]
    angle = math.radians(degrees)
    along = dx * math.cos(angle) + dy * math.sin(angle)
    across = -dx * math.sin(angle) + dy * math.cos(angle)
    mask = (np.abs(along) <= long_mm / 2.0 / PIXEL_MM) & (
        np.abs(across) <= short_mm / 2.0 / PIXEL_MM
    )
    depth[mask] = value
    return mask


def drawn_corners(centre, long_mm, short_mm, degrees):
    """The four corners of the drawn rectangle, in image pixels."""

    half_long = long_mm / 2.0 / PIXEL_MM
    half_short = short_mm / 2.0 / PIXEL_MM
    angle = math.radians(degrees)
    along = np.array([math.cos(angle), math.sin(angle)])
    across = np.array([-math.sin(angle), math.cos(angle)])
    base = np.array(centre, dtype=float)
    return [
        base + along * half_long + across * half_short,
        base + along * half_long - across * half_short,
        base - along * half_long - across * half_short,
        base - along * half_long + across * half_short,
    ]


def nearest_corner_error(proposal, wanted):
    """Worst distance from a drawn corner to the closest proposed corner."""

    observed = [np.asarray(corner, dtype=float) for corner in proposal["corners_px"]]
    return max(
        min(float(np.linalg.norm(corner - target)) for corner in observed)
        for target in wanted
    )


class SyntheticProposalTests(unittest.TestCase):
    """Exact expectations on scenes written into the scratch folder."""

    def setUp(self):
        SCRATCH.mkdir(parents=True, exist_ok=True)
        self.addCleanup(shutil.rmtree, SCRATCH, ignore_errors=True)

    def scene(self, draw):
        depth = np.full((HEIGHT, WIDTH), PLANE_MM, dtype=np.uint16)
        draw(depth)
        return depth

    def propose(self, name, draw, region=FULL_REGION):
        folder = write_bundle(SCRATCH / name, self.scene(draw))
        return propose_obb_labels(folder, region)

    def test_a_rectangle_at_0_30_and_90_degrees_gives_its_corners(self):
        # A 120 x 90 mm part is about 215 x 161 px at this depth, so the
        # rasterised staircase costs well under the one pixel the card allows.
        for degrees in (0.0, 30.0, 90.0):
            with self.subTest(degrees=degrees):
                proposals = self.propose(
                    f"angle-{degrees:g}",
                    lambda depth, angle=degrees: rectangle(
                        depth, (300.0, 180.0), 120.0, 90.0, angle
                    ),
                )
                self.assertEqual(len(proposals), 1)
                proposal = proposals[0]
                wanted = drawn_corners((300.0, 180.0), 120.0, 90.0, degrees)
                self.assertLess(nearest_corner_error(proposal, wanted), 1.0)
                # The size and the direction come from the same rectangle.
                self.assertAlmostEqual(proposal["size_px"][0], 120.0 / PIXEL_MM, delta=1.5)
                self.assertAlmostEqual(proposal["size_px"][1], 90.0 / PIXEL_MM, delta=1.5)
                difference = (
                    math.degrees(proposal["angle_rad"]) - degrees + 90.0
                ) % 180.0 - 90.0
                self.assertLess(abs(difference), 1.0)
                self.assertFalse(proposal["clipped"])

    def test_the_proposal_is_relative_to_the_detection_region(self):
        # The part sits in the middle of the image, which is 64, 36 inside the
        # inner region; a proposal in full-image pixels would be off by exactly
        # that origin.
        proposals = self.propose(
            "inner-region",
            lambda depth: rectangle(depth, (320.0, 180.0), 120.0, 90.0, 30.0),
            region=INNER_REGION,
        )
        self.assertEqual(len(proposals), 1)
        proposal = proposals[0]
        self.assertAlmostEqual(proposal["center_px"][0], 320.0 - INNER_ORIGIN[0], delta=1.5)
        self.assertAlmostEqual(proposal["center_px"][1], 180.0 - INNER_ORIGIN[1], delta=1.5)
        wanted = drawn_corners((320.0, 180.0), 120.0, 90.0, 30.0)
        for corner in wanted:
            corner[0] -= INNER_ORIGIN[0]
            corner[1] -= INNER_ORIGIN[1]
        self.assertLess(nearest_corner_error(proposal, wanted), 1.0)

    def test_an_object_across_the_region_border_is_measured_whole(self):
        # T-044 replaced the old rule, which cut the segmentation at the region
        # border and flagged this part as clipped.  The part's centre (x = 150)
        # lies inside the inner region (64 .. 576), so it is one whole object
        # now: the proposal has its true size and is not clipped.
        proposals = self.propose(
            "region-border",
            lambda depth: rectangle(depth, (150.0, 180.0), 120.0, 90.0, 0.0),
            region=INNER_REGION,
        )
        self.assertEqual(len(proposals), 1)
        proposal = proposals[0]
        self.assertFalse(proposal["clipped"])
        self.assertAlmostEqual(proposal["size_px"][0], 120.0 / PIXEL_MM, delta=1.5)
        self.assertAlmostEqual(proposal["size_px"][1], 90.0 / PIXEL_MM, delta=1.5)
        self.assertAlmostEqual(proposal["center_px"][0], 150.0 - INNER_ORIGIN[0], delta=1.5)

    def test_every_detected_object_gets_one_proposal(self):
        def draw(depth):
            rectangle(depth, (200.0, 180.0), 80.0, 65.0, 0.0)
            rectangle(depth, (470.0, 180.0), 80.0, 65.0, 45.0)

        folder = write_bundle(SCRATCH / "two-parts", self.scene(draw))
        detection = detect_parts(folder, CALIBRATION, FULL_REGION)
        proposals = propose_obb_labels(folder, FULL_REGION)
        self.assertEqual(len(detection["candidates"]), 2)
        self.assertEqual(len(proposals), 2)
        centres = sorted(tuple(proposal["center_px"]) for proposal in proposals)
        self.assertLess(abs(centres[0][0] - 200.0), 2.0)
        self.assertLess(abs(centres[1][0] - 470.0), 2.0)


class RecordedProposalTests(unittest.TestCase):
    """The exported captures: one proposal per candidate of the same detector."""

    def captures(self):
        found = []
        if not RECORDINGS.is_dir():
            self.skipTest("the exported captures are absent")
        for folder in sorted(path for path in RECORDINGS.iterdir() if path.is_dir()):
            bundle = folder / f"{folder.name}.rgbd"
            if bundle.is_dir():
                found.append((folder.name, folder, bundle))
        if not found:
            self.skipTest("the exported captures are absent")
        return found

    def test_every_capture_has_one_proposal_per_candidate(self):
        for name, folder, bundle in self.captures():
            with self.subTest(capture=name):
                cell = json.loads(
                    (folder / "cell_inspect_a.json").read_text(encoding="utf-8")
                )
                detection = detect_parts(
                    bundle,
                    {"camera_to_base": cell["camera_to_base"]},
                    cell["detection_region"],
                )
                proposals = propose_obb_labels(bundle, cell["detection_region"])
                self.assertEqual(len(proposals), len(detection["candidates"]))
                self.assertEqual(
                    sum(1 for proposal in proposals if proposal["clipped"]),
                    detection["clipped_count"],
                )

    def test_the_proposal_centre_is_the_candidate_centre(self):
        # ``detect_parts`` reads the centre of the enclosing rectangle in metres
        # and this proposal reads it in pixels; on the same silhouette the two
        # have to land on the same pixel, and matching by nearest centre makes
        # the comparison independent of the order the candidates are sorted in.
        for name, folder, bundle in self.captures():
            with self.subTest(capture=name):
                cell = json.loads(
                    (folder / "cell_inspect_a.json").read_text(encoding="utf-8")
                )
                region = cell["detection_region"]
                detection = detect_parts(
                    bundle, {"camera_to_base": cell["camera_to_base"]}, region
                )
                proposals = propose_obb_labels(bundle, region)
                raw = np.load(bundle / "depth_raw.npy")
                height, width = raw.shape
                x0, y0 = int(region[0] * width), int(region[1] * height)
                left = [
                    [candidate["centroid_px"][0] - x0, candidate["centroid_px"][1] - y0]
                    for candidate in detection["candidates"]
                ]
                for proposal in proposals:
                    distance = min(
                        math.dist(proposal["center_px"], centre) for centre in left
                    )
                    self.assertLess(distance, 1.0, f"{name} {proposal['center_px']}")


if __name__ == "__main__":
    unittest.main()
