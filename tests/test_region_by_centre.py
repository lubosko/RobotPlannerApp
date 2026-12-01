"""The detection region selects parts by the centre of their footprint (T-044).

Until T-044 the region was also a cut: the segmentation stopped at its border,
and an object touching that border was flagged ``clipped`` and never picked.  On
2026-10-19 two of three boxes lying across the lower border were left on the
plate although the camera saw them.  The user decided that, as in standard
industrial vision, the region selects which parts matter and everything else is
ignored: a part counts when the centre of its oriented footprint lies inside the
region, and it is measured whole in a window grown around the region.

These tests pin the new rule on synthetic scenes and, when the exported captures
are present, on the recorded captures: each one keeps every match it had before
the change.  The synthetic scenes put the plate at 400 mm with the intrinsics of
the real aligned colour stream and a 15 mm tall part on it, as the T-032 tests
do; at that depth the 60 mm default margin is about 104 pixels.
"""

from __future__ import annotations

import json
import math
import os
import shutil
import unittest
from pathlib import Path

import numpy as np

from robot_planner.physical import PhysicalMoveAll
from robot_planner.rgbd import (
    DETECTION_REGION_MARGIN_MM,
    detect_parts,
    foreground_map,
    propose_obb_labels,
)

ROOT = Path(__file__).resolve().parents[1]
RECORDINGS = ROOT / "recordings" / "preview_debug"
SCRATCH = ROOT / "tmp" / "test_region_by_centre"

WIDTH, HEIGHT = 640, 360
FX = FY = 690.0
CX, CY = WIDTH / 2.0, HEIGHT / 2.0
PLANE_MM = 400
OBJECT_MM = PLANE_MM - 15
# The detector measures a part at the depth of its own top face, so a drawn
# 80 mm part has to use that scale or it would come out short.
PIXEL_MM = OBJECT_MM / FX
CALIBRATION = {"camera_to_base": np.eye(4).tolist()}

# A region that leaves a margin on every side of the image: (224, 72) to
# (416, 288).  At 400 mm the grown window is (120, 0) to (520, 360).
REGION = [0.35, 0.2, 0.3, 0.6]
REGION_X0 = int(REGION[0] * WIDTH)
REGION_Y0 = int(REGION[1] * HEIGHT)
REGION_X1 = int((REGION[0] + REGION[2]) * WIDTH)
REGION_Y1 = int((REGION[1] + REGION[3]) * HEIGHT)
# The same width, but starting at the top of the image, so a part cut by the
# image border can also be seen to be cut by the grown window.
TOP_REGION = [0.35, 0.0, 0.3, 0.8]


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


def rectangle(depth, centre, long_mm, short_mm, degrees=0.0, value=OBJECT_MM):
    """Paint a rotated rectangle at the depth of the part's top face."""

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


def disc(depth, centre, diameter_mm, value=OBJECT_MM):
    y, x = np.indices(depth.shape)
    radius = diameter_mm / 2.0 / PIXEL_MM
    mask = (x - centre[0]) ** 2 + (y - centre[1]) ** 2 <= radius * radius
    depth[mask] = value
    return mask


def block(depth, top, left, height, width, value=OBJECT_MM):
    depth[top : top + height, left : left + width] = value
    return height * width


class SyntheticRegionTests(unittest.TestCase):
    """The selection rule on scenes drawn into a depth frame."""

    def setUp(self):
        SCRATCH.mkdir(parents=True, exist_ok=True)
        self.addCleanup(shutil.rmtree, SCRATCH, ignore_errors=True)

    def detect(self, name, draw, region=REGION):
        folder = SCRATCH / name
        depth = np.full((HEIGHT, WIDTH), PLANE_MM, dtype=np.uint16)
        draw(depth)
        write_bundle(folder, depth)
        return detect_parts(folder, CALIBRATION, region)

    def test_a_part_straddling_the_region_border_is_one_whole_candidate(self):
        # An 80 x 60 mm part centred at x = 240: its centre is inside the region
        # (which starts at x = 224) while more than half of the part lies left
        # of the border.  It has to be one candidate with its true size, not a
        # clipped slice.
        detection = self.detect(
            "straddling",
            lambda depth: rectangle(depth, (240.0, 180.0), 80.0, 60.0, 0.0),
        )
        self.assertEqual(len(detection["candidates"]), 1)
        self.assertEqual(detection["outside_region_count"], 0)
        candidate = detection["candidates"][0]
        self.assertFalse(candidate["clipped"])
        self.assertLess(candidate["bbox_px"][0], REGION_X0)
        self.assertAlmostEqual(candidate["centroid_px"][0], 240.0, delta=1.5)
        self.assertAlmostEqual(candidate["centroid_px"][1], 180.0, delta=1.5)
        self.assertAlmostEqual(candidate["footprint_m"][0] * 1000.0, 80.0, delta=2 * PIXEL_MM)
        self.assertAlmostEqual(candidate["footprint_m"][1] * 1000.0, 60.0, delta=2 * PIXEL_MM)

    def test_a_part_centred_outside_the_region_is_ignored(self):
        # The whole footprint is visible in the grown window (x = 126 .. 234),
        # but its centre at x = 180 lies left of the region's x = 224.  The
        # region does not select it: no candidate, nothing uncertain, and the
        # region counts as empty.
        detection = self.detect(
            "centre-outside",
            lambda depth: rectangle(depth, (180.0, 180.0), 60.0, 40.0, 0.0),
        )
        self.assertEqual(detection["candidates"], [])
        self.assertEqual(detection["outside_region_count"], 1)
        self.assertFalse(detection["uncertain"])
        self.assertTrue(detection["empty_confirmed"])

    def test_a_blob_outside_the_region_does_not_make_the_scene_uncertain(self):
        # A 12 x 12 px object lies in the grown window but left of the region,
        # beside a part that is inside it.  It is big enough to make the scene
        # uncertain when it counts, so this is the rule under test.
        def draw(depth):
            disc(depth, (320.0, 180.0), 40.0)
            block(depth, 114, 150, 12, 12)

        detection = self.detect("blob-outside", draw)
        self.assertEqual(len(detection["candidates"]), 1)
        self.assertGreaterEqual(144, detection["unassigned_blob_limit_pixels"])
        self.assertEqual(detection["largest_unassigned_blob_pixels"], 0)
        self.assertEqual(detection["unassigned_scene_pixels"], 0)
        self.assertFalse(detection["uncertain"])

        # The same scene with the whole image as the region: now the blob is a
        # leftover inside it and the scene is uncertain.
        everything = self.detect(
            "blob-inside", draw, region=[0.0, 0.0, 1.0, 1.0]
        )
        self.assertTrue(everything["uncertain"])
        self.assertGreaterEqual(
            everything["largest_unassigned_blob_pixels"],
            everything["unassigned_blob_limit_pixels"],
        )

    def test_a_part_cut_by_the_image_border_is_still_clipped(self):
        # The region starts at the top of the image here, so a part hanging over
        # the image border is inside the region by its centre but was not seen
        # whole: ``clipped`` keeps that meaning.
        detection = self.detect(
            "image-border",
            lambda depth: rectangle(depth, (300.0, 20.0), 80.0, 60.0, 0.0),
            region=TOP_REGION,
        )
        self.assertEqual(len(detection["candidates"]), 1)
        self.assertEqual(detection["outside_region_count"], 0)
        self.assertTrue(detection["candidates"][0]["clipped"])
        self.assertEqual(detection["clipped_count"], 1)

    def test_the_default_margin_is_the_card_value(self):
        self.assertEqual(DETECTION_REGION_MARGIN_MM, 60.0)
        # The margin follows the depth: the returned pixels agree with the
        # 400 mm plate and the 690 px focal length.
        folder = SCRATCH / "margin"
        depth = np.full((HEIGHT, WIDTH), PLANE_MM, dtype=np.uint16)
        rectangle(depth, (240.0, 180.0), 80.0, 60.0, 0.0)
        write_bundle(folder, depth)
        mapping = foreground_map(
            folder, REGION, margin_mm=DETECTION_REGION_MARGIN_MM
        )
        expected = DETECTION_REGION_MARGIN_MM / 1000.0 * FX / (PLANE_MM / 1000.0)
        self.assertAlmostEqual(mapping["margin_px"][0], expected, delta=1.0)
        self.assertFalse(mapping["plane_fallback"])
        self.assertEqual(mapping["origin"][0], int(math.floor(REGION_X0 - expected)))

    def test_the_proposal_uses_the_same_rule(self):
        # ``propose_obb_labels`` labels the AI dataset crop, which stays the
        # unchanged detection region.  A part centred outside the region gets no
        # proposal; a part centred inside is proposed with its whole size even
        # when it crosses the region border.  The proposal centre is in crop
        # pixels, so the region origin is subtracted.
        outside = SCRATCH / "proposal-outside"
        depth = np.full((HEIGHT, WIDTH), PLANE_MM, dtype=np.uint16)
        rectangle(depth, (180.0, 180.0), 60.0, 40.0, 0.0)
        write_bundle(outside, depth)
        self.assertEqual(propose_obb_labels(outside, REGION), [])

        straddling = SCRATCH / "proposal-straddling"
        depth = np.full((HEIGHT, WIDTH), PLANE_MM, dtype=np.uint16)
        rectangle(depth, (240.0, 180.0), 80.0, 60.0, 0.0)
        write_bundle(straddling, depth)
        proposals = propose_obb_labels(straddling, REGION)
        self.assertEqual(len(proposals), 1)
        proposal = proposals[0]
        self.assertFalse(proposal["clipped"])
        self.assertAlmostEqual(proposal["size_px"][0], 80.0 / PIXEL_MM, delta=2.0)
        self.assertAlmostEqual(proposal["size_px"][1], 60.0 / PIXEL_MM, delta=2.0)
        self.assertAlmostEqual(proposal["center_px"][0], 240.0 - REGION_X0, delta=1.5)
        self.assertAlmostEqual(proposal["center_px"][1], 180.0 - REGION_Y0, delta=1.5)
        # The crop is the unchanged region: the label can reach outside it for a
        # part whose centre is inside, and the report says so.
        self.assertLess(min(corner[0] for corner in proposal["corners_px"]), 0.0)

    def test_a_plane_that_fails_on_the_grown_window_falls_back_to_the_region(self):
        # Outside the plain region the depth is unstructured, so no plane in the
        # grown window reaches the RANSAC share; the plain region is flat plate
        # and succeeds.  The plane must then be fitted on the plain region and
        # the whole grown window segmented with it, and the result must say so.
        folder = SCRATCH / "plane-fallback"
        noise = np.random.default_rng(7).integers(200, 600, (HEIGHT, WIDTH))
        depth = noise.astype(np.uint16)
        depth[REGION_Y0:REGION_Y1, REGION_X0:REGION_X1] = PLANE_MM
        write_bundle(folder, depth)
        detection = detect_parts(folder, CALIBRATION, REGION)
        self.assertTrue(detection["plane_fallback"])
        self.assertEqual(detection["plane_region"], "region")
        self.assertAlmostEqual(
            detection["plane_depth_m"], PLANE_MM / 1000.0, places=6
        )


class RecordedMatchTests(unittest.TestCase):
    """Every recorded capture keeps the matches it had before T-044."""

    # The candidate ids that were matches before the change, exactly as
    # ``tests/test_size_from_samples.py`` records them for T-037.
    BASELINE = {
        "be897deac0d94ffe9c451af989d08deb": {
            "candidate-1", "candidate-2", "candidate-3", "candidate-5",
        },
        "15280a9d5f464174a84f8a518ee6f66b": {
            "candidate-1", "candidate-2", "candidate-3", "candidate-5",
        },
        "e8119e461e7f4b84bb639fe36addc2c9": set(),
        "d7a8edf8ff96406984304c1f3e343624": {"candidate-2"},
    }

    def setUp(self):
        SCRATCH.mkdir(parents=True, exist_ok=True)
        self.addCleanup(shutil.rmtree, SCRATCH, ignore_errors=True)

    @staticmethod
    def _link(source: Path, target: Path):
        target.parent.mkdir(parents=True, exist_ok=True)
        try:
            os.link(source, target)
        except OSError:
            shutil.copy2(source, target)

    def classify(self, name):
        """Detection and classification of one capture, skipped when absent."""

        folder = RECORDINGS / name
        bundle = folder / f"{name}.rgbd"
        if not bundle.is_dir():
            self.skipTest(f"recorded capture {name} is absent")
        profile = json.loads((folder / "part_profile.json").read_text(encoding="utf-8"))
        cell = json.loads((folder / "cell_inspect_a.json").read_text(encoding="utf-8"))
        detection = detect_parts(
            bundle, {"camera_to_base": cell["camera_to_base"]}, cell["detection_region"]
        )
        # The live data directory keeps the depth of every camera sample next to
        # it; the export holds no such bundles, so the capture bundle of the
        # same place stands in, exactly as the T-037 tests do.
        scratch = SCRATCH / name
        capture = scratch / f"{name}.rgbd"
        for file in ("color.png", "depth_raw.npy", "report.json"):
            self._link(bundle / file, capture / file)
        for sample in profile["samples"]:
            asset_id = sample["asset_id"]
            self._link(folder / f"sample-{asset_id}.png", scratch / f"{asset_id}.png")
            own = folder / f"sample-{asset_id}.rgbd"
            source = own if own.is_dir() else bundle
            for file in ("depth_raw.npy", "report.json"):
                self._link(source / file, scratch / f"{asset_id}.rgbd" / file)
        asset = {"asset_id": name, "bundle": capture, "capture": {"aligned": True}}
        return PhysicalMoveAll._classify_candidates(asset, detection["candidates"], profile)

    def test_every_previous_match_is_still_a_match(self):
        for name, expected in self.BASELINE.items():
            classification = self.classify(name)
            observed = {match["candidate_id"] for match in classification["matches"]}
            self.assertTrue(
                expected.issubset(observed),
                f"{name}: expected matches {sorted(expected)}, got {sorted(observed)}",
            )

    def test_no_capture_reports_a_clipped_region_border_part(self):
        # The three parts of d7a8ed that shared the region's left border were
        # clipped before T-044; they are whole now.  The 1825078a capture has
        # three parts across the lower border, the incident that started the
        # task: all of them are whole and all their centres are inside.  Every
        # exported capture is checked, not only the baseline ones.
        found = [
            folder for folder in sorted(RECORDINGS.glob("*"))
            if (folder / f"{folder.name}.rgbd").is_dir()
        ]
        if not found:
            self.skipTest("the exported captures are absent")
        for folder in found:
            name = folder.name
            bundle = folder / f"{name}.rgbd"
            cell = json.loads((folder / "cell_inspect_a.json").read_text(encoding="utf-8"))
            detection = detect_parts(
                bundle,
                {"camera_to_base": cell["camera_to_base"]},
                cell["detection_region"],
            )
            self.assertEqual(detection["clipped_count"], 0, name)


if __name__ == "__main__":
    unittest.main()
