"""The objects.measure_limits command: measurement, labels and the audit (T-051).

The command measures captures the operator already took, labels them, and
suggests the part's limits.  These tests use the recorded relay export
``recordings/preview_debug/ed4807e2*`` when it is present and skip otherwise,
the way the other recorded tests do.  Nothing here talks to the camera, the
controller or the robot.
"""

from __future__ import annotations

import json
import shutil
import unittest
from pathlib import Path
from uuid import uuid4

import numpy as np
from fastapi.testclient import TestClient

from robot_planner.api import create_app

ROOT = Path(__file__).resolve().parents[1]
RECORDINGS = ROOT / "recordings" / "preview_debug"
# The sandbox refuses the OS temporary directory, the way it does for the rest
# of the suite; the scratch folder lives inside the project.
SCRATCH = ROOT / "tmp" / "test_measure_limits_command"
NAME = "ed4807e278c441078bdf05adb9b52273"


class MeasureLimitsCommandTests(unittest.TestCase):
    def setUp(self):
        SCRATCH.mkdir(parents=True, exist_ok=True)
        self.directory = SCRATCH / uuid4().hex
        self.directory.mkdir()
        self.addCleanup(shutil.rmtree, self.directory, ignore_errors=True)
        self.app = create_app(self.directory, interval=0.01)
        self.client = TestClient(self.app, client=("127.0.0.1", 50051))
        # robot_models stages a new model in a plain folder since 2026-11-26,
        # so the old WritableTemporaryDirectory stand-in is no longer needed.
        self.client.__enter__()
        self.addCleanup(self.client.__exit__, None, None, None)
        credentials = {"username": "technician", "password": "test-password-123"}
        self.client.post("/api/v1/setup", json=credentials).raise_for_status()
        login = self.client.post("/api/v1/login", json=credentials).json()
        self.client.headers.update(
            {"x-client-id": str(uuid4()), "x-csrf-token": login["csrf"]}
        )
        self.command("control.acquire")
        self.core = self.app.state.planner

        folder = RECORDINGS / NAME
        if not (folder / f"{NAME}.rgbd").is_dir():
            self.skipTest(f"recorded capture {NAME} is absent")
        self.folder = folder
        self.assets = self.core.data / "assets"
        self.assets.mkdir(parents=True, exist_ok=True)
        shutil.copytree(folder / f"{NAME}.rgbd", self.assets / f"{NAME}.rgbd")
        shutil.copy2(
            folder / f"{NAME}.rgbd" / "color.png", self.assets / f"{NAME}.png"
        )
        self.recorded = json.loads(
            (folder / "part_profile.json").read_text(encoding="utf-8")
        )
        self.cell_inspect = json.loads(
            (folder / "cell_inspect_a.json").read_text(encoding="utf-8")
        )
        for sample in self.recorded["samples"]:
            asset_id = sample["asset_id"]
            shutil.copy2(folder / f"sample-{asset_id}.png", self.assets / f"{asset_id}.png")
            shutil.copytree(
                folder / f"sample-{asset_id}.rgbd", self.assets / f"{asset_id}.rgbd"
            )
        joints = [0.0] * len(self.core.joints)
        inspect = {
            "joint_positions": joints,
            "detection_region": self.cell_inspect["detection_region"],
            "camera_to_base": self.cell_inspect["camera_to_base"],
        }
        self.cell = self.command(
            "profiles.save",
            {
                "kind": "cells",
                "name": "recorded cell",
                "inspect_a": inspect,
                "inspect_b": inspect,
                "safe_home": joints,
                "above_b": joints,
            },
        )
        self.object = self.command("profiles.save", self.object_params())

    def object_params(self, **overrides):
        params = {
            "kind": "objects",
            "name": self.recorded["name"],
            "dimensions_mm": self.recorded["dimensions_mm"],
            "tolerances_mm": self.recorded["tolerances_mm"],
            "samples": [
                {"asset_id": sample["asset_id"], "roi": sample["roi"]}
                for sample in self.recorded["samples"]
            ],
            "orientations": self.recorded.get("orientations", "flat"),
            "confidence_min": self.recorded["confidence_min"],
            "size_tolerance_mm": {"footprint": 4.0, "height": 4.0},
            "limits_source": {
                "measured_ns": 1791832400000000000,
                "asset_ids": [NAME],
                "part_count": 2,
                "not_part_count": 0,
            },
        }
        params.update(overrides)
        return params

    def command(self, action, params=None, expected=200):
        revision = self.client.get("/api/v1/state").json()["revision"]
        response = self.client.post(
            "/api/v1/commands",
            json={
                "request_id": str(uuid4()),
                "expected_revision": revision,
                "action": action,
                "params": params or {},
            },
        )
        self.assertEqual(response.status_code, expected, response.text)
        return response.json()

    def measure(self, labels=None, asset_ids=None, revision=None, expected=200):
        return self.command(
            "objects.measure_limits",
            {
                "object_id": self.object["id"],
                "revision": self.object["revision"] if revision is None else revision,
                "cell_profile_id": self.cell["id"],
                "asset_ids": asset_ids or [NAME],
                "labels": labels or {},
            },
            expected,
        )

    def candidates(self, labels=None):
        result = self.measure(labels)
        return [candidate for asset in result["assets"] for candidate in asset["candidates"]]

    def test_the_saved_profile_keeps_the_measured_fields(self):
        self.assertEqual(self.object["size_tolerance_mm"], {"footprint": 4.0, "height": 4.0})
        self.assertEqual(self.object["limits_source"]["asset_ids"], [NAME])
        self.assertEqual(self.object["limits_source"]["part_count"], 2)
        self.assertEqual(self.object["status"], "draft")

    def test_the_profile_save_refuses_invalid_measured_fields(self):
        cases = (
            ({"size_tolerance_mm": {"footprint": 0.5, "height": 4.0}}, 422, "INVALID_NUMBER"),
            ({"size_tolerance_mm": {"footprint": 4.0, "height": 51.0}}, 422, "INVALID_NUMBER"),
            ({"size_tolerance_mm": {"footprint": 4.0}}, 422, "SIZE_TOLERANCE_INVALID"),
            (
                {
                    "limits_source": {
                        "measured_ns": 1,
                        "asset_ids": [NAME],
                        "part_count": -1,
                        "not_part_count": 0,
                    }
                },
                422,
                "LIMITS_SOURCE_INVALID",
            ),
            (
                {
                    "limits_source": {
                        "measured_ns": 1,
                        "asset_ids": [],
                        "part_count": 1,
                        "not_part_count": 0,
                    }
                },
                422,
                "LIMITS_SOURCE_INVALID",
            ),
        )
        for overrides, status, code in cases:
            params = self.object_params(**overrides)
            params["id"] = self.object["id"]
            params["base_revision"] = self.object["revision"]
            self.assertEqual(
                self.command("profiles.save", params, status)["detail"], code
            )

    def test_the_measured_bands_are_used_by_the_classifier(self):
        result = self.measure()
        asset = result["assets"][0]
        self.assertEqual(asset["size_source"], "samples")
        self.assertEqual(asset["error"], None)
        self.assertTrue(asset["image_width"])
        self.assertTrue(asset["image_height"])
        group = asset["size_groups"][0]
        footprint = group["size_band_footprint_mm"]
        self.assertAlmostEqual(footprint[0][1] - footprint[0][0], 8.0)
        self.assertAlmostEqual(footprint[1][1] - footprint[1][0], 8.0)
        height = group["size_band_height_mm"]
        self.assertAlmostEqual(height[1] - height[0], 8.0)

    def test_candidates_carry_the_outline_the_measures_and_a_plain_answer(self):
        result = self.measure()
        json.dumps(result, allow_nan=False)
        asset = result["assets"][0]
        self.assertTrue(asset["candidates"])
        for candidate in asset["candidates"]:
            self.assertEqual(len(candidate["outline_px"]), 4)
            self.assertEqual(len(candidate["bbox_px"]), 4)
            for measure in (
                "footprint_short_mm",
                "footprint_long_mm",
                "disc_mm",
                "height_mm",
                "score",
            ):
                self.assertIn(measure, candidate["measures"])
        # The recorded relay's three whole candidates are the parts; a clipped
        # one, if the export holds any, has no readings and is not labelled.
        whole = [candidate for candidate in asset["candidates"] if not candidate["clipped"]]
        self.assertEqual(len(whole), 3)
        for candidate in whole:
            self.assertTrue(candidate["size_ok"], candidate["candidate_id"])

    def test_all_candidates_labelled_as_parts_gives_the_suggestion(self):
        base = self.measure()
        whole = [
            candidate
            for asset in base["assets"]
            for candidate in asset["candidates"]
            if not candidate["clipped"]
        ]
        labels = {NAME: {candidate["candidate_id"]: "part" for candidate in whole}}
        result = self.measure(labels)
        suggestion = result["suggestion"]
        self.assertEqual(suggestion["part_count"], len(whole))
        self.assertEqual(suggestion["not_part_count"], 0)
        self.assertEqual(suggestion["measured_count"], len(whole))
        self.assertGreaterEqual(suggestion["accepted"]["parts"], len(whole) - 1)
        self.assertIsNotNone(suggestion["suggested"]["footprint_mm"])
        self.assertIsNotNone(suggestion["suggested"]["height_mm"])
        self.assertIsNotNone(suggestion["suggested"]["score_min"])
        # The card asks for the measures and the suggestion of one export.
        print(
            json.dumps(
                {
                    "asset_id": NAME,
                    "candidates": [
                        {
                            "candidate_id": candidate["candidate_id"],
                            "footprint_mm": candidate["footprint_mm"],
                            "disc_mm": candidate["footprint_diameter_mm"],
                            "height_mm": (candidate["dimensions_mm"] or [None, None, None])[2],
                            "score": candidate["score"],
                            "verdict": candidate["verdict"],
                            "measures": candidate["measures"],
                        }
                        for candidate in whole
                    ],
                    "suggestion": suggestion,
                },
                indent=2,
            )
        )

    def test_a_stale_revision_is_refused(self):
        response = self.measure(revision=self.object["revision"] + 1, expected=409)
        self.assertEqual(response["detail"], "STALE_PROFILE")

    def test_an_asset_without_depth_is_refused(self):
        asset_id = uuid4().hex
        shutil.copy2(self.assets / f"{NAME}.png", self.assets / f"{asset_id}.png")
        response = self.measure(asset_ids=[NAME, asset_id], expected=404)
        self.assertEqual(response["detail"], "DEPTH_NOT_AVAILABLE")

    def test_labels_are_counted_and_the_event_is_written(self):
        base = self.measure()
        whole = [
            candidate
            for asset in base["assets"]
            for candidate in asset["candidates"]
            if not candidate["clipped"]
        ]
        self.assertGreaterEqual(len(whole), 3)
        labels = {
            NAME: {
                whole[0]["candidate_id"]: "part",
                whole[1]["candidate_id"]: "part",
                whole[2]["candidate_id"]: "not_part",
            }
        }
        result = self.measure(labels)
        self.assertEqual(result["suggestion"]["part_count"], 2)
        self.assertEqual(result["suggestion"]["not_part_count"], 1)
        events = [
            event
            for event in self.core.database.events(0, 100000)
            if event["type"] == "ObjectLimitsMeasured"
        ]
        self.assertTrue(events)
        payload = events[-1]["payload"]
        self.assertEqual(payload["object_id"], self.object["id"])
        self.assertEqual(payload["object_revision"], self.object["revision"])
        self.assertEqual(payload["asset_ids"], [NAME])
        self.assertEqual(payload["part_count"], 2)
        self.assertEqual(payload["not_part_count"], 1)
        self.assertIn("suggestion", payload)

    def test_a_detector_refusal_is_reported_for_that_asset_only(self):
        # A capture with no valid depth refuses with its own code while the
        # recorded one still measures.
        bad_id = "b" * 32
        shutil.copy2(self.assets / f"{NAME}.png", self.assets / f"{bad_id}.png")
        shutil.copytree(self.assets / f"{NAME}.rgbd", self.assets / f"{bad_id}.rgbd")
        np.save(
            self.assets / f"{bad_id}.rgbd" / "depth_raw.npy",
            np.zeros((720, 1280), dtype=np.uint16),
        )
        result = self.measure(asset_ids=[NAME, bad_id])
        by_id = {asset["asset_id"]: asset for asset in result["assets"]}
        self.assertIsNone(by_id[NAME]["error"])
        self.assertTrue(by_id[NAME]["candidates"])
        self.assertEqual(by_id[bad_id]["error"], "RGBD_DEPTH_EMPTY")
        self.assertEqual(by_id[bad_id]["candidates"], [])
        json.dumps(result, allow_nan=False)


if __name__ == "__main__":
    unittest.main()
