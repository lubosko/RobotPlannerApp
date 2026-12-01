"""Server side of the vision tools, stage 1 (docs/VISION_TOOLS.md).

The worker runs in the camera runtime with OpenCV; here it is replaced by a
fake, so these tests check validation, storage, the teach/test flow, base
positions and the hook into the pick classification.
"""

import unittest
from pathlib import Path
from unittest import mock

from robot_planner.physical import PhysicalRunError
from tests import test_path_commands as base

GPM = {"type": "gpm", "model_id": 2, "search_window": [0.1, 0.1, 0.8, 0.8],
       "params": {"score_min": 60, "angle_deg": [-90, 90], "scale_pct": [95, 105]}}
PART = {"center_px": [320.0, 200.0], "angle_rad": 0.3, "scale": 1.0, "score": 88.0, "model_id": 2,
        "size_px": [100.0, 40.0], "corners_px": [[0, 0], [1, 0], [1, 1], [0, 1]]}


class VisionServiceTests(unittest.TestCase):
    # The Path harness (planner app, command helper), without its own tests.
    setUp = base.PathCommandTests.setUp
    command = base.PathCommandTests.command

    def prepare(self):
        core = base.PathCommandTests.prepare(self)
        self.requests = []
        self.found = [dict(PART)]

        def worker(request):
            self.requests.append(request)
            if request["op"] == "teach_gpm":
                return {"passed": True, "points": 300, "origin_px": [300, 190], "size_px": [120, 60],
                        "outline_px": [], "warning": None}
            if request["op"] == "teach_blob":
                return {"passed": True, "features": {"area_px": 1000},
                        "ranges": {"area_px": [800, 1200], "circularity": [0.7, 1.0]}}
            if request["op"] == "teach_color":
                return {"passed": True, "color": {"hue": 28.0, "saturation": 70.0, "intensity": 180.0,
                                                  "hue_std": 2.0, "sat_std": 3.0, "chromatic_fraction": 0.9}}
            return {"passed": True, "schema": "VisionResult.v1", "time_ms": 50.0, "timed_out": False,
                    "parts": [dict(part) for part in self.found]}

        core._vision_worker = worker
        core.asset_path = lambda id: Path("C:/nowhere") / f"{id}.png"
        return core

    def saved(self, locator=GPM, name="Bracket"):
        return self.command("vision.save", {"name": name, "locator": locator})

    def test_save_fills_defaults_and_keeps_revisions(self):
        self.prepare()
        first = self.saved()
        self.assertEqual(first["revision"], 1)
        params = first["locator"]["params"]
        self.assertEqual((params["score_min"], params["contrast_min"], params["timeout_ms"]), (60, 30, 2000))
        self.assertEqual(params["angle_deg"], [-90, 90])
        second = self.command("vision.save", {"id": first["id"], "base_revision": 1, "name": "B2", "locator": GPM})
        self.assertEqual(second["revision"], 2)
        stale = self.command("vision.save", {"id": first["id"], "base_revision": 1, "name": "B3", "locator": GPM}, 409)
        self.assertEqual(stale["detail"], "STALE_PROFILE")
        listed = self.client.get("/api/v1/profiles/vision_processes").json()
        self.assertEqual([(item["id"], item["revision"]) for item in listed], [(first["id"], 2)])

    def test_invalid_locators_are_refused(self):
        self.prepare()
        for locator in (
            {**GPM, "type": "edge"},
            {**GPM, "search_window": [0.5, 0.5, 0.6, 0.2]},
            {**GPM, "params": {"score_min": 5}},
            {**GPM, "params": {"angle_deg": [30, -30]}},
            {**GPM, "params": {"timeout_ms": True}},
            {"type": "blob", "params": {"threshold_mode": "dual", "threshold": [200, 100]}},
            {"type": "blob", "params": {"polarity": "grey"}},
        ):
            refused = self.command("vision.save", {"name": "X", "locator": locator}, 422)
            self.assertEqual(refused["detail"], "VISION_REQUEST_INVALID", locator)

    def test_the_client_cannot_set_trained(self):
        self.prepare()
        saved = self.saved({**GPM, "trained": {"file": "../../evil.npz"}})
        self.assertNotIn("trained", saved["locator"])

    def test_teach_gpm_stores_the_model_and_survives_a_parameter_save(self):
        core = self.prepare()
        process = self.saved()
        taught = self.command("vision.teach", {
            "id": process["id"], "base_revision": 1, "asset_id": base.ASSET,
            "model_window": {"center_px": [300, 190], "size_px": [120, 60], "angle_rad": 0.0},
            "training_mask": [[310, 180, 10, 10]],
        })
        profile = taught["profile"]
        self.assertEqual(profile["revision"], 2)
        trained = profile["locator"]["trained"]
        self.assertEqual(trained["file"], f"{process['id']}-r2.npz")
        self.assertEqual(trained["points"], 300)
        request = self.requests[-1]
        self.assertEqual(request["op"], "teach_gpm")
        self.assertEqual(request["contrast_min"], 30)
        self.assertTrue(request["model_file"].endswith(trained["file"]))
        self.assertTrue(str(core.data / "vision" / "models") in request["model_file"])
        again = self.command("vision.save", {"id": process["id"], "base_revision": 2, "name": "Bracket",
                                             "locator": {**GPM, "params": {"score_min": 80}}})
        self.assertEqual(again["locator"]["trained"], trained)
        switched = self.command("vision.save", {"id": process["id"], "base_revision": 3, "name": "Bracket",
                                                "locator": {"type": "blob"}})
        self.assertNotIn("trained", switched["locator"])

    def test_teach_blob_sets_the_suggested_ranges(self):
        self.prepare()
        process = self.saved({"type": "blob"})
        taught = self.command("vision.teach", {"id": process["id"], "base_revision": 1,
                                               "asset_id": base.ASSET, "seed_px": [100, 120]})
        params = taught["profile"]["locator"]["params"]
        self.assertEqual(params["area_px"], [800, 1200])
        self.assertEqual(params["circularity"], [0.7, 1.0])
        self.assertIsNone(params["elongation"])

    def test_test_requires_a_trained_gpm_and_returns_parts(self):
        self.prepare()
        process = self.saved()
        refused = self.command("vision.test", {"id": process["id"], "asset_id": base.ASSET}, 409)
        self.assertEqual(refused["detail"], "VISION_PROCESS_NOT_TRAINED")
        blob = self.saved({"type": "blob"}, name="Blob")
        tested = self.command("vision.test", {"id": blob["id"], "asset_id": base.ASSET})
        self.assertEqual(len(tested["result"]["parts"]), 1)
        self.assertEqual(tested["base_positions"], [None])

    def test_a_capture_gives_base_positions_with_the_plate_fit(self):
        core = self.prepare()
        core.asset_path = lambda id: mock.MagicMock(with_suffix=lambda suffix: mock.MagicMock(is_dir=lambda: True))
        captured = self.command("vision.capture", {})
        self.assertEqual(captured["asset_id"], base.ASSET)
        blob = self.saved({"type": "blob"})
        found = {"pixel_px": [320, 200], "position_base_m": [0.5, 0.1, 0.02], "depth_spread_m": 0.001}
        with mock.patch("robot_planner.vision_service.point_from_pixel", return_value=found) as patched:
            tested = self.command("vision.test", {"id": blob["id"], "asset_id": base.ASSET})
        self.assertEqual(patched.call_args.args[2], [320.0, 200.0])
        self.assertEqual(tested["base_positions"], [[0.5, 0.1, 0.02]])

    def test_capture_names_the_cell_of_the_active_workstation(self):
        # Cell trial 2026-11-23: the capture named no cell and was refused
        # with PROFILE_NOT_FOUND; the harness had hidden it by replacing the check.
        core = self.prepare()
        asked = []
        core._ai_at_inspect_a = lambda p: asked.append(p.get("cell_profile_id")) or base.CELL
        core.workstation = lambda: {"id": "ws", "cell_profile_id": "cell"}
        self.command("vision.capture", {})
        self.command("vision.capture", {"cell_profile_id": "other"})
        self.assertEqual(asked, ["cell", "other"])

    def test_archive_hides_the_process_and_the_pick_refuses_it(self):
        core = self.prepare()
        process = self.saved({"type": "blob"})
        self.assertEqual(core._vision_choice({"vision_process_id": process["id"]}),
                         {"id": process["id"], "revision": 1})
        self.command("vision.archive", {"id": process["id"]})
        self.assertEqual(self.client.get("/api/v1/profiles/vision_processes").json(), [])
        with self.assertRaises(Exception) as caught:
            core._vision_choice({"vision_process_id": process["id"]})
        self.assertEqual(caught.exception.code, "VISION_PROCESS_REQUIRED")

    def test_recognition_method_vision_process_is_validated(self):
        core = self.prepare()
        obj = {"id": "part"}
        with self.assertRaises(Exception) as caught:
            core._recognition_method({"method": "vision_process"}, obj)
        self.assertEqual(caught.exception.code, "VISION_PROCESS_REQUIRED")
        gpm = self.saved()
        with self.assertRaises(Exception) as caught:
            core._recognition_method({"method": "vision_process", "vision_process_id": gpm["id"]}, obj)
        self.assertEqual(caught.exception.code, "VISION_PROCESS_NOT_TRAINED")
        blob = self.saved({"type": "blob"})
        self.assertEqual(
            core._recognition_method({"method": "vision_process", "vision_process_id": blob["id"]}, obj),
            "vision_process",
        )

    def test_pick_classification_hands_found_parts_to_the_grip_point_matcher(self):
        core = self.prepare()
        blob = self.saved({"type": "blob"})
        cell = {"inspect_a": {"camera_to_base": base.IDENTITY, "detection_region": [0.1, 0.1, 0.8, 0.8]}}
        classify = core._classify_for_part(cell, "vision_process", {"id": blob["id"], "revision": 1})
        matched = {"matches": [], "uncertain_count": 0, "unmatched_count": 0, "method": "vision_process",
                   "detections": []}
        with mock.patch("robot_planner.vision_service.match_vision_detections", return_value=matched) as patched:
            result = classify({"bundle": "C:/b.rgbd"}, [{"bbox_px": [0, 0, 1, 1]}], {"dimensions_mm": [50, 20, 10]})
        args = patched.call_args.args
        self.assertEqual(args[1], [0.1, 0.1, 0.8, 0.8])
        self.assertEqual(args[2][0]["score"], 0.88)
        self.assertEqual(args[2][0]["center_px"], [320.0, 200.0])
        self.assertEqual(args[4], base.IDENTITY)
        # T-110: the typed object height is no longer handed over.
        self.assertEqual(len(args), 5)
        self.assertEqual(result["method"], "vision_process")
        self.assertEqual(result["vision_process_id"], blob["id"])
        self.assertTrue(self.requests[-1]["image"].endswith("color.png"))
        with self.assertRaises(PhysicalRunError):
            core._classify_for_part(cell, "vision_process", None)({"bundle": "x"}, [], {"dimensions_mm": [1, 1, 1]})


WINDOW = {"center_px": [320, 200], "size_px": [80, 20], "angle_rad": 0.0}
REF = {"center_px": [320, 200], "angle_rad": 0.3, "scale": 1.0}
CHILDREN = [
    {"type": "edge_pair", "name": "Width", "window": WINDOW, "parent_ref": REF,
     "params": {"contrast_min": 25, "length_px": [10, 200]}},
    {"type": "color_sort", "name": "Colour", "window": WINDOW, "parent_ref": REF, "params": {}},
]


def stage2_part(length_px, color_id, invalidated=False, x=320.0):
    return {**PART, "center_px": [x, 200.0], "invalidated": invalidated, "children": [
        {"type": "edge_pair", "name": "Width", "found": True, "length_px": length_px,
         "edge1_px": [280, 200], "edge2_px": [280 + length_px, 200]},
        {"type": "color_sort", "name": "Colour", "found": True, "color_id": color_id},
    ]}


class VisionStage2Tests(unittest.TestCase):
    setUp = VisionServiceTests.setUp
    command = VisionServiceTests.command
    prepare = VisionServiceTests.prepare
    saved = VisionServiceTests.saved

    def with_children(self):
        self.prepare()
        process = self.command("vision.save", {"name": "Chip", "locator": {"type": "blob"},
                                               "child_tools": CHILDREN, "scale_mm_per_px": 0.1})
        taught = self.command("vision.teach_color", {"id": process["id"], "base_revision": 1, "asset_id": base.ASSET,
                                                     "tool": "Colour", "window": WINDOW, "name": "orange"})
        return taught["profile"]

    def test_child_tools_are_validated_and_kept_by_a_locator_save(self):
        profile = self.with_children()
        tools = profile["child_tools"]
        self.assertEqual([tool["name"] for tool in tools], ["Width", "Colour"])
        self.assertEqual(tools[0]["params"]["polarity"], "any")
        self.assertEqual(tools[1]["params"]["hue_tol_deg"], 15)
        self.assertEqual(tools[1]["colors"], [{"id": 1, "name": "orange", "hue": 28.0, "saturation": 70.0,
                                               "intensity": 180.0, "hue_std": 2.0, "sat_std": 3.0}])
        again = self.command("vision.save", {"id": profile["id"], "base_revision": profile["revision"], "name": "Chip",
                                             "locator": {"type": "blob", "params": {"max_parts": 5}}})
        self.assertEqual(again["child_tools"], tools)
        self.assertEqual(again["scale_mm_per_px"], 0.1)
        for children in (
            [dict(CHILDREN[0], name="")],
            [CHILDREN[0], dict(CHILDREN[0])],
            [dict(CHILDREN[0], type="barcode")],
            [dict(CHILDREN[0], params={"polarity": "up"})],
            [dict(CHILDREN[0], window={"center_px": [1, 1], "size_px": [1, 1]})],
        ):
            refused = self.command("vision.save", {"name": "X", "locator": {"type": "blob"},
                                                   "child_tools": children}, 422)
            self.assertEqual(refused["detail"], "VISION_CHILD_TOOL_INVALID", children)

    def test_judgment_is_validated_against_the_tools(self):
        profile = self.with_children()
        good = {"count": [1, 2], "measurements": [{"tool": "Width", "nominal_mm": 4, "minus_mm": 0.2, "plus_mm": 0.2}],
                "colors": [1]}
        saved = self.command("vision.save", {"id": profile["id"], "base_revision": profile["revision"], "name": "Chip",
                                             "locator": {"type": "blob"}, "judgment": good})
        self.assertEqual(saved["judgment"]["colors"], [1])
        for judgment in ({"measurements": [{"tool": "Colour", "nominal_mm": 4}]}, {"colors": [7]}, {"count": [3, 1]}):
            refused = self.command("vision.save", {"id": profile["id"], "base_revision": saved["revision"],
                                                   "name": "Chip", "locator": {"type": "blob"},
                                                   "judgment": judgment}, 422)
            self.assertEqual(refused["detail"], "VISION_JUDGMENT_INVALID", judgment)

    def test_teach_color_retrains_and_refuses_an_unknown_tool(self):
        profile = self.with_children()
        retrained = self.command("vision.teach_color", {"id": profile["id"], "base_revision": profile["revision"],
                                                        "asset_id": base.ASSET, "tool": "Colour", "window": WINDOW,
                                                        "color_id": 1})
        self.assertEqual([c["name"] for c in retrained["profile"]["child_tools"][1]["colors"]], ["orange"])
        self.assertEqual(self.requests[-1]["op"], "teach_color")
        self.assertEqual(self.requests[-1]["params"]["min_saturation_pct"], 10)
        refused = self.command("vision.teach_color", {"id": profile["id"],
                                                      "base_revision": retrained["profile"]["revision"],
                                                      "asset_id": base.ASSET, "tool": "Width", "window": WINDOW}, 404)
        self.assertEqual(refused["detail"], "VISION_COLOR_TOOL_NOT_FOUND")

    def test_find_sends_the_child_tools_and_test_judges_in_millimetres(self):
        profile = self.with_children()
        core = self.app.state.planner
        profile = self.command("vision.save", {
            "id": profile["id"], "base_revision": profile["revision"], "name": "Chip", "locator": {"type": "blob"},
            "judgment": {"measurements": [{"tool": "Width", "nominal_mm": 4.0, "minus_mm": 0.2, "plus_mm": 0.2}],
                         "colors": [1]},
        })
        self.found = [stage2_part(40.0, 1), stage2_part(50.0, 1, x=400.0), stage2_part(40.0, 2, invalidated=True)]
        tested = self.command("vision.test", {"id": profile["id"], "asset_id": base.ASSET})
        self.assertEqual(self.requests[-1]["process"]["child_tools"][0]["name"], "Width")
        parts = tested["result"]["parts"]
        self.assertEqual(parts[0]["measurements"]["Width"], {"length_px": 40.0, "length_mm": 4.0})
        self.assertEqual([p["judgment"]["ok"] for p in parts], [True, False, False])
        self.assertEqual(tested["result"]["judgment"], {"ok": False, "reasons": ["PART_NG"], "count": 2})
        event = [e for e in core.database.events(0, 100000) if e["type"] == "VisionTestRun"][-1]
        self.assertEqual((event["payload"]["ok"], event["payload"]["valid_count"]), (False, 2))

        cell = {"inspect_a": {"camera_to_base": base.IDENTITY}}
        classify = core._classify_for_part(cell, "vision_process", {"id": profile["id"], "revision": profile["revision"]})
        matched = {"matches": [], "uncertain_count": 0, "unmatched_count": 0, "detections": []}
        with mock.patch("robot_planner.vision_service.match_vision_detections", return_value=matched) as patched:
            result = classify({"bundle": "C:/b.rgbd"}, [], {"dimensions_mm": [10, 10, 5]})
        self.assertEqual([d["center_px"] for d in patched.call_args.args[2]], [[320.0, 200.0]])
        self.assertEqual(len(result["vision_rejected"]), 2)
        self.assertFalse(result["vision_judgment"]["ok"])


if __name__ == "__main__":
    unittest.main()
