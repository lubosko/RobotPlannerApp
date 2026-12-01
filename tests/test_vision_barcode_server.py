"""Stage 3 on the server: reader process, barcode tools and code judgment (docs/VISION_TOOLS.md)."""

import unittest

from robot_planner.vision_judgment import add_measurements, judge
from tests import test_path_commands as base
from tests import test_vision_service as service

WINDOW = {"center_px": [640, 360], "size_px": [400, 160], "angle_rad": 0.0}
LABEL = {"type": "barcode_1d", "name": "Label", "window": WINDOW, "parent_ref": None,
         "params": {"formats": ["ean_upc", "code128"]}}
MATRIX = {"type": "barcode_2d", "name": "Matrix", "window": WINDOW, "parent_ref": None,
          "params": {"formats": ["qr", "data_matrix"], "try_rotate": False}}


def reader_part(label=None, matrix=None):
    def child(name, kind, text):
        return {"type": kind, "name": name, "found": text is not None, "text": text,
                "format": "Code128" if kind == "barcode_1d" else "DataMatrix"}
    return {"center_px": [640.0, 360.0], "reader": True, "children": [
        child("Label", "barcode_1d", label), child("Matrix", "barcode_2d", matrix)]}


class CodeJudgmentTests(unittest.TestCase):
    def judged(self, part, codes, locator="reader", count=None):
        process = {"locator": {"type": locator}, "child_tools": [LABEL, MATRIX],
                   "judgment": {"count": count, "measurements": [], "colors": None, "codes": codes}}
        return judge(process, add_measurements(process, {"parts": [part]}, None))

    def test_codes_are_listed_per_part(self):
        result = self.judged(reader_part("RP-0001", None), [])
        self.assertEqual(result["parts"][0]["codes"], {"Label": {"text": "RP-0001", "format": "Code128"},
                                                       "Matrix": {"text": None, "format": None}})
        self.assertTrue(result["judgment"]["ok"])

    def test_any_exact_and_regex(self):
        rules = [{"tool": "Label", "mode": "regex", "value": "RP-[0-9]{4}"},
                 {"tool": "Matrix", "mode": "exact", "value": "LOT-7"}]
        self.assertTrue(self.judged(reader_part("RP-0001", "LOT-7"), rules)["judgment"]["ok"])
        result = self.judged(reader_part("RP-01", "LOT-8"), rules)
        self.assertEqual(result["parts"][0]["judgment"]["reasons"], ["CODE_MISMATCH"])
        result = self.judged(reader_part(None, "LOT-7"), [{"tool": "Label", "mode": "any", "value": None}])
        self.assertEqual(result["parts"][0]["judgment"]["reasons"], ["CODE_NOT_READ"])
        self.assertEqual(result["judgment"]["reasons"], ["PART_NG"])

    def test_a_reader_ignores_the_count(self):
        self.assertTrue(self.judged(reader_part("x"), [], count=[2, 3])["judgment"]["ok"])
        self.assertEqual(self.judged(reader_part("x"), [], locator="blob", count=[2, 3])["judgment"]["reasons"],
                         ["COUNT_LOW"])


class ReaderProcessTests(unittest.TestCase):
    setUp = service.VisionServiceTests.setUp
    command = service.VisionServiceTests.command
    prepare = service.VisionServiceTests.prepare

    def reader(self, **extra):
        return self.command("vision.save", {"name": "Labels", "locator": {"type": "reader", "params": {"x": 1}},
                                            "child_tools": [LABEL, MATRIX], **extra})

    def test_reader_saves_without_parent_and_cannot_be_taught_or_picked(self):
        core = self.prepare()
        process = self.reader()
        self.assertEqual(process["locator"]["params"], {})
        self.assertIsNone(process["child_tools"][0]["parent_ref"])
        self.assertEqual(process["child_tools"][0]["params"],
                         {"formats": ["ean_upc", "code128"], "try_rotate": True, "try_downscale": True})
        self.assertEqual(process["child_tools"][1]["params"]["formats"], ["data_matrix", "qr"])
        refused = self.command("vision.teach", {"id": process["id"], "base_revision": 1, "asset_id": base.ASSET,
                                                "seed_px": [1, 1]}, 422)
        self.assertEqual(refused["detail"], "VISION_REQUEST_INVALID")
        with self.assertRaises(Exception) as caught:
            core._vision_choice({"vision_process_id": process["id"]})
        self.assertEqual(caught.exception.code, "VISION_PROCESS_NOT_LOCATOR")

    def test_a_locator_process_needs_a_parent_pose(self):
        self.prepare()
        refused = self.command("vision.save", {"name": "B", "locator": {"type": "blob"}, "child_tools": [LABEL]}, 422)
        self.assertEqual(refused["detail"], "VISION_CHILD_TOOL_INVALID")
        anchored = dict(LABEL, parent_ref={"center_px": [600, 300], "angle_rad": 0.0, "scale": 1.0})
        self.assertEqual(self.command("vision.save", {"name": "B", "locator": {"type": "blob"},
                                                      "child_tools": [anchored]})["revision"], 1)

    def test_barcode_formats_and_code_rules_are_validated(self):
        self.prepare()
        for tool in (dict(LABEL, params={"formats": []}), dict(LABEL, params={"formats": ["qr"]}),
                     dict(MATRIX, params={"formats": ["code128"]})):
            refused = self.command("vision.save", {"name": "R", "locator": {"type": "reader"},
                                                   "child_tools": [tool]}, 422)
            self.assertEqual(refused["detail"], "VISION_CHILD_TOOL_INVALID", tool)
        for codes in ([{"tool": "Nope", "mode": "any"}], [{"tool": "Label", "mode": "regex", "value": "("}],
                      [{"tool": "Label", "mode": "exact", "value": "x" * 201}], [{"tool": "Label", "mode": "maybe"}]):
            refused = self.command("vision.save", {"name": "R", "locator": {"type": "reader"},
                                                   "child_tools": [LABEL], "judgment": {"codes": codes}}, 422)
            self.assertEqual(refused["detail"], "VISION_JUDGMENT_INVALID", codes)
        saved = self.reader(judgment={"codes": [{"tool": "Label", "mode": "any", "value": "ignored"}]})
        self.assertEqual(saved["judgment"]["codes"], [{"tool": "Label", "mode": "any", "value": None}])

    def test_test_records_the_codes_read(self):
        core = self.prepare()
        process = self.reader(judgment={"codes": [{"tool": "Label", "mode": "exact", "value": "RP-0001"}]})
        self.found = [reader_part("RP-0001", "LOT-7")]
        tested = self.command("vision.test", {"id": process["id"], "asset_id": base.ASSET})
        self.assertEqual(self.requests[-1]["process"]["type"], "reader")
        self.assertTrue(tested["result"]["judgment"]["ok"])
        event = [e for e in core.database.events(0, 100000) if e["type"] == "VisionTestRun"][-1]
        self.assertEqual(event["payload"]["codes"], [
            {"part": 0, "tool": "Label", "text": "RP-0001", "format": "Code128"},
            {"part": 0, "tool": "Matrix", "text": "LOT-7", "format": "DataMatrix"},
        ])


if __name__ == "__main__":
    unittest.main()
