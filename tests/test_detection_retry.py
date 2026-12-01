"""One uncertain capture in the cycle is retried once; a second one stops the run."""

from pathlib import Path
import unittest

from robot_planner.physical import PhysicalMoveAll, PhysicalRunError


class DetectionRetryTests(unittest.TestCase):
    def runner(self, source_results):
        events, captures = [], []
        results = iter(source_results)

        def capture(location):
            captures.append(location)
            return {"asset_id": f"{len(captures):032x}", "bundle": Path("."), "capture": {"aligned": True}}

        def detect(asset, inspect):
            if inspect.get("name") == "a":
                return next(results)
            return {"candidates": [], "uncertain": False, "empty_confirmed": True}

        link = type("Link", (), {"dispatch": lambda self, *a, **k: {"state": "completed"}})()
        runner = PhysicalMoveAll(link, capture, detect, lambda kind, payload: events.append((kind, payload)), {})
        return runner, events, captures

    def run_cycle(self, runner):
        return runner.run("run", {}, {}, {"inspect_a": {"name": "a"}, "inspect_b": {"name": "b"}})

    def test_second_capture_is_used_when_the_first_is_uncertain(self):
        uncertain = {"candidates": [], "uncertain": True, "unassigned_foreground_pixels": 72}
        empty = {"candidates": [], "uncertain": False, "empty_confirmed": True}
        runner, events, captures = self.runner([uncertain, empty])
        result = self.run_cycle(runner)
        self.assertEqual(result["completion_reason"], "SOURCE_EMPTY_CONFIRMED")
        self.assertEqual(captures.count("inspect_a"), 2)
        retried = [payload for kind, payload in events if kind == "PhysicalDetectionRetried"]
        self.assertEqual(len(retried), 1)
        self.assertEqual(retried[0]["unassigned_foreground_pixels"], 72)

    def test_two_uncertain_captures_stop_the_run_without_a_pick(self):
        uncertain = {"candidates": [], "uncertain": True, "unassigned_foreground_pixels": 72}
        runner, events, captures = self.runner([uncertain, uncertain])
        with self.assertRaisesRegex(PhysicalRunError, "PHYSICAL_DETECTION_UNCERTAIN"):
            self.run_cycle(runner)
        self.assertEqual(captures.count("inspect_a"), 2)
        skills = [payload.get("skill") for kind, payload in events if kind == "PhysicalSkillRequested"]
        self.assertNotIn("approach_pick", skills)


if __name__ == "__main__":
    unittest.main()
