from dataclasses import replace
import math
from pathlib import Path
import tempfile
import unittest

from estun_platform.moveall import MoveAll, MoveAllStore
from estun_platform.simulation import SimulatedCell
from estun_platform.task_models import MoveAllRequest, PalletGrid, Part


class MoveAllTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.path = Path(self.temp.name) / "task.sqlite3"
        self.store = MoveAllStore(self.path)
        self.world = SimulatedCell()
        self.request = MoveAllRequest("run-1", "task-1")
        self.grid = PalletGrid()

    def tearDown(self):
        self.store.close()
        self.temp.cleanup()

    def run_task(self):
        return MoveAll(self.store, self.world, self.world).run(self.request, self.grid)

    def test_three_parts_six_skills_and_one_completion(self):
        report = self.run_task()
        self.assertEqual(report["final_state"], "completed")
        self.assertEqual(self.world.dispatch_count, 6)
        self.assertEqual(self.world.source, {})
        self.assertEqual(self.world.destinations, {0: "gear-1", 1: "gear-2", 2: "gear-3"})
        self.assertEqual([t["state"] for t in report["transfers"]], ["verified"]*3)
        self.assertEqual(sum(e["type"] == "TaskCompleted" for e in report["events"]), 1)
        kinds = [e["payload"]["kind"] for e in report["events"] if e["type"] == "SkillRequested"]
        self.assertEqual(kinds, ["pick", "place"]*3)
        self.assertEqual(self.world.scan_count, 10)

    def test_restart_completed_task_never_dispatches_or_reemits(self):
        self.run_task()
        self.store.close()
        self.store = MoveAllStore(self.path)
        self.run_task()
        self.assertEqual(self.world.dispatch_count, 6)
        self.assertEqual(sum(e["type"] == "TaskCompleted" for e in self.store.events()), 1)

    def test_running_task_after_restart_requires_review(self):
        self.store.start(self.request, self.grid)
        self.assertEqual(self.run_task()["final_state"], "review")
        self.assertEqual(self.world.dispatch_count, 0)

    def test_lost_reply_never_repeats_pick_or_places(self):
        self.world.fault = "disconnect"
        report = self.run_task()
        self.assertEqual(report["final_state"], "review")
        self.assertEqual(self.world.dispatch_count, 1)
        self.assertEqual(self.world.held, "gear-1")
        self.run_task()
        self.assertEqual(self.world.dispatch_count, 1)
        self.assertFalse(any(e["type"] == "TaskCompleted" for e in report["events"]))

    def test_reconciliation_records_completion_but_keeps_review(self):
        self.world.fault = "disconnect"
        self.run_task()
        result = MoveAll(self.store, self.world, self.world).reconcile()
        self.assertEqual(result, [dict(request_id="task-1:gear-1:pick", result="complete")])
        self.assertEqual(self.store.state(), "review")
        self.assertEqual(self.world.dispatch_count, 1)
        self.assertEqual(self.run_task()["final_state"], "review")

    def test_intent_is_committed_before_adapter_execution(self):
        original = self.world.execute
        observed = []
        def inspect(command):
            import sqlite3
            from contextlib import closing
            with closing(sqlite3.connect(self.path)) as connection:
                row = connection.execute("SELECT state FROM commands WHERE request_id=?", (command.request_id,)).fetchone()
            observed.append(row[0])
            return original(command)
        self.world.execute = inspect
        self.run_task()
        self.assertEqual(observed, ["dispatching"]*6)

    def test_stale_scene_at_dispatch_never_moves(self):
        original = self.world.capture
        def stale():
            return replace(original(), revision="stale")
        self.world.capture = stale
        self.assertEqual(self.run_task()["final_state"], "review")
        self.assertEqual(self.world.dispatch_count, 0)

    def test_camera_failure_is_not_empty_success(self):
        self.world.source.clear()
        self.world.fault = "camera"
        self.assertEqual(self.run_task()["final_state"], "review")
        self.assertEqual(self.world.dispatch_count, 0)

    def test_different_type_remains_on_source(self):
        self.world.source["other"] = Part("other", "Gear_B", (0., 0., 0.))
        self.assertEqual(self.run_task()["final_state"], "completed")
        self.assertEqual(list(self.world.source), ["other"])

    def test_full_pallet_rejected_before_pick(self):
        self.world.destinations[0] = "existing"
        self.assertEqual(self.run_task()["final_state"], "review")
        self.assertEqual(self.world.dispatch_count, 0)

    def test_low_confidence_rejected_before_pick(self):
        self.world.source["gear-1"] = replace(self.world.source["gear-1"], confidence=0.5)
        self.assertEqual(self.run_task()["final_state"], "review")
        self.assertEqual(self.world.dispatch_count, 0)

    def test_pick_failure_never_dispatches_place(self):
        self.world.fault = "grip"
        report = self.run_task()
        self.assertEqual(report["final_state"], "review")
        self.assertEqual(self.world.dispatch_count, 1)
        self.assertEqual(report["transfers"][0]["state"], "reserved")

    def test_place_failure_keeps_destination_reserved(self):
        self.world.fault = "place"
        report = self.run_task()
        self.assertEqual(report["final_state"], "review")
        self.assertEqual(self.world.dispatch_count, 2)
        self.assertEqual(report["transfers"][0]["state"], "reserved")

    def test_neighbor_disappearing_is_not_silent_completion(self):
        original = self.world.execute
        def disturbed(command):
            result = original(command)
            self.world.source.pop("gear-2", None)
            return result
        self.world.execute = disturbed
        self.assertEqual(self.run_task()["final_state"], "review")
        self.assertEqual(self.world.dispatch_count, 1)

    def test_event_cursor_returns_only_new_events(self):
        self.run_task()
        events = self.store.events()
        self.assertEqual(self.store.events(events[-1]["sequence"]), [])
        self.assertEqual(self.store.events(events[-2]["sequence"]), [events[-1]])

    def test_rotated_grid_uses_integer_row_index(self):
        grid = PalletGrid(rows=2, columns=2, origin_m=(1., 2., 3.), yaw_rad=math.pi/2)
        self.assertAlmostEqual(grid.position(2)[0], 0.9)
        self.assertAlmostEqual(grid.position(2)[1], 2.)
        self.assertAlmostEqual(grid.position(1)[1], 2.1)
        with self.assertRaises(ValueError):
            grid.position(4)

    def test_invalid_grid_rejected_before_start(self):
        self.grid = replace(self.grid, columns=0)
        with self.assertRaises(ValueError):
            self.run_task()
        self.assertIsNone(self.store.state())

    def test_stale_calibration_rejected(self):
        self.request = replace(self.request, calibration_revision="new-calibration")
        self.assertEqual(self.run_task()["final_state"], "review")
        self.assertEqual(self.world.dispatch_count, 0)

    def test_configuration_cannot_change_on_existing_task(self):
        self.run_task()
        self.grid = replace(self.grid, columns=4)
        with self.assertRaises(ValueError):
            self.run_task()


if __name__ == "__main__":
    unittest.main()
