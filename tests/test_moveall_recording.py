import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

AVAILABLE = all(importlib.util.find_spec(name) is not None for name in ("foxglove", "mcap"))
if AVAILABLE:
    from mcap.reader import make_reader
    from estun_platform.recording import export_moveall, inspect_recording
from estun_platform.moveall import MoveAll, MoveAllStore
from estun_platform.simulation import SimulatedCell
from estun_platform.task_models import MoveAllRequest, PalletGrid


@unittest.skipUnless(AVAILABLE, "Install observability dependencies")
class MoveAllRecordingTests(unittest.TestCase):
    def test_recording_preserves_requests_results_scenes_and_completion(self):
        with tempfile.TemporaryDirectory() as directory:
            store = MoveAllStore(Path(directory) / "ledger.sqlite3")
            try:
                world = SimulatedCell()
                report = MoveAll(store, world, world).run(MoveAllRequest("run-1", "task-1"), PalletGrid())
                path = Path(directory) / "task.mcap"
                export_moveall(report, path)
                summary = inspect_recording(path)
                self.assertEqual(summary["message_count"], len(report["events"]) + 1)
                self.assertEqual(summary["topics"]["/robot/commands"], 6)
                self.assertEqual(summary["topics"]["/robot/command_results"], 6)
                self.assertEqual(summary["topics"]["/scene/state"], 10)
                with path.open("rb") as stream:
                    messages = [json.loads(m.data) for _, _, m in make_reader(stream).iter_messages()]
                self.assertTrue(all(m["task_id"] == "task-1" and m["simulation_only"] for m in messages))
                completed = [m for m in messages if m["type"] == "TaskCompleted"]
                self.assertEqual(len(completed), 1)
                self.assertEqual(completed[0]["payload"]["count"], 3)
            finally:
                store.close()

    def test_fault_recording_has_no_success_event(self):
        with tempfile.TemporaryDirectory() as directory:
            store = MoveAllStore(Path(directory) / "ledger.sqlite3")
            try:
                world = SimulatedCell(fault="disconnect")
                report = MoveAll(store, world, world).run(MoveAllRequest("run-1", "task-1"), PalletGrid())
                path = Path(directory) / "fault.mcap"
                export_moveall(report, path)
                with path.open("rb") as stream:
                    messages = [json.loads(m.data) for _, _, m in make_reader(stream).iter_messages()]
                self.assertFalse(any(m["type"] == "TaskCompleted" for m in messages))
                results = [m for m in messages if m["type"] == "SkillResult"]
                self.assertEqual(results[0]["payload"]["result"], "unknown")
            finally:
                store.close()
