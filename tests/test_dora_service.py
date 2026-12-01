"""Optional native Dora acceptance test, enabled explicitly on a Windows build host."""

import os
from pathlib import Path
import tempfile
import unittest
from uuid import uuid4

from estun_platform.moveall import MoveAll, MoveAllStore
from estun_platform.task_models import MoveAllRequest, PalletGrid
from robot_planner.dora_bridge import DoraCell


@unittest.skipUnless(
    os.environ.get("RP_TEST_DORA") == "1", "Native Dora acceptance is opt-in"
)
class DoraServiceTests(unittest.TestCase):
    def test_supervised_graph_completes_exactly_three_transfers(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            snapshot = dict(
                object={"id": "gear"},
                count=3,
                fault=None,
                workstation=dict(
                    model="synthetic-model-v1", calibration="synthetic-calibration-v1"
                ),
            )
            world = DoraCell(snapshot, output)
            store = MoveAllStore(output / "moveall.sqlite3")
            try:
                report = MoveAll(store, world, world).run(
                    MoveAllRequest(str(uuid4()), "dora-service", object_type="gear"),
                    PalletGrid(),
                )
                self.assertEqual(report["final_state"], "completed", report)
                self.assertEqual(len(report["transfers"]), 3)
                requests = [
                    e for e in report["events"] if e["type"] == "SkillRequested"
                ]
                self.assertEqual(len(requests), 6)
                self.assertEqual(len(world.capture().source), 0)
            finally:
                store.close()
                world.close()
