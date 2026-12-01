from dataclasses import replace
from pathlib import Path
import sqlite3
import tempfile
import unittest

from estun_platform.contracts import PickRequest
from estun_platform.execution import Coordinator, Ledger, MockController


class ExecutionTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.path = str(Path(self.directory.name) / "ledger.sqlite3")
        self.ledger = Ledger(self.path)
        self.controller = MockController()
        self.coordinator = Coordinator(self.ledger, self.controller)
        self.request = PickRequest("run-1", "task-1", "request-1", "gear-1", "B-1",
                                   "scene-1", "cal-1", "model-1", (0.1, 0.2, 0.3), (0., 0., 0., 1.))

    def tearDown(self):
        self.ledger.close()
        self.directory.cleanup()

    def verify(self, **kwargs):
        checks = dict(source_clear=True, destination_present=True, gripper_confirmed=True, evidence_id="scan-2")
        checks.update(kwargs)
        return self.coordinator.verify(self.request.request_id, **checks)

    def test_completion_requires_separate_verification(self):
        self.assertEqual(self.coordinator.start(self.request), "awaiting_verification")
        self.assertEqual(self.verify(), "verified")
        self.assertEqual(self.controller.calls, 1)

    def test_disconnect_restart_queries_without_redispatch(self):
        self.controller.disconnect_after_accept = True
        self.assertEqual(self.coordinator.start(self.request), "unknown")
        self.ledger.close()
        self.ledger = Ledger(self.path)
        self.coordinator = Coordinator(self.ledger, self.controller)
        self.assertEqual(self.coordinator.reconcile("request-1"), "awaiting_verification")
        self.assertEqual(self.controller.calls, 1)
        self.assertEqual(self.verify(), "verified")

    def test_unknown_controller_state_remains_blocked(self):
        self.ledger.reserve(self.request)
        self.assertEqual(self.coordinator.reconcile("request-1"), "unknown")
        with self.assertRaises(RuntimeError):
            self.coordinator.start(replace(self.request, request_id="request-2", task_id="task-2"))
        self.assertEqual(self.controller.calls, 0)

    def test_failed_verification_blocks_next_task(self):
        self.coordinator.start(self.request)
        self.assertEqual(self.verify(destination_present=False), "review")
        with self.assertRaises(RuntimeError):
            self.coordinator.start(replace(self.request, request_id="request-2", task_id="task-2"))

    def test_verified_request_cannot_be_dispatched_twice(self):
        self.coordinator.start(self.request)
        self.verify()
        with self.assertRaises(sqlite3.IntegrityError):
            self.coordinator.start(self.request)
        self.assertEqual(self.controller.calls, 1)
        self.assertEqual(self.ledger.state("request-1"), "verified")

    def test_same_task_with_new_request_id_cannot_repeat(self):
        self.coordinator.start(self.request)
        self.verify()
        with self.assertRaises(sqlite3.IntegrityError):
            self.coordinator.start(replace(self.request, request_id="request-2"))
        self.assertEqual(self.controller.calls, 1)

    def test_intent_exists_before_controller_call(self):
        ledger, request = self.ledger, self.request
        class Observer(MockController):
            def run(self, value):
                self.observed = ledger.state(request.request_id)
                return super().run(value)
        controller = Observer()
        Coordinator(ledger, controller).start(request)
        self.assertEqual(controller.observed, "dispatching")

    def test_invalid_pose_never_dispatches(self):
        for changes in (dict(position_m=(float("nan"), 0., 0.)),
                        dict(orientation_xyzw=(0., 0., 0., 0.)),
                        dict(frame_id="camera"), dict(calibration_revision=""),
                        dict(skill="arbitrary_motion")):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                self.coordinator.start(replace(self.request, **changes))
        self.assertEqual(self.controller.calls, 0)

    def test_verification_requires_evidence_and_correct_state(self):
        self.ledger.reserve(self.request)
        with self.assertRaises(RuntimeError):
            self.verify()
        with self.assertRaises(ValueError):
            self.verify(evidence_id="")

    def test_event_history_survives_restart(self):
        self.coordinator.start(self.request)
        self.verify()
        self.ledger.close()
        self.ledger = Ledger(self.path)
        states = [row[0] for row in self.ledger.db.execute("SELECT state FROM events ORDER BY sequence")]
        self.assertEqual(states, ["prepared", "dispatching", "awaiting_verification", "verified"])


if __name__ == "__main__":
    unittest.main()
