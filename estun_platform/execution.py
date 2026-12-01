"""Durable, single-coordinator simulation with conservative restart handling."""

import json
import sqlite3
import time
from typing import Protocol

from .contracts import PickRequest


class Controller(Protocol):
    def run(self, request: PickRequest) -> str: ...
    def status(self, request_id: str) -> str: ...


class MockController:
    def __init__(self, disconnect_after_accept: bool = False):
        self.jobs: dict[str, str] = {}
        self.calls = 0
        self.disconnect_after_accept = disconnect_after_accept

    def run(self, request: PickRequest) -> str:
        if request.request_id in self.jobs:
            raise RuntimeError("Duplicate dispatch")
        self.calls += 1
        self.jobs[request.request_id] = "complete"
        if self.disconnect_after_accept:
            raise ConnectionError("Simulated loss after controller accepted motion")
        return "complete"

    def status(self, request_id: str) -> str:
        return self.jobs.get(request_id, "unknown")


class Ledger:
    def __init__(self, path: str):
        self.db = sqlite3.connect(path)
        self.db.execute("PRAGMA synchronous=FULL")
        self.db.executescript("""
            CREATE TABLE IF NOT EXISTS tasks (
                request_id TEXT PRIMARY KEY, run_id TEXT NOT NULL,
                task_id TEXT NOT NULL, payload TEXT NOT NULL, state TEXT NOT NULL,
                UNIQUE(run_id, task_id)
            );
            CREATE TABLE IF NOT EXISTS events (
                sequence INTEGER PRIMARY KEY AUTOINCREMENT,
                request_id TEXT NOT NULL, received_time_ns INTEGER NOT NULL,
                monotonic_ns INTEGER NOT NULL, state TEXT NOT NULL,
                detail TEXT NOT NULL
            );
        """)

    def close(self) -> None:
        self.db.close()

    def state(self, request_id: str) -> str:
        row = self.db.execute("SELECT state FROM tasks WHERE request_id=?", (request_id,)).fetchone()
        if row is None:
            raise KeyError(request_id)
        return row[0]

    def _event(self, request_id: str, state: str, detail: str) -> None:
        self.db.execute("INSERT INTO events VALUES (NULL,?,?,?,?,?)",
                        (request_id, time.time_ns(), time.monotonic_ns(), state, detail))

    def reserve(self, request: PickRequest) -> None:
        payload = json.dumps(request.payload(), sort_keys=True, allow_nan=False)
        with self.db:
            # Claim the write lock before checking the single active task invariant.
            self.db.execute("BEGIN IMMEDIATE")
            if self.db.execute("SELECT 1 FROM tasks WHERE state != 'verified'").fetchone():
                raise RuntimeError("Resolve the existing task before starting another")
            self.db.execute("INSERT INTO tasks VALUES (?,?,?,?,?)",
                            (request.request_id, request.run_id, request.task_id, payload, "prepared"))
            self._event(request.request_id, "prepared", "Intent durably recorded before dispatch")

    def transition(self, request_id: str, expected: tuple[str, ...], state: str, detail: str) -> None:
        with self.db:
            placeholders = ",".join("?" for _ in expected)
            result = self.db.execute(
                f"UPDATE tasks SET state=? WHERE request_id=? AND state IN ({placeholders})",
                (state, request_id, *expected))
            if result.rowcount != 1:
                raise RuntimeError("Invalid or concurrent state transition")
            self._event(request_id, state, detail)


class Coordinator:
    def __init__(self, ledger: Ledger, controller: Controller):
        self.ledger, self.controller = ledger, controller

    def start(self, request: PickRequest) -> str:
        self.ledger.reserve(request)
        self.ledger.transition(request.request_id, ("prepared",), "dispatching", "Dispatch boundary")
        try:
            result = self.controller.run(request)
        except Exception as error:
            # Even a transport exception may follow successful physical execution.
            self.ledger.transition(request.request_id, ("dispatching",), "unknown", type(error).__name__)
            return "unknown"
        state = "awaiting_verification" if result == "complete" else "unknown"
        self.ledger.transition(request.request_id, ("dispatching",), state, "Controller result: " + result)
        return state

    def reconcile(self, request_id: str) -> str:
        state = self.ledger.state(request_id)
        if state not in ("prepared", "dispatching", "unknown"):
            return state
        try:
            result = self.controller.status(request_id)
        except Exception:
            result = "unknown"
        next_state = "awaiting_verification" if result == "complete" else "unknown"
        self.ledger.transition(request_id, (state,), next_state, "Read-only reconciliation: " + result)
        return next_state

    def verify(self, request_id: str, *, source_clear: bool, destination_present: bool,
               gripper_confirmed: bool, evidence_id: str) -> str:
        if not isinstance(evidence_id, str) or not evidence_id.strip():
            raise ValueError("Verification requires an evidence reference")
        checks = (source_clear, destination_present, gripper_confirmed)
        if not all(type(value) is bool for value in checks):
            raise ValueError("Verification checks must be boolean")
        state = "verified" if all(checks) else "review"
        self.ledger.transition(request_id, ("awaiting_verification",), state,
                               json.dumps(dict(evidence_id=evidence_id, source_clear=source_clear,
                                               destination_present=destination_present,
                                               gripper_confirmed=gripper_confirmed)))
        return state
