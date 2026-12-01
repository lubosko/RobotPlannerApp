"""Persistent MoveAll coordinator; adapters supply scenes and named skills."""

from dataclasses import asdict
import json
from pathlib import Path
import sqlite3
import time
from typing import Protocol

from .task_models import MoveAllRequest, PalletGrid, Scene, SkillCommand


class CameraAdapter(Protocol):
    def capture(self) -> Scene: ...


class RobotAdapter(Protocol):
    def execute(self, command: SkillCommand) -> str: ...
    def status(self, request_id: str) -> str: ...


class TaskFault(Exception):
    def __init__(self, code):
        super().__init__(code)
        self.code = code


class MoveAllStore:
    """One task per database; semantic events form a persistent cursor-based bus."""
    def __init__(self, path):
        self.db = sqlite3.connect(path)
        self.db.row_factory = sqlite3.Row
        self.db.execute("PRAGMA synchronous=FULL")
        self.db.executescript("""
            CREATE TABLE IF NOT EXISTS job(id INTEGER PRIMARY KEY CHECK(id=1), payload TEXT, state TEXT);
            CREATE TABLE IF NOT EXISTS transfers(part_id TEXT PRIMARY KEY, slot INTEGER UNIQUE, state TEXT);
            CREATE TABLE IF NOT EXISTS commands(request_id TEXT PRIMARY KEY, payload TEXT, state TEXT);
            CREATE TABLE IF NOT EXISTS task_events(sequence INTEGER PRIMARY KEY AUTOINCREMENT,
                event_id TEXT UNIQUE, received_time_ns INTEGER, monotonic_ns INTEGER, type TEXT, payload TEXT);
        """)

    def close(self):
        self.db.close()

    def _event(self, kind, payload, event_id=None):
        self.db.execute("INSERT INTO task_events VALUES(NULL,?,?,?,?,?)",
                        (event_id, time.time_ns(), time.monotonic_ns(), kind, json.dumps(payload, allow_nan=False)))

    def event(self, kind, payload):
        with self.db:
            self._event(kind, payload)

    def events(self, after=0):
        return [dict(row, payload=json.loads(row["payload"])) for row in self.db.execute(
            "SELECT * FROM task_events WHERE sequence>? ORDER BY sequence", (after,))]

    def state(self):
        row = self.db.execute("SELECT state FROM job WHERE id=1").fetchone()
        return row[0] if row else None

    def start(self, request, grid):
        payload = json.dumps(dict(request=asdict(request), grid=asdict(grid)), sort_keys=True)
        with self.db:
            self.db.execute("BEGIN IMMEDIATE")
            previous = self.db.execute("SELECT * FROM job").fetchone()
            if previous:
                if previous["payload"] != payload:
                    raise ValueError("Database belongs to a different task/configuration")
                return False
            self.db.execute("INSERT INTO job VALUES(1,?, 'running')", (payload,))
            self._event("TaskStarted", asdict(request))
        return True

    def reserve(self, part, slot, scene):
        with self.db:
            self.db.execute("INSERT INTO transfers VALUES(?,?,'reserved')", (part.part_id, slot))
            self._event("TargetLocked", dict(part=asdict(part), slot=slot, scene_id=scene.scene_id,
                                             scene_revision=scene.revision))

    def prepare(self, command):
        with self.db:
            self.db.execute("INSERT INTO commands VALUES(?,?,'dispatching')",
                            (command.request_id, json.dumps(command.payload())))
            self._event("SkillRequested", command.payload())

    def command_result(self, command, result):
        with self.db:
            self.db.execute("UPDATE commands SET state=? WHERE request_id=?", (result, command.request_id))
            self._event("SkillResult", dict(request_id=command.request_id, kind=command.kind, result=result))

    def verified(self, part_id):
        with self.db:
            self.db.execute("UPDATE transfers SET state='verified' WHERE part_id=?", (part_id,))
            self._event("PartTransferred", dict(part_id=part_id))

    def stop(self, code):
        with self.db:
            self.db.execute("UPDATE job SET state='review' WHERE id=1")
            self._event("TaskReviewRequired", dict(code=code))

    def complete(self, request, scene):
        with self.db:
            pending = self.db.execute("SELECT 1 FROM transfers WHERE state!='verified'").fetchone()
            if pending:
                raise TaskFault("VERIFICATION_FAILED")
            count = self.db.execute("SELECT COUNT(*) FROM transfers").fetchone()[0]
            self.db.execute("UPDATE job SET state='completed' WHERE id=1")
            self._event("TaskCompleted", dict(run_id=request.run_id, task_id=request.task_id,
                        object_type=request.object_type, count=count, result="SUCCESS", final_scene_id=scene.scene_id),
                        event_id=request.task_id + ":completed")

    def report(self):
        job = self.db.execute("SELECT * FROM job").fetchone()
        return dict(simulation_only=True, **json.loads(job["payload"]), final_state=job["state"],
                    transfers=[dict(row) for row in self.db.execute("SELECT * FROM transfers ORDER BY slot")],
                    events=self.events())


class MoveAll:
    def __init__(self, store: MoveAllStore, camera: CameraAdapter, robot: RobotAdapter):
        self.store, self.camera, self.robot = store, camera, robot

    def reconcile(self):
        """Query uncertain commands without releasing review or replaying a skill."""
        if self.store.state() == "running":
            self.store.stop("INTERRUPTED_TASK_REQUIRES_RECONCILIATION")
        results = []
        rows = list(self.store.db.execute("SELECT * FROM commands WHERE state IN ('unknown','dispatching')"))
        for row in rows:
            try:
                result = self.robot.status(row["request_id"])
            except Exception:
                result = "unknown"
            if result not in ("complete", "fault"):
                result = "unknown"
            with self.store.db:
                self.store.db.execute("UPDATE commands SET state=? WHERE request_id=?", (result, row["request_id"]))
                self.store._event("CommandReconciled", dict(request_id=row["request_id"], result=result))
            results.append(dict(request_id=row["request_id"], result=result))
        return results

    def _scan(self, request):
        try:
            scene = self.camera.capture()
            scene.validate()
        except Exception as error:
            raise TaskFault("CAMERA_ERROR") from error
        self.store.event("SceneCaptured", scene.payload())
        if scene.model_revision != request.model_revision or scene.calibration_revision != request.calibration_revision:
            raise TaskFault("STALE_CALIBRATION_OR_MODEL")
        if any(p.confidence < request.confidence_min for p in scene.source if p.object_type == request.object_type):
            raise TaskFault("LOW_CONFIDENCE")
        return scene

    def _execute(self, request, kind, part, slot, position, scene):
        command = SkillCommand(f"{request.task_id}:{part.part_id}:{kind}", request.task_id, kind,
                               part.part_id, slot, tuple(position), scene.revision,
                               request.model_revision, request.calibration_revision)
        self.store.prepare(command)
        try:
            result = self.robot.execute(command)
        except Exception as error:
            self.store.command_result(command, "unknown")
            raise TaskFault("EXECUTION_UNKNOWN") from error
        self.store.command_result(command, result)
        if result != "complete":
            raise TaskFault("ROBOT_ERROR" if result == "fault" else "EXECUTION_UNKNOWN")

    def run(self, request: MoveAllRequest, grid: PalletGrid):
        for _ in self.iter_run(request, grid):
            pass
        return self.store.report()

    def iter_run(self, request: MoveAllRequest, grid: PalletGrid, *, verified_resume=False):
        """Yield checkpoints while preserving the original durable execution rules."""
        request.validate()
        grid.validate()
        if not self.store.start(request, grid):
            if verified_resume and self.store.state() == "review":
                if self.store.db.execute("SELECT 1 FROM transfers WHERE state!='verified'").fetchone():
                    raise ValueError("Unresolved transfers prevent continuation")
                if self.store.db.execute("SELECT 1 FROM commands WHERE state!='complete'").fetchone():
                    raise ValueError("Unresolved commands prevent continuation")
                with self.store.db:
                    self.store.db.execute("UPDATE job SET state='running' WHERE id=1")
                    self.store._event("TaskContinued", {"scope":"simulation_only"})
            else:
            # A prior process may have died at any dispatch boundary. Never restart motion.
                if self.store.state() == "running":
                    self.store.stop("INTERRUPTED_TASK_REQUIRES_RECONCILIATION")
                return
        try:
            expected_source = None
            while True:
                yield "cycle_boundary"
                scene = self._scan(request)
                if expected_source is not None and {p.part_id: p for p in scene.source} != expected_source:
                    raise TaskFault("SCENE_CHANGED")
                if scene.held_part is not None:
                    raise TaskFault("UNEXPECTED_HELD_PART")
                verified = list(self.store.db.execute("SELECT * FROM transfers WHERE state='verified'"))
                occupancy = dict(scene.destinations)
                if any(occupancy.get(row["slot"]) != row["part_id"] for row in verified):
                    raise TaskFault("VERIFICATION_FAILED")
                candidates = sorted((p for p in scene.source if p.object_type == request.object_type), key=lambda p: p.part_id)
                if not candidates:
                    self.store.complete(request, scene)
                    break
                if any(self.store.db.execute("SELECT 1 FROM transfers WHERE part_id=?", (p.part_id,)).fetchone()
                       for p in candidates):
                    raise TaskFault("TRANSFERRED_PART_REAPPEARED")
                free = [slot for slot in range(grid.capacity) if slot not in occupancy]
                if len(free) < len(candidates):
                    raise TaskFault("DESTINATION_FULL")
                part, slot = candidates[0], free[0]
                self.store.reserve(part, slot, scene)
                yield "target_locked"
                self._execute(request, "pick", part, slot, part.position_m, scene)
                yield "pick_executed"
                picked = self._scan(request)
                if picked.held_part != part.part_id or any(p.part_id == part.part_id for p in picked.source):
                    raise TaskFault("GRIP_FAILED")
                if dict(picked.destinations) != occupancy:
                    raise TaskFault("SCENE_CHANGED")
                expected_source = {p.part_id: p for p in scene.source if p.part_id != part.part_id}
                if {p.part_id: p for p in picked.source} != expected_source:
                    raise TaskFault("SCENE_CHANGED")
                self.store.event("PickVerified", dict(part_id=part.part_id, scene_id=picked.scene_id))
                yield "pick_verified"
                self._execute(request, "place", part, slot, grid.position(slot), picked)
                yield "place_executed"
                placed = self._scan(request)
                expected = dict(occupancy)
                expected[slot] = part.part_id
                if (placed.held_part is not None or dict(placed.destinations) != expected
                        or any(p.part_id == part.part_id for p in placed.source)):
                    raise TaskFault("PLACE_FAILED")
                if {p.part_id: p for p in placed.source} != expected_source:
                    raise TaskFault("SCENE_CHANGED")
                self.store.event("PlaceVerified", dict(part_id=part.part_id, slot=slot, scene_id=placed.scene_id))
                self.store.verified(part.part_id)
                yield "cycle_verified"
        except TaskFault as error:
            self.store.stop(error.code)
        yield self.store.state()


def write_report(report, output: Path):
    (output / "moveall.json").write_text(json.dumps(report, indent=2), encoding="utf-8")


def main():
    import argparse
    from uuid import uuid4
    from .simulation import SimulatedCell
    parser = argparse.ArgumentParser(description="Run a simulation-only three-part MoveAll")
    parser.add_argument("--output", type=Path, default=Path("recordings") / ("moveall-" + str(uuid4())))
    parser.add_argument("--fault", choices=["camera", "grip", "place", "disconnect"])
    parser.add_argument("--mcap", action="store_true")
    args = parser.parse_args()
    if args.mcap:
        from .recording import export_moveall
    args.output.mkdir(parents=True, exist_ok=False)
    store = MoveAllStore(args.output / "moveall.sqlite3")
    try:
        world = SimulatedCell(fault=args.fault)
        report = MoveAll(store, world, world).run(MoveAllRequest(str(uuid4()), "moveall-demo"), PalletGrid())
        write_report(report, args.output)
        if args.mcap:
            export_moveall(report, args.output / "moveall.mcap")
        print(json.dumps(dict(state=report["final_state"], verified=sum(t["state"] == "verified" for t in report["transfers"]),
                              robot_dispatches=world.dispatch_count, output=str(args.output.resolve()))))
        if report["final_state"] != "completed":
            raise SystemExit(2)
    finally:
        store.close()


if __name__ == "__main__":
    main()
