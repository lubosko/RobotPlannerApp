"""Run a mock cycle in a new directory; never connects to hardware."""

import argparse
import json
from pathlib import Path
from uuid import uuid4

from .contracts import PickRequest
from .execution import Coordinator, Ledger, MockController


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("recordings") / str(uuid4()))
    parser.add_argument("--disconnect", action="store_true", help="Simulate connection loss after motion acceptance")
    parser.add_argument("--mcap", action="store_true", help="Export optional Foxglove MCAP with synthetic telemetry")
    args = parser.parse_args()
    if args.mcap:
        from .recording import export_report
    args.output.mkdir(parents=True, exist_ok=False)
    ledger = Ledger(str(args.output / "ledger.sqlite3"))
    try:
        request = PickRequest(str(uuid4()), "task-1", str(uuid4()), "gear-demo", "B-1",
                              "synthetic-scene-1", "UNVALIDATED-demo", "UNVALIDATED-demo",
                              (0.3, 0.0, 0.1), (0.0, 0.0, 0.0, 1.0))
        coordinator = Coordinator(ledger, MockController(args.disconnect))
        state = coordinator.start(request)
        if state == "unknown":
            state = coordinator.reconcile(request.request_id)
        if state == "awaiting_verification":
            state = coordinator.verify(request.request_id, source_clear=True,
                                       destination_present=True, gripper_confirmed=True,
                                       evidence_id="SIMULATED-evidence-1")
        rows = ledger.db.execute("SELECT * FROM events ORDER BY sequence")
        names = [column[0] for column in rows.description]
        events = [dict(zip(names, row)) for row in rows]
        report = dict(simulation_only=True, request=request.payload(), final_state=state, events=events)
        (args.output / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        if args.mcap:
            export_report(report, args.output / "simulation.mcap")
        print(json.dumps(dict(simulation_only=True, state=state, output=str(args.output.resolve()))))
    finally:
        ledger.close()


if __name__ == "__main__":
    main()
