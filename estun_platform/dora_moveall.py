"""Dora wrappers around the same coordinator and simulation adapters."""

import argparse
import json
import os
from pathlib import Path
import time
from uuid import uuid4

import pyarrow as pa
from dora import Node

from .moveall import MoveAll, MoveAllStore, write_report
from .simulation import SimulatedCell
from .task_models import MoveAllRequest, PalletGrid, Scene, SkillCommand


def send(node, channel, payload):
    node.send_output(channel, pa.array([json.dumps(payload, allow_nan=False)]))


class DoraAdapters:
    """Single in-flight request with correlation and a bounded response wait."""
    def __init__(self, node):
        self.node = node

    def exchange(self, operation, payload=None):
        correlation = str(uuid4())
        send(self.node, "request", dict(correlation=correlation, operation=operation, payload=payload))
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline:
            event = self.node.next(timeout=max(0.01, deadline-time.monotonic()))
            if event is None or event["type"] in ("STOP", "ERROR"):
                raise ConnectionError("Dora reply stream stopped")
            if event["type"] == "INPUT" and event["id"] == "reply":
                reply = json.loads(event["value"][0].as_py())
                if reply.get("correlation") != correlation:
                    continue
                if "error" in reply:
                    raise ConnectionError(reply["error"])
                return reply["payload"]
        raise TimeoutError("Dora request timed out; no execution retry")

    def capture(self):
        return Scene.from_payload(self.exchange("capture"))

    def execute(self, command):
        return self.exchange("execute", command.payload())

    def status(self, request_id):
        return self.exchange("status", request_id)


def coordinator(node):
    output = Path("recordings") / ("dora-moveall-" + str(uuid4()))
    output.mkdir(parents=True, exist_ok=False)
    store = MoveAllStore(output / "moveall.sqlite3")
    try:
        adapter = DoraAdapters(node)
        report = MoveAll(store, adapter, adapter).run(MoveAllRequest(str(uuid4()), "dora-moveall"), PalletGrid())
        write_report(report, output)
        from .recording import export_moveall
        export_moveall(report, output / "moveall.mcap")
        send(node, "report", report)
        print(json.dumps(dict(state=report["final_state"], output=str(output.resolve()))), flush=True)
        if report["final_state"] != "completed":
            raise SystemExit(2)
    finally:
        send(node, "request", dict(operation="shutdown"))
        store.close()


def simulation(node):
    world = SimulatedCell(fault=os.environ.get("ESTUN_SIM_FAULT") or None)
    for event in node:
        if event["type"] == "STOP":
            break
        if event["type"] != "INPUT":
            continue
        request = json.loads(event["value"][0].as_py())
        operation = request["operation"]
        if operation == "shutdown":
            break
        try:
            if operation == "capture":
                payload = world.capture().payload()
            elif operation == "execute":
                value = request["payload"]
                command = SkillCommand(**dict(value, position_m=tuple(value["position_m"])))
                payload = world.execute(command)
            elif operation == "status":
                payload = world.status(request["payload"])
            else:
                raise ValueError("Unsupported simulation operation")
            reply = dict(correlation=request["correlation"], payload=payload)
        except Exception as error:
            reply = dict(correlation=request["correlation"], error=str(error))
        send(node, "reply", reply)


def audit(node):
    received = False
    for event in node:
        if event["type"] == "STOP":
            break
        if event["type"] == "INPUT":
            received = True
            report = json.loads(event["value"][0].as_py())
            completed = [e for e in report["events"] if e["type"] == "TaskCompleted"]
            if report["final_state"] == "completed":
                if len(completed) != 1 or completed[0]["payload"]["count"] != 3:
                    raise RuntimeError("Unexpected MoveAll completion evidence")
            elif completed:
                raise RuntimeError("Failed task emitted completion")
            print(json.dumps(dict(audit="passed", events=len(report["events"]), completion_events=len(completed))), flush=True)
            break
    if not received:
        raise RuntimeError("No terminal task report received")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("role", choices=["coordinator", "simulation", "audit"])
    args = parser.parse_args()
    {"coordinator": coordinator, "simulation": simulation, "audit": audit}[args.role](Node())


if __name__ == "__main__":
    main()
