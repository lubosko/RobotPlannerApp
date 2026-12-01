"""Supervised local IPC bridge to a Dora graph containing the simulated cell."""

import argparse
import json
import os
from pathlib import Path
import secrets
import socket
import subprocess
import sys

from estun_platform.task_models import Part, Scene, SkillCommand


class DoraCell:
    """One bounded, correlated exchange at a time; never retry an uncertain command."""

    def __init__(self, snapshot, output: Path):
        import yaml

        root = Path(__file__).resolve().parents[1]
        import dora_cli

        self.model_revision = snapshot["workstation"]["model"]
        self.calibration_revision = snapshot["workstation"]["calibration"]
        self.process = None
        self.connection = None
        self.stream = None
        self.log = (output / "dora.log").open("ab")
        self.listener = socket.socket()
        self.listener.bind(("127.0.0.1", 0))
        self.listener.listen(1)
        self.listener.settimeout(25)
        token = secrets.token_hex(32)
        config = output / "world.json"
        config.write_text(json.dumps(snapshot), encoding="utf-8")
        graph = {
            "nodes": [
                dict(
                    id="bridge",
                    path=sys.executable,
                    args="-m robot_planner.dora_bridge bridge",
                    env={
                        "RP_PORT": str(self.listener.getsockname()[1]),
                        "RP_TOKEN": token,
                    },
                    inputs={"reply": "cell/reply"},
                    outputs=["request"],
                ),
                dict(
                    id="cell",
                    path=sys.executable,
                    args="-m robot_planner.dora_bridge cell",
                    env={"RP_WORLD": str(config.resolve())},
                    inputs={"request": "bridge/request"},
                    outputs=["reply"],
                ),
            ]
        }
        graph_path = output / "dataflow.yml"
        graph_path.write_text(yaml.safe_dump(graph), encoding="utf-8")
        try:
            environment = dict(os.environ, PYTHONPATH=str(root))
            self.process = subprocess.Popen(
                [
                    sys.executable,
                    "-c",
                    "from dora_cli import py_main; py_main()",
                    "run",
                    str(graph_path.resolve()),
                ],
                cwd=output,
                env=environment,
                stdout=self.log,
                stderr=subprocess.STDOUT,
                creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
            )
            self.connection, _ = self.listener.accept()
            self.connection.settimeout(12)
            self.stream = self.connection.makefile("rwb")
            handshake = json.loads(self.stream.readline(4096))
            if not secrets.compare_digest(handshake.get("token", ""), token):
                raise RuntimeError("DORA_HANDSHAKE_FAILED")
            # Do not retain the transient IPC credential in the recorded graph.
            graph["nodes"][0]["env"]["RP_TOKEN"] = "<redacted>"
            graph_path.write_text(yaml.safe_dump(graph), encoding="utf-8")
        except Exception:
            self.close()
            raise
        finally:
            self.listener.close()

    def exchange(self, operation, payload=None):
        self.stream.write(
            (json.dumps(dict(operation=operation, payload=payload)) + "\n").encode()
        )
        self.stream.flush()
        line = self.stream.readline(1024 * 1024)
        if not line:
            raise ConnectionError("DORA_CONNECTION_CLOSED")
        reply = json.loads(line)
        if "error" in reply:
            raise ConnectionError(reply["error"])
        return reply["payload"]

    def capture(self):
        return Scene.from_payload(self.exchange("capture"))

    def execute(self, command):
        return self.exchange("execute", command.payload())

    def status(self, request_id):
        return self.exchange("status", request_id)

    def close(self):
        try:
            if self.stream:
                self.stream.write(b'{"operation":"shutdown"}\n')
                self.stream.flush()
        except (OSError, ValueError):
            pass
        if self.stream:
            self.stream.close()
        if self.connection:
            self.connection.close()
        if self.process:
            try:
                self.process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.process.terminate()
                self.process.wait(timeout=5)
        self.log.close()


def bridge(node):
    from estun_platform.dora_moveall import DoraAdapters, send

    adapter = DoraAdapters(node)
    with socket.create_connection(
        ("127.0.0.1", int(os.environ["RP_PORT"])), timeout=10
    ) as connection:
        connection.settimeout(None)
        with connection.makefile("rwb") as stream:
            stream.write(
                (json.dumps(dict(token=os.environ["RP_TOKEN"])) + "\n").encode()
            )
            stream.flush()
            try:
                while line := stream.readline(1024 * 1024):
                    request = json.loads(line)
                    if request["operation"] == "shutdown":
                        break
                    try:
                        reply = {
                            "payload": adapter.exchange(
                                request["operation"], request.get("payload")
                            )
                        }
                    except Exception as error:
                        reply = {"error": str(error)}
                    stream.write((json.dumps(reply) + "\n").encode())
                    stream.flush()
            finally:
                send(node, "request", {"operation": "shutdown"})


def cell(node):
    from estun_platform.dora_moveall import send
    from estun_platform.simulation import SimulatedCell

    snapshot = json.loads(Path(os.environ["RP_WORLD"]).read_text(encoding="utf-8"))
    world = SimulatedCell(
        parts=[
            Part(f"part-{i+1}", snapshot["object"]["id"], (0.1 + i * 0.06, 0.1, 0.1))
            for i in range(snapshot["count"])
        ],
        fault=snapshot["fault"],
    )
    world.model_revision = snapshot["workstation"]["model"]
    world.calibration_revision = snapshot["workstation"]["calibration"]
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
                result = world.capture().payload()
            elif operation == "execute":
                value = request["payload"]
                result = world.execute(
                    SkillCommand(**dict(value, position_m=tuple(value["position_m"])))
                )
            elif operation == "status":
                result = world.status(request["payload"])
            else:
                raise ValueError("UNKNOWN_OPERATION")
            reply = dict(correlation=request["correlation"], payload=result)
        except Exception as error:
            reply = dict(correlation=request["correlation"], error=str(error))
        send(node, "reply", reply)


if __name__ == "__main__":
    from dora import Node

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("role", choices=["bridge", "cell"])
    args = parser.parse_args()
    {"bridge": bridge, "cell": cell}[args.role](Node())
