"""Read-only controller connectivity monitoring with explicit protocol gating."""

from __future__ import annotations

import socket
import threading
import time


class ControllerMonitor:
    """Probe a configured controller socket without sending controller commands."""

    def __init__(self, workstation):
        self.lock = threading.RLock()
        self.closing = threading.Event()
        self.host = None
        self.port = None
        self.protocol = None
        self.last = {}
        self.configure(workstation)
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def configure(self, workstation):
        controller = workstation.get("controller") or {}
        with self.lock:
            self.host = controller.get("host")
            self.port = controller.get("port")
            self.protocol = controller.get("protocol")
            self.last = {
                "configured": bool(self.host and self.port and self.protocol),
                "connected": False,
                "telemetry_available": False,
                "host": self.host,
                "port": self.port,
                "protocol": self.protocol,
                "last_probe_ns": None,
                "latency_ms": None,
                "error_code": (
                    None
                    if self.host and self.port and self.protocol
                    else "CONTROLLER_CONFIGURATION_REQUIRED"
                ),
                "capabilities": {
                    "joint_state": False,
                    "tcp": False,
                    "alarms": False,
                    "io_readback": False,
                    "hold": False,
                    "stop": False,
                    "reset": False,
                    "program_select": False,
                    "program_stop": False,
                    "physical_motion": False,
                },
            }

    def probe(self, timeout=1.0):
        with self.lock:
            host, port, protocol = self.host, self.port, self.protocol
        started = time.perf_counter()
        result = {
            "configured": bool(host and port and protocol),
            "connected": False,
            "telemetry_available": False,
            "host": host,
            "port": port,
            "protocol": protocol,
            "last_probe_ns": time.time_ns(),
            "latency_ms": None,
            "error_code": None,
            "capabilities": {"physical_motion": False},
        }
        if not result["configured"]:
            result["error_code"] = "CONTROLLER_CONFIGURATION_REQUIRED"
        else:
            try:
                with socket.create_connection((host, int(port)), timeout=timeout):
                    result["connected"] = True
                    result["latency_ms"] = round(
                        (time.perf_counter() - started) * 1000, 2
                    )
                    # Connectivity alone cannot prove a telemetry protocol or capabilities.
                    result["error_code"] = "CONTROLLER_PROTOCOL_NOT_COMMISSIONED"
            except (OSError, ValueError, TypeError):
                result["error_code"] = "CONTROLLER_UNREACHABLE"
        with self.lock:
            self.last = result
        return dict(result)

    def status(self):
        with self.lock:
            return dict(self.last)

    def close(self):
        self.closing.set()
        self.thread.join(timeout=3)

    def _run(self):
        while not self.closing.wait(2.0):
            self.probe()
