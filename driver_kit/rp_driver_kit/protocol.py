# SPDX-License-Identifier: Apache-2.0
"""Blocking JSON-lines protocol; SDKs must be loaded inside the factory."""

import json
import os
from pathlib import Path
import shutil
import sys
import traceback

from .errors import DriverError


class Driver:
    """Override the seven operations; methods return contract result objects.

    capture must open the only device if needed. Device state, licence policy,
    SDK settings and hardware timeouts belong to the concrete driver.
    """

    def describe(self):
        raise NotImplementedError

    def list_devices(self):
        raise NotImplementedError

    def open(self, serial=None, settings=None):
        raise NotImplementedError

    def capture(self, output, settings=None, frames=None):
        raise NotImplementedError

    def get_settings(self):
        raise NotImplementedError

    def set_settings(self, settings):
        raise NotImplementedError

    def close(self):
        raise NotImplementedError


def _settings(value):
    if not isinstance(value, dict) or any(not isinstance(group, dict) for group in value.values()):
        raise DriverError("REQUEST_INVALID", "settings must be an object of channel objects")


def _request(request):
    if not isinstance(request, dict) or type(request.get("id")) is not int:
        raise DriverError("REQUEST_INVALID", "id must be an integer")
    op = request.get("op")
    allowed = {
        "describe": set(), "list_devices": set(), "open": {"serial", "settings"},
        "capture": {"output", "settings", "frames"}, "get_settings": set(),
        "set_settings": {"settings"}, "close": set(),
    }
    if not isinstance(op, str) or op not in allowed:
        raise DriverError("REQUEST_INVALID", "Unknown operation")
    params = request.get("params", {})
    if not isinstance(params, dict) or params.keys() - allowed[op]:
        raise DriverError("REQUEST_INVALID", "Unknown or invalid parameters")
    if "settings" in params and params["settings"] is not None:
        _settings(params["settings"])
    if op == "set_settings" and params.get("settings") is None:
        raise DriverError("REQUEST_INVALID", "settings is required")
    if op == "open" and params.get("serial") is not None and not isinstance(params["serial"], str):
        raise DriverError("REQUEST_INVALID", "serial must be a string or null")
    if op == "capture":
        if not isinstance(params.get("output"), str) or not params["output"]:
            raise DriverError("REQUEST_INVALID", "output must be a nonempty path")
        frames = params.get("frames")
        if frames is not None and (type(frames) is not int or frames < 1):
            raise DriverError("REQUEST_INVALID", "frames must be a positive integer or null")
    return op, params


def serve(factory):
    """Reserve stdout, then construct a driver and serve until EOF or fatal error.

    Call with a factory that imports the vendor SDK lazily. The duplicate pipe
    is non-inheritable; child processes inherit only redirected diagnostics.
    """
    sys.stdout.flush()
    protocol_fd = os.dup(sys.stdout.fileno())
    os.set_inheritable(protocol_fd, False)
    protocol = os.fdopen(protocol_fd, "w", encoding="utf-8", buffering=1, newline="\n")
    os.dup2(sys.stderr.fileno(), 1)
    sys.stdout = sys.stderr
    driver = None
    startup_error = None
    try:
        try:
            driver = factory()
        except Exception as error:
            startup_error = error
        # Parse bytes as UTF-8 JSON, independently of the Windows locale.
        for line in sys.stdin.buffer:
            request_id = None
            output = None
            owns_output = False
            try:
                request = json.loads(line, parse_constant=lambda value: (_ for _ in ()).throw(ValueError(value)))
                if isinstance(request, dict) and type(request.get("id")) is int:
                    request_id = request["id"]
                op, params = _request(request)
                if startup_error is not None:
                    raise startup_error
                if op == "capture":
                    output = Path(params["output"])
                    if output.exists() or output.is_symlink() or not output.parent.is_dir():
                        raise DriverError("OUTPUT_INVALID", "output must not exist and its parent must exist")
                    owns_output = True
                result = getattr(driver, op)(**params)
                if not isinstance(result, dict):
                    raise TypeError("Driver operations must return objects")
                response = {"id": request_id, "ok": True, "result": result}
                # Check serialization before sending any bytes to the host.
                encoded = json.dumps(response, ensure_ascii=False, allow_nan=False)
                fatal = False
            except Exception as error:
                if owns_output and output.is_dir() and not output.is_symlink():
                    try:
                        shutil.rmtree(output)
                    except OSError:
                        traceback.print_exc(file=sys.stderr)
                if not isinstance(error, DriverError):
                    if isinstance(error, (ValueError, json.JSONDecodeError)) and request_id is None:
                        error = DriverError("REQUEST_INVALID", str(error))
                    else:
                        traceback.print_exc(file=sys.stderr)
                        error = DriverError("INTERNAL", str(error), fatal=startup_error is not None)
                fatal = error.fatal
                encoded = json.dumps({"id": request_id, "ok": False, "error": {
                    "code": error.code, "message": str(error), "fatal": fatal,
                }}, ensure_ascii=False)
            protocol.write(encoded + "\n")
            protocol.flush()
            if fatal:
                break
    finally:
        if driver is not None:
            try:
                driver.close()
            except Exception:
                traceback.print_exc(file=sys.stderr)
        protocol.close()
