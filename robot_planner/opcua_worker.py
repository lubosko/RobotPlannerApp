"""Serve vision results over OPC UA using JSON lines on stdin and stdout."""

import asyncio
import hmac
import json
import logging
import os
import sys
import threading


NAMESPACE = "urn:robot-planner:vision"
NODE_TYPES = {
    "Program": "Int16", "Trigger": "Boolean", "Ready": "Boolean",
    "Busy": "Boolean", "Done": "Boolean", "ResultOK": "Boolean",
    "ResultNG": "Boolean", "ReasonCode": "Int16", "Count": "Int16",
    "ModelID": "Int16", "ColorID": "Int16", "CodeText": "String",
    "LengthMm": "Float", "Xmm": "Float", "Ymm": "Float", "AngleDeg": "Float",
    "InspectionId": "UInt32", "Heartbeat": "UInt32", "ErrorCode": "Int16",
    "TriggersIgnored": "UInt32",
}
RESULT_FIELDS = {
    "ReasonCode": "reason_code", "Count": "count", "ModelID": "model_id",
    "ColorID": "color_id", "CodeText": "code_text", "LengthMm": "length_mm",
    "Xmm": "x_mm", "Ymm": "y_mm", "AngleDeg": "angle_deg",
    "InspectionId": "inspection_id",
}


def emit(event, **fields):
    print(json.dumps({"event": event, **fields}, allow_nan=False), flush=True)


def read_stdin(loop, queue):
    """Keep Windows pipe reads off the event loop and its executor."""
    def deliver(value):
        try:
            loop.call_soon_threadsafe(queue.put_nowait, ("command", value))
        except RuntimeError:
            # The daemon reader may outlive a stop command until process exit.
            pass

    try:
        pending = b""
        while True:
            # Raw reads avoid holding a buffered stdin lock during interpreter
            # shutdown when stop arrives while the parent keeps the pipe open.
            chunk = os.read(sys.stdin.fileno(), 65536)
            if not chunk:
                if pending:
                    deliver(pending)
                break
            lines = (pending + chunk).split(b"\n")
            pending = lines.pop()
            for line in lines:
                deliver(line)
    finally:
        deliver(None)


class LoginManager:
    def __init__(self, username, password, user_type, user_role):
        self.username = username
        self.password = password
        self.user_type = user_type
        self.user_role = user_role

    def get_user(self, iserver, username=None, password=None, certificate=None):
        if self.username is not None:
            if not isinstance(username, str) or not isinstance(password, str):
                return None
            if not (hmac.compare_digest(username.encode(), self.username.encode())
                    and hmac.compare_digest(password.encode(), self.password.encode())):
                return None
        # Remote clients must never inherit asyncua's special admin usernames.
        return self.user_type(role=self.user_role)


class VisionServer:
    def __init__(self, config, queue, server_type, ua, user_type, user_role):
        username = config.get("username")
        password = config.get("password")
        if username is not None and (not isinstance(username, str)
                                     or not isinstance(password, str)):
            raise ValueError("Username login requires a username and password")
        self.ua = ua
        self.queue = queue
        self.server = server_type(user_manager=LoginManager(username, password, user_type, user_role))
        self.server.set_identity_tokens([ua.UserNameIdentityToken] if username is not None
                                        else [ua.AnonymousIdentityToken])
        self.server.set_security_policy([ua.SecurityPolicyType.NoSecurity])
        self.endpoint = f"opc.tcp://{config.get('host', '0.0.0.0')}:{config.get('port', 4840)}"
        self.server.set_endpoint(self.endpoint)
        self.namespace = config.get("namespace", NAMESPACE)
        self.nodes = {}
        self.callback_handles = []
        self.program = 0
        self.trigger_high = False
        self.ready = False
        self.busy = False
        self.seq = 0
        self.ignored = 0

    def default(self, name):
        kind = NODE_TYPES[name]
        return False if kind == "Boolean" else "" if kind == "String" else 0.0 if kind == "Float" else 0

    async def write(self, name, value):
        await self.nodes[name].write_value(value, getattr(self.ua.VariantType, NODE_TYPES[name]))

    async def initialize(self):
        await self.server.init()
        index = await self.server.register_namespace(self.namespace)
        vision = await self.server.nodes.objects.add_object(
            self.ua.NodeId("Vision", index), self.ua.QualifiedName("Vision", index))
        for name, kind in NODE_TYPES.items():
            node = await vision.add_variable(self.ua.NodeId(f"Vision.{name}", index),
                                             self.ua.QualifiedName(name, index), self.default(name),
                                             getattr(self.ua.VariantType, kind))
            self.nodes[name] = node
            if name in ("Program", "Trigger"):
                await node.set_writable()

        # Subscribe at the address space: callbacks run for each accepted write,
        # before the write response. Unlike publishing queues, these preserve
        # cross-node order and cannot coalesce a short Trigger pulse.
        for name in ("Program", "Trigger"):
            async def changed(handle, value, name=name):
                self.queue.put_nowait((name, value.Value.Value))

            status, handle = self.server.iserver.aspace.add_datachange_callback(
                self.nodes[name].nodeid, self.ua.AttributeIds.Value, changed)
            status.check()
            self.callback_handles.append(handle)

    async def clear_result(self):
        for name in ("ResultOK", "ResultNG", *RESULT_FIELDS, "ErrorCode"):
            await self.write(name, self.default(name))

    async def finish(self, message):
        # A late or duplicate response must not complete a different check.
        if not self.busy or message.get("seq") != self.seq:
            return
        if message["cmd"] == "error":
            await self.write("ErrorCode", message["error_code"])
        else:
            for name, field in RESULT_FIELDS.items():
                await self.write(name, message[field])
            await self.write("ResultOK", bool(message["ok"]))
            await self.write("ResultNG", not message["ok"])
        # Done is the publication barrier; all payload writes precede it.
        await self.write("Done", True)
        await self.write("Busy", False)
        self.busy = False
        await self.write("Ready", self.ready)

    async def trigger(self, high):
        previous = self.trigger_high
        self.trigger_high = high
        if high == previous:
            return
        if not high:
            await self.write("Done", False)
            return
        if self.busy:
            self.ignored = (self.ignored + 1) & 0xFFFFFFFF
            await self.write("TriggersIgnored", self.ignored)
            emit("ignored_trigger", program=self.program)
            return
        self.seq += 1
        self.busy = True
        await self.write("Busy", True)
        await self.write("Ready", False)
        await self.write("Done", False)
        await self.clear_result()
        if not self.ready:
            # The ready protocol carries no reason: use the specified no-process
            # error rather than asking the parent to start unavailable work.
            await self.finish({"cmd": "error", "seq": self.seq, "error_code": 1})
        else:
            emit("trigger", seq=self.seq, program=self.program)

    async def run(self):
        loop = asyncio.get_running_loop()
        deadline = loop.time() + 1
        heartbeat = 0
        while True:
            if loop.time() >= deadline:
                ticks = int(loop.time() - deadline) + 1
                heartbeat = (heartbeat + ticks) & 0xFFFFFFFF
                deadline += ticks
                await self.write("Heartbeat", heartbeat)
            try:
                kind, value = await asyncio.wait_for(self.queue.get(), max(0, deadline - loop.time()))
            except asyncio.TimeoutError:
                continue
            if kind == "Program":
                self.program = value
            elif kind == "Trigger":
                await self.trigger(value)
            elif value is None:
                return
            else:
                message = json.loads(value)
                command = message["cmd"]
                if command == "stop":
                    return
                if command == "ready":
                    self.ready = bool(message["ready"])
                    await self.write("Ready", self.ready and not self.busy)
                elif command in ("result", "error"):
                    await self.finish(message)
                else:
                    raise ValueError(f"Unexpected command: {command}")

    async def close(self):
        for handle in self.callback_handles:
            self.server.iserver.aspace.delete_datachange_callback(handle)
        await self.server.stop()


async def run():
    queue = asyncio.Queue()
    threading.Thread(target=read_stdin, args=(asyncio.get_running_loop(), queue),
                     name="opcua-stdin", daemon=True).start()
    _, line = await queue.get()
    if line is None:
        return
    config = json.loads(line)
    if config.get("cmd") != "config":
        raise ValueError("The first command must be config")

    from asyncua import Server, ua
    from asyncua.crypto.permission_rules import User, UserRole

    worker = VisionServer(config, queue, Server, ua, User, UserRole.User)
    try:
        await worker.initialize()
        await worker.server.start()
        emit("started", endpoint=worker.endpoint)
        await worker.run()
    finally:
        await worker.close()


def main():
    logging.basicConfig(stream=sys.stderr, level=logging.WARNING)
    try:
        asyncio.run(run())
    except Exception as error:
        emit("failed", error=str(error))
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
