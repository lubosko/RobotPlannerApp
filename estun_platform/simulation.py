"""Synthetic world shared by the mock robot and snapshot camera. No hardware I/O."""

from .task_models import Part, Scene, SkillCommand


class SimulatedCell:
    def __init__(self, parts=None, fault=None):
        self.source = {part.part_id: part for part in (parts if parts is not None else [
            Part(f"gear-{i+1}", "Gear_A", (0.1 + i*0.08, 0.1, 0.1)) for i in range(3)])}
        self.destinations = {}
        self.held = None
        self.revision = 0
        self.scan_count = 0
        self.fault = fault
        self.commands = {}
        self.dispatch_count = 0
        self.model_revision = "synthetic-model-v1"
        self.calibration_revision = "synthetic-calibration-v1"

    def capture(self):
        self.scan_count += 1
        return Scene(f"scan-{self.scan_count}", str(self.revision), tuple(self.source.values()),
                     tuple(self.destinations.items()), self.held, valid=self.fault != "camera",
                     model_revision=self.model_revision,calibration_revision=self.calibration_revision)

    def execute(self, command: SkillCommand):
        command.validate()
        if command.request_id in self.commands:
            previous = self.commands[command.request_id]
            if previous[0] != command.payload():
                raise ValueError("Request ID reused with a different command")
            return previous[1]
        if (command.scene_revision != str(self.revision)
                or command.model_revision != self.model_revision
                or command.calibration_revision != self.calibration_revision):
            raise ValueError("Stale scene or unsupported model/calibration")
        self.dispatch_count += 1
        result = "complete"
        if command.kind == "pick":
            if self.held is not None or command.part_id not in self.source:
                result = "fault"
            elif self.fault != "grip":
                part = self.source[command.part_id]
                if tuple(command.position_m) != part.position_m:
                    raise ValueError("Pick target does not match the locked scene")
                del self.source[command.part_id]
                self.held = command.part_id
        elif self.held != command.part_id or command.slot in self.destinations:
            result = "fault"
        elif self.fault != "place":
            self.destinations[command.slot] = self.held
            self.held = None
        self.revision += 1
        self.commands[command.request_id] = (command.payload(), result)
        if self.fault == "disconnect":
            raise ConnectionError("Reply lost after simulated execution")
        return result

    def status(self, request_id):
        return self.commands.get(request_id, (None, "unknown"))[1]
