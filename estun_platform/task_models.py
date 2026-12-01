"""Manufacturer-independent contracts for the simulated MoveAll workflow."""

from dataclasses import asdict, dataclass
import math


def finite(values):
    return all(type(x) in (int, float) and math.isfinite(x) for x in values)


@dataclass(frozen=True)
class Part:
    part_id: str
    object_type: str
    position_m: tuple[float, float, float]
    confidence: float = 1.0

    def validate(self):
        if not self.part_id or not self.object_type or len(self.position_m) != 3:
            raise ValueError("Invalid part identity or position")
        if not finite((*self.position_m, self.confidence)) or not 0 <= self.confidence <= 1:
            raise ValueError("Invalid part measurements")


@dataclass(frozen=True)
class Scene:
    scene_id: str
    revision: str
    source: tuple[Part, ...]
    destinations: tuple[tuple[int, str], ...]
    held_part: str | None
    valid: bool = True
    model_revision: str = "synthetic-model-v1"
    calibration_revision: str = "synthetic-calibration-v1"

    def validate(self):
        if self.valid is not True or not self.scene_id or not self.revision:
            raise ValueError("Invalid camera snapshot")
        for part in self.source:
            part.validate()
        ids = [part.part_id for part in self.source]
        slots = [slot for slot, _ in self.destinations]
        placed = [part for _, part in self.destinations]
        if len(ids) != len(set(ids)) or len(slots) != len(set(slots)) or len(placed) != len(set(placed)):
            raise ValueError("Duplicate scene identities")
        if any(type(slot) is not int or slot < 0 or not part for slot, part in self.destinations):
            raise ValueError("Invalid destination occupancy")
        if set(ids) & set(placed) or self.held_part in set(ids + placed):
            raise ValueError("Part appears in conflicting locations")

    def payload(self):
        return asdict(self)

    @classmethod
    def from_payload(cls, value):
        data = dict(value)
        data["source"] = tuple(Part(**dict(part, position_m=tuple(part["position_m"]))) for part in data["source"])
        data["destinations"] = tuple(tuple(item) for item in data["destinations"])
        scene = cls(**data)
        scene.validate()
        return scene


@dataclass(frozen=True)
class PalletGrid:
    rows: int = 1
    columns: int = 3
    spacing_m: tuple[float, float] = (0.1, 0.1)
    origin_m: tuple[float, float, float] = (0.6, 0.0, 0.1)
    yaw_rad: float = 0.0

    def validate(self):
        if type(self.rows) is not int or type(self.columns) is not int or min(self.rows, self.columns) < 1:
            raise ValueError("Grid dimensions must be positive integers")
        if len(self.spacing_m) != 2 or len(self.origin_m) != 3:
            raise ValueError("Invalid grid coordinates")
        if not finite((*self.spacing_m, *self.origin_m, self.yaw_rad)) or min(self.spacing_m) <= 0:
            raise ValueError("Grid coordinates must be finite and spacing positive")

    @property
    def capacity(self):
        return self.rows * self.columns

    def position(self, slot):
        self.validate()
        if type(slot) is not int or not 0 <= slot < self.capacity:
            raise ValueError("Destination is outside the pallet")
        x = (slot % self.columns) * self.spacing_m[0]
        y = (slot // self.columns) * self.spacing_m[1]
        c, s = math.cos(self.yaw_rad), math.sin(self.yaw_rad)
        return (self.origin_m[0] + c*x - s*y, self.origin_m[1] + s*x + c*y, self.origin_m[2])


@dataclass(frozen=True)
class MoveAllRequest:
    run_id: str
    task_id: str
    object_type: str = "Gear_A"
    source: str = "Pallet_A"
    destination: str = "Pallet_B"
    confidence_min: float = 0.95
    model_revision: str = "synthetic-model-v1"
    calibration_revision: str = "synthetic-calibration-v1"

    def validate(self):
        if any(not isinstance(value, str) or not value.strip() for value in (
                self.run_id, self.task_id, self.object_type, self.source, self.destination,
                self.model_revision, self.calibration_revision)):
            raise ValueError("Task identifiers must be non-empty")
        if self.source == self.destination or not finite((self.confidence_min,)) or not 0 <= self.confidence_min <= 1:
            raise ValueError("Invalid task zones or confidence threshold")


@dataclass(frozen=True)
class SkillCommand:
    request_id: str
    task_id: str
    kind: str
    part_id: str
    slot: int
    position_m: tuple[float, float, float]
    scene_revision: str
    model_revision: str
    calibration_revision: str

    def validate(self):
        if self.kind not in ("pick", "place") or type(self.slot) is not int or self.slot < 0:
            raise ValueError("Unsupported skill or destination")
        if len(self.position_m) != 3 or not finite(self.position_m):
            raise ValueError("Invalid target position")
        if any(not isinstance(x, str) or not x.strip() for x in (
                self.request_id, self.task_id, self.part_id, self.scene_revision,
                self.model_revision, self.calibration_revision)):
            raise ValueError("Missing command identity or revision")

    def payload(self):
        self.validate()
        return asdict(self)
