"""Internal contracts, not an ESTUN wire protocol."""

from dataclasses import asdict, dataclass
import math


@dataclass(frozen=True)
class PickRequest:
    run_id: str
    task_id: str
    request_id: str
    part_id: str
    destination: str
    scene_revision: str
    calibration_revision: str
    model_revision: str
    position_m: tuple[float, float, float]
    orientation_xyzw: tuple[float, float, float, float]
    frame_id: str = "base_link"
    skill: str = "pick_place_demo"
    schema_version: int = 1

    def validate(self) -> None:
        for field in (self.run_id, self.task_id, self.request_id, self.part_id,
                      self.destination, self.scene_revision,
                      self.calibration_revision, self.model_revision):
            if not isinstance(field, str) or not field.strip():
                raise ValueError("Identifiers and revisions must be non-empty strings")
        if self.schema_version != 1 or self.frame_id != "base_link":
            raise ValueError("Unsupported schema or target frame")
        if self.skill != "pick_place_demo":
            raise ValueError("Only the simulated demo skill is approved")
        if len(self.position_m) != 3 or len(self.orientation_xyzw) != 4:
            raise ValueError("Pose must contain xyz and quaternion xyzw")
        values = (*self.position_m, *self.orientation_xyzw)
        if not all(isinstance(v, (int, float)) and not isinstance(v, bool)
                   and math.isfinite(v) for v in values):
            raise ValueError("Pose must contain finite numbers")
        if not math.isclose(sum(v*v for v in self.orientation_xyzw), 1, abs_tol=1e-6):
            raise ValueError("Quaternion must have unit norm")

    def payload(self) -> dict:
        self.validate()
        return asdict(self)
