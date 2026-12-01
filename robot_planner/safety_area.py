"""Shared TCP safety box in controller World millimetres."""

from dataclasses import dataclass
import math
from numbers import Real


@dataclass(frozen=True)
class SafetyArea:
    x_mm: tuple[float, float]
    y_mm: tuple[float, float]
    z_mm: tuple[float, float]


DEFAULT_SAFETY_AREA = SafetyArea((-1000.0, 1000.0), (-330.81, 398.89), (15.2, 1000.0))


class SafetyAreaError(ValueError):
    code = "SAFETY_AREA_INVALID"

    def __init__(self):
        super().__init__(self.code)


def validate_safety_area(value) -> SafetyArea:
    """Validate a complete box and detach it from mutable input sequences."""
    keys = ("x_mm", "y_mm", "z_mm")
    if not isinstance(value, dict) or set(value) != set(keys):
        raise SafetyAreaError()
    axes = []
    for key in keys:
        pair = value[key]
        if not isinstance(pair, (list, tuple)) or len(pair) != 2:
            raise SafetyAreaError()
        low, high = pair
        limit = 200 if key == "z_mm" else 1500
        minimum = 0 if key == "z_mm" else -1500
        if (any(isinstance(v, bool) or not isinstance(v, Real) for v in pair)
                or not minimum <= low <= limit or not minimum <= high <= 1500
                or not all(math.isfinite(v) for v in pair) or high - low < 10):
            raise SafetyAreaError()
        axes.append((float(low), float(high)))
    return SafetyArea(*axes)


def area_to_dict(area: SafetyArea) -> dict:
    return {key: list(getattr(area, key)) for key in ("x_mm", "y_mm", "z_mm")}


def world_mm_inside(area: SafetyArea, x, y, z) -> bool:
    return all(low <= value <= high for (low, high), value in
               zip((area.x_mm, area.y_mm, area.z_mm), (x, y, z)))


def z_floor_m(area: SafetyArea) -> float:
    return area.z_mm[0] / 1000


_active_area = DEFAULT_SAFETY_AREA


def active_safety_area() -> SafetyArea:
    return _active_area


def set_active_safety_area(area: SafetyArea) -> None:
    global _active_area
    _active_area = validate_safety_area(area_to_dict(area))
