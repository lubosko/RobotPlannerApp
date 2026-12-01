"""Canonical versioned joint state contract shared by all transport nodes."""

from __future__ import annotations

import math
import time


SOURCES = {"controller", "simulation", "replay"}


def joint_state(
    *,
    model_id: str,
    model_version: str,
    source: str,
    sequence: int,
    names: list[str],
    positions: list[float],
    velocities: list[float] | None = None,
    source_time_ns: int | None = None,
    received_time_ns: int | None = None,
) -> dict:
    value = {
        "schema": "JointState.v1",
        "model_id": model_id,
        "model_version": model_version,
        "source": source,
        "sequence": sequence,
        "source_time_ns": source_time_ns,
        "received_time_ns": received_time_ns or time.time_ns(),
        "names": names,
        "positions": positions,
        "velocities": velocities,
    }
    validate_joint_state(value)
    return value


def validate_joint_state(value: dict) -> None:
    if value.get("schema") != "JointState.v1":
        raise ValueError("JOINT_STATE_SCHEMA_UNSUPPORTED")
    if value.get("source") not in SOURCES:
        raise ValueError("JOINT_STATE_SOURCE_INVALID")
    if type(value.get("sequence")) is not int or value["sequence"] < 0:
        raise ValueError("JOINT_STATE_SEQUENCE_INVALID")
    names = value.get("names")
    positions = value.get("positions")
    velocities = value.get("velocities")
    if (
        not isinstance(names, list)
        or not names
        or len(names) != len(set(names))
        or any(not isinstance(name, str) or not name for name in names)
    ):
        raise ValueError("JOINT_STATE_NAMES_INVALID")
    if (
        not isinstance(positions, list)
        or len(positions) != len(names)
        or any(type(item) not in (int, float) or not math.isfinite(item) for item in positions)
    ):
        raise ValueError("JOINT_STATE_POSITIONS_INVALID")
    if velocities is not None and (
        not isinstance(velocities, list)
        or len(velocities) != len(names)
        or any(type(item) not in (int, float) or not math.isfinite(item) for item in velocities)
    ):
        raise ValueError("JOINT_STATE_VELOCITIES_INVALID")
