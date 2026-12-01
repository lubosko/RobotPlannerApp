# SPDX-License-Identifier: Apache-2.0
"""Optional schema validation before a concrete driver writes SDK properties."""

import math

from .errors import DriverError


def validate_settings(settings, schema, ranges=None):
    """Check every requested value, including manual values in automatic mode.

    Drivers still decide write order, skip manual writes while automatic mode
    is on, and report actual readbacks. Device ranges override schema bounds.
    """
    if not isinstance(settings, dict):
        raise DriverError("SETTINGS_INVALID", "settings must be an object")
    ranges = ranges or {}
    for channel, group in settings.items():
        if channel not in schema or not isinstance(group, dict):
            raise DriverError("SETTINGS_INVALID", f"Unknown or invalid channel: {channel}")
        for name, value in group.items():
            label = f"{channel}.{name}"
            rule = schema[channel].get(name)
            if rule is None:
                raise DriverError("SETTINGS_INVALID", f"Unknown setting: {label}")
            kind = rule["type"]
            valid = {"boolean": type(value) is bool, "integer": type(value) is int,
                     "number": type(value) in (int, float) and math.isfinite(value),
                     "string": isinstance(value, str)}.get(kind, False)
            if not valid or "enum" in rule and value not in rule["enum"]:
                raise DriverError("SETTINGS_INVALID", f"Invalid value: {label}")
            limits = ranges.get(channel, {}).get(name, {})
            low = limits.get("min", rule.get("minimum"))
            high = limits.get("max", rule.get("maximum"))
            step = limits.get("step", rule.get("step"))
            if kind in ("integer", "number"):
                if low is not None and value < low or high is not None and value > high:
                    raise DriverError("SETTINGS_INVALID", f"Value out of range: {label}")
                if step is not None and step > 0:
                    steps = (value - (low or 0)) / step
                    if not math.isclose(steps, round(steps), abs_tol=1e-7):
                        raise DriverError("SETTINGS_INVALID", f"Invalid step: {label}")
