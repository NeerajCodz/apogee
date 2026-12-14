"""Validation for APOGEE's version 1 recorded-telemetry interchange format."""

from __future__ import annotations

import math
from typing import Any


class TelemetryError(ValueError):
    """A recording does not meet the version 1 contract."""


def _mapping(value: Any, path: str, keys: set[str]) -> dict[str, Any]:
    if not isinstance(value, dict) or set(value) != keys:
        raise TelemetryError(f"{path}: expected exactly {sorted(keys)}")
    return value


def _number(value: Any, path: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TelemetryError(f"{path}: expected a finite number")
    try:
        result = float(value)
    except OverflowError as exc:
        raise TelemetryError(f"{path}: expected a finite number") from exc
    if not math.isfinite(result):
        raise TelemetryError(f"{path}: expected a finite number")
    return result


def _vector(value: Any, size: int, path: str) -> tuple[float, ...]:
    if not isinstance(value, list) or len(value) != size:
        raise TelemetryError(f"{path}: expected an array of {size} numbers")
    return tuple(_number(v, f"{path}[{i}]") for i, v in enumerate(value))


def _pose(value: Any, path: str) -> None:
    pose = _mapping(value, path, {"position_m", "orientation_wxyz"})
    _vector(pose["position_m"], 3, f"{path}.position_m")
    q = _vector(pose["orientation_wxyz"], 4, f"{path}.orientation_wxyz")
    if not math.isclose(math.hypot(*q), 1.0, abs_tol=1e-5, rel_tol=0.0):
        raise TelemetryError(
            f"{path}.orientation_wxyz: quaternion must have unit length"
        )


def parse_recording(value: Any) -> dict[str, Any]:
    """Validate a decoded recording, returning it unchanged or raising TelemetryError.

    This validates structure and semantic invariants without a third-party schema
    dependency. Callers reading JSON should reject NaN/Infinity before or here.
    """
    recording = _mapping(
        value, "$", {"schema_version", "frame", "units", "pad", "samples"}
    )
    if type(recording["schema_version"]) is not int or recording["schema_version"] != 1:
        raise TelemetryError(
            "$.schema_version: unsupported version (expected integer 1)"
        )
    if recording["frame"] != "world_z_up_body_z_thrust_wxyz":
        raise TelemetryError("$.frame: unsupported coordinate convention")
    if recording["units"] != "SI":
        raise TelemetryError("$.units: expected SI")
    _pose(recording["pad"], "$.pad")
    samples = recording["samples"]
    if not isinstance(samples, list) or not samples:
        raise TelemetryError("$.samples: expected a non-empty array")
    previous = -1.0
    for i, sample_value in enumerate(samples):
        path = f"$.samples[{i}]"
        sample = _mapping(sample_value, path, {"time_s", "rocket", "action", "outcome"})
        time_s = _number(sample["time_s"], f"{path}.time_s")
        if time_s < 0 or time_s <= previous:
            raise TelemetryError(
                f"{path}.time_s: expected nonnegative, strictly increasing time"
            )
        previous = time_s
        _pose(sample["rocket"], f"{path}.rocket")
        if sample["action"] is not None:
            action = _vector(sample["action"], 4, f"{path}.action")
            if any(abs(v) > 1.0 for v in action):
                raise TelemetryError(f"{path}.action: values must lie in [-1, 1]")
        outcome = sample["outcome"]
        if outcome is not None and (
            not isinstance(outcome, str)
            or outcome not in {"landed", "crashed", "out_of_bounds", "timeout"}
        ):
            raise TelemetryError(f"{path}.outcome: invalid episode outcome")
        if outcome is not None and i != len(samples) - 1:
            raise TelemetryError(
                f"{path}.outcome: outcome is only permitted in the final sample"
            )
    return recording


def world_to_viewer_vector(
    xyz: tuple[float, float, float],
) -> tuple[float, float, float]:
    """Change coordinates from APOGEE Z-up to a right-handed Three.js Y-up basis."""
    x, y, z = xyz
    return (x, z, -y)


def _multiply(
    a: tuple[float, float, float, float], b: tuple[float, float, float, float]
) -> tuple[float, float, float, float]:
    w, x, y, z = a
    v, i, j, k = b
    return (
        w * v - x * i - y * j - z * k,
        w * i + x * v + y * k - z * j,
        w * j - x * k + y * v + z * i,
        w * k + x * j - y * i + z * v,
    )


def world_to_viewer_quaternion(
    q: tuple[float, float, float, float],
) -> tuple[float, float, float, float]:
    """Change both world and body bases; input/output quaternion order is w,x,y,z."""
    h = math.sqrt(0.5)
    basis = (h, -h, 0.0, 0.0)
    inverse = (h, h, 0.0, 0.0)
    return _multiply(_multiply(basis, q), inverse)
