"""Validation and builders for APOGEE's version 2 realistic physics telemetry format."""

from __future__ import annotations

import math
from typing import Any

from .v1 import TelemetryError

PHYSICS_V2_KEYS: frozenset[str] = frozenset(
    {
        "mass_kg",
        "propellant_kg",
        "propellant_fraction",
        "lox_fraction",
        "fuel_fraction",
        "com_body_m",
        "cop_body_m",
        "inertia_diag_kgm2",
        "thrust_n",
        "thrust_vector_world_n",
        "gimbal_rad",
        "rcs_torque_body_nm",
        "wind_world_mps",
        "drag_world_n",
        "gravity_world_mps2",
        "dynamic_pressure_pa",
        "air_density_kgm3",
        "mach",
        "nozzle_temp_k",
        "leg_deploy",
        "ground_contact_n",
    }
)

_PHYSICS_VECTORS: dict[str, int] = {
    "com_body_m": 3,
    "cop_body_m": 3,
    "inertia_diag_kgm2": 3,
    "thrust_vector_world_n": 3,
    "gimbal_rad": 2,
    "rcs_torque_body_nm": 3,
    "wind_world_mps": 3,
    "drag_world_n": 3,
    "gravity_world_mps2": 3,
}

_PHYSICS_SCALARS: frozenset[str] = PHYSICS_V2_KEYS - set(_PHYSICS_VECTORS)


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
    if not math.isclose(math.hypot(*q), 1.0, abs_tol=1e-4, rel_tol=0.0):
        raise TelemetryError(
            f"{path}.orientation_wxyz: quaternion must have unit length"
        )


def _validate_vehicle(value: Any, path: str) -> None:
    if not isinstance(value, dict):
        raise TelemetryError(f"{path}: expected a vehicle metadata object")
    required_str = ("material_preset",)
    required_pos = (
        "hull_length_m",
        "hull_radius_m",
        "dry_mass_kg",
        "max_propellant_kg",
        "max_thrust_n",
    )
    for key in required_str:
        if key not in value or not isinstance(value[key], str) or not value[key]:
            raise TelemetryError(f"{path}.{key}: expected a non-empty string")
    for key in required_pos:
        if key not in value:
            raise TelemetryError(f"{path}.{key}: missing required numeric field")
        num = _number(value[key], f"{path}.{key}")
        if num <= 0.0:
            raise TelemetryError(f"{path}.{key}: expected a positive number")


def _validate_environment(value: Any, path: str) -> None:
    if not isinstance(value, dict):
        raise TelemetryError(f"{path}: expected an environment metadata object")
    if (
        "planet" not in value
        or not isinstance(value["planet"], str)
        or not value["planet"]
    ):
        raise TelemetryError(f"{path}.planet: expected a non-empty string")
    if "gravity_surface_mps2" not in value:
        raise TelemetryError(f"{path}.gravity_surface_mps2: missing field")
    if _number(value["gravity_surface_mps2"], f"{path}.gravity_surface_mps2") <= 0.0:
        raise TelemetryError(f"{path}.gravity_surface_mps2: must be positive")
    if "mean_wind_mps" not in value:
        raise TelemetryError(f"{path}.mean_wind_mps: missing field")
    _vector(value["mean_wind_mps"], 3, f"{path}.mean_wind_mps")
    if "turbulence_intensity" not in value:
        raise TelemetryError(f"{path}.turbulence_intensity: missing field")
    if _number(value["turbulence_intensity"], f"{path}.turbulence_intensity") < 0.0:
        raise TelemetryError(f"{path}.turbulence_intensity: must be nonnegative")


def _validate_physics(value: Any, path: str) -> None:
    phys = _mapping(value, path, set(PHYSICS_V2_KEYS))
    for key, size in _PHYSICS_VECTORS.items():
        vec = _vector(phys[key], size, f"{path}.{key}")
        if key == "inertia_diag_kgm2" and any(v <= 0.0 for v in vec):
            raise TelemetryError(f"{path}.{key}: inertia components must be positive")
    for key in _PHYSICS_SCALARS:
        num = _number(phys[key], f"{path}.{key}")
        if (
            key
            in (
                "mass_kg",
                "nozzle_temp_k",
            )
            and num <= 0.0
        ):
            raise TelemetryError(f"{path}.{key}: must be positive")
        if (
            key
            in (
                "propellant_kg",
                "thrust_n",
                "dynamic_pressure_pa",
                "air_density_kgm3",
                "mach",
                "ground_contact_n",
            )
            and num < 0.0
        ):
            raise TelemetryError(f"{path}.{key}: must be nonnegative")
        if key in (
            "propellant_fraction",
            "lox_fraction",
            "fuel_fraction",
            "leg_deploy",
        ) and not (0.0 <= num <= 1.0 + 1e-9):
            raise TelemetryError(f"{path}.{key}: must lie in [0, 1]")


def parse_recording_v2(value: Any) -> dict[str, Any]:
    """Validate a decoded Telemetry v2 recording, returning it unchanged or raising TelemetryError."""
    recording = _mapping(
        value,
        "$",
        {
            "schema_version",
            "frame",
            "units",
            "pad",
            "vehicle",
            "environment",
            "samples",
        },
    )
    if type(recording["schema_version"]) is not int or recording["schema_version"] != 2:
        raise TelemetryError(
            "$.schema_version: unsupported version (expected integer 2)"
        )
    if recording["frame"] != "world_z_up_body_z_thrust_wxyz":
        raise TelemetryError("$.frame: unsupported coordinate convention")
    if recording["units"] != "SI":
        raise TelemetryError("$.units: expected SI")
    _pose(recording["pad"], "$.pad")
    _validate_vehicle(recording["vehicle"], "$.vehicle")
    _validate_environment(recording["environment"], "$.environment")

    samples = recording["samples"]
    if not isinstance(samples, list) or not samples:
        raise TelemetryError("$.samples: expected a non-empty array")

    previous = -1.0
    for i, sample_value in enumerate(samples):
        path = f"$.samples[{i}]"
        sample = _mapping(
            sample_value, path, {"time_s", "rocket", "action", "outcome", "physics"}
        )
        time_s = _number(sample["time_s"], f"{path}.time_s")
        if time_s < 0.0 or time_s <= previous:
            raise TelemetryError(
                f"{path}.time_s: expected nonnegative, strictly increasing time"
            )
        previous = time_s
        _pose(sample["rocket"], f"{path}.rocket")
        if sample["action"] is not None:
            action = _vector(sample["action"], 4, f"{path}.action")
            if any(abs(v) > 1.0 + 1e-6 for v in action):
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
        _validate_physics(sample["physics"], f"{path}.physics")
    return recording


def build_sample_v2(
    *,
    time_s: float,
    position_m: Any,
    orientation_wxyz: Any,
    physics: dict[str, Any],
    action: Any = None,
    outcome: str | None = None,
) -> dict[str, Any]:
    """Construct a JSON-serializable Telemetry v2 sample."""
    q = [float(v) for v in orientation_wxyz]
    norm = math.hypot(*q)
    if norm > 0.0:
        q = [v / norm for v in q]
    return {
        "time_s": float(time_s),
        "rocket": {
            "position_m": [float(v) for v in position_m],
            "orientation_wxyz": q,
        },
        "action": None if action is None else [float(v) for v in action],
        "outcome": outcome,
        "physics": {
            k: ([float(x) for x in v] if isinstance(v, (list, tuple)) else float(v))
            for k, v in physics.items()
        },
    }


def build_recording_v2(
    *,
    samples: list[dict[str, Any]],
    vehicle: dict[str, Any],
    environment: dict[str, Any],
    pad_position_m: tuple[float, float, float] = (0.0, 0.0, 0.0),
    pad_orientation_wxyz: tuple[float, float, float, float] = (1.0, 0.0, 0.0, 0.0),
) -> dict[str, Any]:
    """Construct and validate a complete Telemetry v2 recording payload."""
    recording: dict[str, Any] = {
        "schema_version": 2,
        "frame": "world_z_up_body_z_thrust_wxyz",
        "units": "SI",
        "pad": {
            "position_m": [float(v) for v in pad_position_m],
            "orientation_wxyz": [float(v) for v in pad_orientation_wxyz],
        },
        "vehicle": dict(vehicle),
        "environment": dict(environment),
        "samples": list(samples),
    }
    return parse_recording_v2(recording)
