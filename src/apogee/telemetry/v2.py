"""Validation and builders for APOGEE's version 2 realistic physics telemetry format."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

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

PHYSICS_V2_OPTIONAL_KEYS: frozenset[str] = frozenset(
    {
        "slosh_xy_m",
        "slosh_force_body_n",
        "engine_health",
        "engine_throttles",
        "chamber_pressure_pa",
        "exit_pressure_pa",
        "pressure_ratio",
        "g_load",
        "axial_g",
        "lateral_g",
        "stress_ratio",
        "hull_temp_k",
        "aero_heat_flux_w_m2",
        "leg_stroke_m",
        "pad_pos_m",
        "pad_quat_wxyz",
        "pad_vel_mps",
        "sensor_obs",
        "ekf_pos_m",
        "ekf_pos_error_m",
        "ekf_vel_error_mps",
        "ekf_sigma_m",
        "ekf_wind_est_mps",
        "gps_healthy",
        "imu_healthy",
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

_PHYSICS_OPTIONAL_VECTORS: dict[str, int] = {
    "slosh_xy_m": 2,
    "slosh_force_body_n": 3,
    "pad_pos_m": 3,
    "pad_quat_wxyz": 4,
    "pad_vel_mps": 3,
    "sensor_obs": 22,
    "ekf_pos_m": 3,
    "ekf_sigma_m": 3,
    "ekf_wind_est_mps": 3,
}

_PHYSICS_OPTIONAL_BOOLS: frozenset[str] = frozenset({"gps_healthy", "imu_healthy"})

_PHYSICS_SCALARS: frozenset[str] = PHYSICS_V2_KEYS - set(_PHYSICS_VECTORS)

_PHYSICS_OPTIONAL_SCALARS: frozenset[str] = (
    PHYSICS_V2_OPTIONAL_KEYS
    - set(_PHYSICS_OPTIONAL_VECTORS)
    - _PHYSICS_OPTIONAL_BOOLS
    - {"engine_health", "engine_throttles"}
)


def _mapping(
    value: Any,
    path: str,
    required_keys: set[str],
    optional_keys: set[str] | None = None,
) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise TelemetryError(f"{path}: expected a mapping")
    keys = set(value)
    allowed = (
        required_keys if optional_keys is None else (required_keys | optional_keys)
    )
    missing = required_keys - keys
    extra = keys - allowed
    if missing or extra:
        raise TelemetryError(
            f"{path}: expected required {sorted(required_keys)}"
            + (f" (missing={sorted(missing)})" if missing else "")
            + (f" (unexpected={sorted(extra)})" if extra else "")
        )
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


def _bool_list(value: Any, path: str) -> tuple[bool, ...]:
    if not isinstance(value, list) or not value:
        raise TelemetryError(f"{path}: expected a non-empty array of booleans")
    out: list[bool] = []
    for i, item in enumerate(value):
        if not isinstance(item, bool):
            raise TelemetryError(f"{path}[{i}]: expected a boolean")
        out.append(item)
    return tuple(out)


def _float_list(value: Any, path: str) -> tuple[float, ...]:
    if not isinstance(value, list) or not value:
        raise TelemetryError(f"{path}: expected a non-empty array of numbers")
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
    phys = _mapping(
        value,
        path,
        set(PHYSICS_V2_KEYS),
        set(PHYSICS_V2_OPTIONAL_KEYS),
    )
    for key, size in _PHYSICS_VECTORS.items():
        vec = _vector(phys[key], size, f"{path}.{key}")
        if key == "inertia_diag_kgm2" and any(v <= 0.0 for v in vec):
            raise TelemetryError(f"{path}.{key}: inertia components must be positive")
    for key in _PHYSICS_SCALARS:
        num = _number(phys[key], f"{path}.{key}")
        if key in ("mass_kg", "nozzle_temp_k") and num <= 0.0:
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

    # Optional Phase 2/3 fields: validated strictly whenever present
    for key, size in _PHYSICS_OPTIONAL_VECTORS.items():
        if key in phys:
            vec = _vector(phys[key], size, f"{path}.{key}")
            if key == "pad_quat_wxyz" and not math.isclose(
                math.hypot(*vec), 1.0, abs_tol=1e-4, rel_tol=0.0
            ):
                raise TelemetryError(f"{path}.{key}: quaternion must have unit length")
            if key == "ekf_sigma_m" and any(v < 0.0 for v in vec):
                raise TelemetryError(f"{path}.{key}: sigma values must be nonnegative")
    for key in _PHYSICS_OPTIONAL_BOOLS:
        if key in phys and not isinstance(phys[key], bool):
            raise TelemetryError(f"{path}.{key}: expected a boolean")
    if "engine_health" in phys:
        _bool_list(phys["engine_health"], f"{path}.engine_health")
    if "engine_throttles" in phys:
        vals = _float_list(phys["engine_throttles"], f"{path}.engine_throttles")
        if any(not (0.0 <= v <= 1.0 + 1e-9) for v in vals):
            raise TelemetryError(f"{path}.engine_throttles: values must lie in [0, 1]")
    for key in _PHYSICS_OPTIONAL_SCALARS:
        if key not in phys:
            continue
        num = _number(phys[key], f"{path}.{key}")
        if key == "hull_temp_k" and num <= 0.0:
            raise TelemetryError(f"{path}.{key}: must be positive")
        if (
            key
            in (
                "chamber_pressure_pa",
                "exit_pressure_pa",
                "pressure_ratio",
                "g_load",
                "lateral_g",
                "stress_ratio",
                "aero_heat_flux_w_m2",
                "leg_stroke_m",
                "ekf_pos_error_m",
                "ekf_vel_error_mps",
            )
            and num < 0.0
        ):
            raise TelemetryError(f"{path}.{key}: must be nonnegative")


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
            sample_value,
            path,
            {"time_s", "rocket", "action", "outcome", "physics"},
            {"pad"},
        )
        time_s = _number(sample["time_s"], f"{path}.time_s")
        if time_s < 0.0 or time_s <= previous:
            raise TelemetryError(
                f"{path}.time_s: expected nonnegative, strictly increasing time"
            )
        previous = time_s
        _pose(sample["rocket"], f"{path}.rocket")
        if "pad" in sample and sample["pad"] is not None:
            _pose(sample["pad"], f"{path}.pad")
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


def _serialize_physics_value(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        value = value.tolist()
    if isinstance(value, (list, tuple)):
        return [bool(x) if isinstance(x, (bool, np.bool_)) else float(x) for x in value]
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    return float(value)


def _normalize_quat(orientation_wxyz: Any) -> list[float]:
    q = [float(v) for v in orientation_wxyz]
    norm = math.hypot(*q)
    if norm > 0.0:
        q = [v / norm for v in q]
    return q


def build_sample_v2(
    *,
    time_s: float,
    position_m: Any,
    orientation_wxyz: Any,
    physics: dict[str, Any],
    action: Any = None,
    outcome: str | None = None,
    pad: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Construct a JSON-serializable Telemetry v2 sample (with optional moving pad pose)."""
    sample: dict[str, Any] = {
        "time_s": float(time_s),
        "rocket": {
            "position_m": [float(v) for v in position_m],
            "orientation_wxyz": _normalize_quat(orientation_wxyz),
        },
        "action": None if action is None else [float(v) for v in action],
        "outcome": outcome,
        "physics": {k: _serialize_physics_value(v) for k, v in physics.items()},
    }
    if pad is not None:
        sample["pad"] = {
            "position_m": [float(v) for v in pad["position_m"]],
            "orientation_wxyz": _normalize_quat(pad["orientation_wxyz"]),
        }
    return sample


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
            "orientation_wxyz": _normalize_quat(pad_orientation_wxyz),
        },
        "vehicle": dict(vehicle),
        "environment": dict(environment),
        "samples": list(samples),
    }
    return parse_recording_v2(recording)
