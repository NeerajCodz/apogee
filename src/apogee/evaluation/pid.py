"""Observation-only debugging policy for the simulated Apogee/RocketLanding-v0."""

from dataclasses import dataclass, fields
from numbers import Real

import numpy as np

_F32 = np.finfo(np.float32)


def _positive(name, value):
    if (
        isinstance(value, bool)
        or not isinstance(value, Real)
        or not float(_F32.tiny) <= value <= float(_F32.max)
    ):
        raise ValueError(f"{name} must be positive and in normal float32 range")


@dataclass(frozen=True)
class PIDGains:
    """Tuning for the bundled synthetic task. Units and assumptions are in pid.md."""

    height_p: float = 1.2
    speed_p: float = 5.0
    speed_i: float = 0.5
    speed_d: float = 0.10
    integral_limit_m: float = 0.4
    speed_limit_m_s: float = 0.8
    touchdown_m_s: float = 0.22
    lateral_p: float = 0.08
    lateral_d: float = 0.16
    slope_limit: float = 0.10
    tilt_p: float = 12.0
    tilt_d: float = 3.7
    spin_d: float = 0.2

    def __post_init__(self):
        for field in fields(self):
            _positive(field.name, getattr(self, field.name))
        if self.touchdown_m_s > self.speed_limit_m_s:
            raise ValueError("touchdown speed exceeds speed limit")


class PIDController:
    """Call once per control step and reset between episodes. No simulator access."""

    # Model constants for the v0 scene and normalized action mapping.
    _FEET_HEIGHT_M = 1.2
    _GRAVITY = 9.81
    _HALF_THRUST_ACCEL = 9.0

    def __init__(self, *, dt_s=0.05, hover_height_m=None, gains=PIDGains()):
        _positive("dt_s", dt_s)
        if hover_height_m is not None:
            _positive("hover_height_m", hover_height_m)
            if hover_height_m <= self._FEET_HEIGHT_M:
                raise ValueError("hover height must clear the pad")
        if not isinstance(gains, PIDGains):
            raise TypeError("gains must be PIDGains")
        self.dt_s = dt_s
        self.hover_height_m = hover_height_m
        self.gains = gains
        self.reset()

    def reset(self):
        """Clear episode history including the derivative's previous measurement."""
        self._integral = 0.0
        self._last_speed = None

    def _vertical(self, height, speed):
        g = self.gains
        if self.hover_height_m is None:
            target = min(-g.touchdown_m_s, g.height_p * (self._FEET_HEIGHT_M - height))
        else:
            target = g.height_p * (self.hover_height_m - height)
        error = np.clip(target, -g.speed_limit_m_s, g.speed_limit_m_s) - speed
        # Differentiate the measurement rather than the moving setpoint.
        derivative = (
            0.0 if self._last_speed is None else (speed - self._last_speed) / self.dt_s
        )
        self._last_speed = speed
        candidate = np.clip(
            self._integral + error * self.dt_s, -g.integral_limit_m, g.integral_limit_m
        )
        base = self._GRAVITY + g.speed_p * error - g.speed_d * derivative
        requested = base + g.speed_i * candidate
        # Freeze the integral only if this error would wind it farther into saturation.
        if not (
            (requested > 2 * self._HALF_THRUST_ACCEL and error > 0)
            or (requested < 0 and error < 0)
        ):
            self._integral = candidate
        return (base + g.speed_i * self._integral) / self._HALF_THRUST_ACCEL - 1

    def __call__(self, observation):
        """Map one unscaled v0 observation to a bounded float32 Gymnasium action."""
        state = np.asarray(observation)
        if (
            state.shape != (13,)
            or state.dtype.kind not in "iuf"
            or not np.isfinite(state).all()
            or np.any(state > _F32.max)
            or np.any(state < -_F32.max)
        ):
            raise ValueError(
                "expected 13 finite real float32-range observation components"
            )
        state = state.astype(np.float64)
        w, x, y, z = state[6:10]
        if not np.isclose(np.linalg.norm(state[6:10]), 1.0, atol=1e-6, rtol=0):
            raise ValueError("expected a unit wxyz quaternion")
        # Columns of the body-to-world rotation, stacked to convert world to body.
        world_to_body = np.array(
            [
                [1 - 2 * (y * y + z * z), 2 * (x * y + w * z), 2 * (x * z - w * y)],
                [2 * (x * y - w * z), 1 - 2 * (x * x + z * z), 2 * (y * z + w * x)],
                [2 * (x * z + w * y), 2 * (y * z - w * x), 1 - 2 * (x * x + y * y)],
            ]
        )
        g = self.gains
        slope = -g.lateral_p * state[:2] - g.lateral_d * state[3:5]
        slope *= g.slope_limit / max(g.slope_limit, np.linalg.norm(slope))
        target = world_to_body @ np.array([*slope, 1.0])
        # Align body +Z with the target. Do not chase an absolute yaw heading.
        rates = world_to_body @ state[10:13]
        action = [
            self._vertical(state[2], state[5]),
            -g.tilt_p * target[1] - g.tilt_d * rates[0],
            g.tilt_p * target[0] - g.tilt_d * rates[1],
            -g.spin_d * rates[2],
        ]
        return np.clip(action, -1.0, 1.0).astype(np.float32)
