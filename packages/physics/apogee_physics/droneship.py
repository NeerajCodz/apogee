"""Moving offshore Autonomous Spaceport Drone Ship (ASDS) multi-harmonic wave kinematics."""

from __future__ import annotations

import math
from dataclasses import dataclass

import mujoco
import numpy as np


@dataclass(frozen=True)
class DroneshipPose:
    """Instantaneous 6-DOF pose and analytical velocity of an offshore drone ship deck."""

    time_s: float
    position_m: np.ndarray
    orientation_wxyz: np.ndarray
    rot_pad_to_world: np.ndarray
    linear_vel_mps: np.ndarray
    angular_vel_world_radps: np.ndarray
    heave_m: float
    pitch_rad: float
    roll_rad: float


def _quat_from_pitch_roll(
    pitch_rad: float, roll_rad: float
) -> tuple[np.ndarray, np.ndarray]:
    """Return (quat_wxyz, rot_3x3) for R = R_y(pitch) @ R_x(roll)."""
    hp = 0.5 * pitch_rad
    hr = 0.5 * roll_rad
    cp, sp = math.cos(hp), math.sin(hp)
    cr, sr = math.cos(hr), math.sin(hr)
    # q = q_y(pitch) * q_x(roll) = (cp, 0, sp, 0) * (cr, sr, 0, 0)
    w = cp * cr
    x = cp * sr
    y = sp * cr
    z = -sp * sr
    q = np.array([w, x, y, z], dtype=np.float64)
    norm = float(np.linalg.norm(q))
    if norm > 0.0:
        q /= norm
    if q[0] < 0.0:
        q *= -1.0

    c_p, s_p = math.cos(pitch_rad), math.sin(pitch_rad)
    c_r, s_r = math.cos(roll_rad), math.sin(roll_rad)
    rot = np.array(
        [
            [c_p, s_p * s_r, s_p * c_r],
            [0.0, c_r, -s_r],
            [-s_p, c_p * s_r, c_p * c_r],
        ],
        dtype=np.float64,
    )
    return q, rot


class DroneshipMotionModel:
    """Seeded multi-harmonic ocean swell kinematics for an offshore landing barge.

    Default sea state (1.0) produces realistic open-ocean ASDS motion:
      - Heave: ±0.80 m (6.2–9.6 s swell periods)
      - Pitch: ±3.5 deg (6.7–10.5 s swell periods)
      - Roll:  ±4.5 deg (6.9–10.8 s swell periods)
      - Surge/Sway: ±0.12 m / ±0.15 m
    """

    _WEIGHTS: tuple[float, float, float] = (0.55, 0.30, 0.15)
    _HEAVE_PERIODS_S: tuple[float, float, float] = (7.4, 9.6, 6.2)
    _PITCH_PERIODS_S: tuple[float, float, float] = (8.1, 10.5, 6.7)
    _ROLL_PERIODS_S: tuple[float, float, float] = (6.9, 9.1, 10.8)
    _SURGE_PERIODS_S: tuple[float, float, float] = (8.8, 10.9, 7.1)
    _SWAY_PERIODS_S: tuple[float, float, float] = (7.8, 10.2, 6.4)

    def __init__(
        self,
        *,
        heave_amp_m: float = 0.80,
        pitch_amp_deg: float = 3.5,
        roll_amp_deg: float = 4.5,
        surge_amp_m: float = 0.12,
        sway_amp_m: float = 0.15,
        sea_state_scale: float = 1.0,
        seed: int | None = 0,
    ) -> None:
        if sea_state_scale < 0.0 or not math.isfinite(sea_state_scale):
            raise ValueError("sea_state_scale must be nonnegative and finite")
        self.heave_amp_m = float(heave_amp_m)
        self.pitch_amp_rad = math.radians(float(pitch_amp_deg))
        self.roll_amp_rad = math.radians(float(roll_amp_deg))
        self.surge_amp_m = float(surge_amp_m)
        self.sway_amp_m = float(sway_amp_m)
        self.sea_state_scale = float(sea_state_scale)
        self._phases: np.ndarray = np.zeros((5, 3), dtype=np.float64)
        self.reset(seed=seed)

    def reset(
        self,
        *,
        seed: int | None = None,
        sea_state_scale: float | None = None,
    ) -> None:
        """Reseed harmonic wave phases and optionally update sea-state amplitude scale."""
        if sea_state_scale is not None:
            if sea_state_scale < 0.0 or not math.isfinite(sea_state_scale):
                raise ValueError("sea_state_scale must be nonnegative and finite")
            self.sea_state_scale = float(sea_state_scale)
        rng = np.random.default_rng(seed)
        self._phases = rng.uniform(0.0, 2.0 * math.pi, size=(5, 3))

    def _eval_channel(
        self,
        time_s: float,
        amp: float,
        periods_s: tuple[float, float, float],
        phases: np.ndarray,
    ) -> tuple[float, float]:
        val = 0.0
        vel = 0.0
        scale = amp * self.sea_state_scale
        if scale == 0.0:
            return 0.0, 0.0
        for w, period, phi in zip(self._WEIGHTS, periods_s, phases, strict=True):
            omega = 2.0 * math.pi / period
            arg = omega * time_s + float(phi)
            a_i = scale * w
            val += a_i * math.sin(arg)
            vel += a_i * omega * math.cos(arg)
        return val, vel

    def pose_at(self, time_s: float) -> DroneshipPose:
        """Evaluate exact drone ship position, orientation, and velocities at ``time_s``."""
        t = float(time_s)
        heave, heave_dot = self._eval_channel(
            t, self.heave_amp_m, self._HEAVE_PERIODS_S, self._phases[0]
        )
        pitch, pitch_dot = self._eval_channel(
            t, self.pitch_amp_rad, self._PITCH_PERIODS_S, self._phases[1]
        )
        roll, roll_dot = self._eval_channel(
            t, self.roll_amp_rad, self._ROLL_PERIODS_S, self._phases[2]
        )
        surge, surge_dot = self._eval_channel(
            t, self.surge_amp_m, self._SURGE_PERIODS_S, self._phases[3]
        )
        sway, sway_dot = self._eval_channel(
            t, self.sway_amp_m, self._SWAY_PERIODS_S, self._phases[4]
        )

        pos = np.array([surge, sway, heave], dtype=np.float64)
        lin_vel = np.array([surge_dot, sway_dot, heave_dot], dtype=np.float64)
        quat, rot = _quat_from_pitch_roll(pitch, roll)

        # For R(t) = R_y(pitch) @ R_x(roll): omega_world = [roll_dot*cos(p), pitch_dot, -roll_dot*sin(p)]
        ang_vel = np.array(
            [
                roll_dot * math.cos(pitch),
                pitch_dot,
                -roll_dot * math.sin(pitch),
            ],
            dtype=np.float64,
        )
        return DroneshipPose(
            time_s=t,
            position_m=pos,
            orientation_wxyz=quat,
            rot_pad_to_world=rot,
            linear_vel_mps=lin_vel,
            angular_vel_world_radps=ang_vel,
            heave_m=heave,
            pitch_rad=pitch,
            roll_rad=roll,
        )

    def surface_velocity_at(
        self, world_point_m: np.ndarray, time_s: float
    ) -> np.ndarray:
        """Return world linear velocity of the barge deck at ``world_point_m``."""
        pose = self.pose_at(time_s)
        r = np.asarray(world_point_m, dtype=np.float64) - pose.position_m
        return pose.linear_vel_mps + np.cross(pose.angular_vel_world_radps, r)

    @staticmethod
    def fixed_pose(time_s: float = 0.0) -> DroneshipPose:
        """Return a stationary world-origin landing pad pose."""
        return DroneshipPose(
            time_s=float(time_s),
            position_m=np.zeros(3, dtype=np.float64),
            orientation_wxyz=np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64),
            rot_pad_to_world=np.eye(3, dtype=np.float64),
            linear_vel_mps=np.zeros(3, dtype=np.float64),
            angular_vel_world_radps=np.zeros(3, dtype=np.float64),
            heave_m=0.0,
            pitch_rad=0.0,
            roll_rad=0.0,
        )

    @staticmethod
    def sync_mujoco_mocap(
        model: mujoco.MjModel,
        data: mujoco.MjData,
        pad_body_id: int,
        pose: DroneshipPose,
    ) -> None:
        """Write drone ship pose into the MuJoCo mocap pad body."""
        mocap_id = int(model.body_mocapid[pad_body_id])
        if mocap_id < 0:
            raise ValueError(
                f"body id {pad_body_id} is not a mocap body (mocap='true' required in MJCF)"
            )
        data.mocap_pos[mocap_id] = pose.position_m
        data.mocap_quat[mocap_id] = pose.orientation_wxyz
