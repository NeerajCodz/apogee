"""15-state Error-State Extended Kalman Filter (ES-EKF) with online 3D wind estimation.

Error state layout (15 dimensions):
  - ``0:3``   position error ``dp`` (world frame, m)
  - ``3:6``   velocity error ``dv`` (world frame, m/s)
  - ``6:9``   attitude error ``dtheta`` (body-frame right-multiplicative rotation vector, rad)
  - ``9:12``  accelerometer bias error ``db_a`` (body frame, m/s^2)
  - ``12:15`` gyroscope bias error ``db_g`` (body frame, rad/s)

Key aerospace properties:
- Exact IMU mechanization in nominal state with 2nd-order error-state transition ``Phi``.
- Joseph-form covariance update ``P = (I - K H) P (I - K H)^T + K R K^T`` guaranteeing
  symmetry and positive semi-definiteness under finite-precision arithmetic.
- Mahalanobis (chi-squared) innovation gating on both IMU mechanization (rejecting
  ``imu_spike`` faults) and GPS / radar / baro updates (rejecting measurement outliers).
- Online 3D aerodynamic wind observer fusing specific-force residuals via Kalman filtering.
- ``to_observation()`` producing a standard 22-dim ``RealisticRocketLandingEnv`` observation
  strictly from EKF-estimated state for closed-loop RL / G-FOLD / MPC / Autopilot flight.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .sensors import SensorReading

_STATE_DIM = 15
_I3 = np.eye(3, dtype=np.float64)
_I15 = np.eye(_STATE_DIM, dtype=np.float64)


def skew(v: np.ndarray) -> np.ndarray:
    """Return the 3x3 skew-symmetric cross-product matrix ``[v]_x``."""
    x, y, z = float(v[0]), float(v[1]), float(v[2])
    return np.array(
        [
            [0.0, -z, y],
            [z, 0.0, -x],
            [-y, x, 0.0],
        ],
        dtype=np.float64,
    )


def canonical_quat(q: np.ndarray) -> np.ndarray:
    """Normalize a ``[w, x, y, z]`` quaternion with canonical positive leading sign."""
    arr = np.asarray(q, dtype=np.float64).copy()
    norm = float(np.linalg.norm(arr))
    if not math.isfinite(norm) or norm < 1e-12:
        return np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    arr /= norm
    for val in arr:
        if val != 0.0:
            if val < 0.0:
                arr *= -1.0
            break
    return arr


def quat_mul(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    """Hamilton product ``q1 * q2`` for ``[w, x, y, z]`` quaternions."""
    w1, x1, y1, z1 = q1
    w2, x2, y2, z2 = q2
    return np.array(
        [
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ],
        dtype=np.float64,
    )


def rotvec_to_quat(rotvec: np.ndarray) -> np.ndarray:
    """Exponential map from 3D rotation vector to unit ``[w, x, y, z]`` quaternion."""
    v = np.asarray(rotvec, dtype=np.float64)
    theta = float(np.linalg.norm(v))
    if theta < 1e-8:
        q = np.array([1.0, 0.5 * v[0], 0.5 * v[1], 0.5 * v[2]], dtype=np.float64)
        return q / float(np.linalg.norm(q))
    half = 0.5 * theta
    s = math.sin(half) / theta
    return np.array([math.cos(half), s * v[0], s * v[1], s * v[2]], dtype=np.float64)


def quat_to_rotmat(quat_wxyz: np.ndarray) -> np.ndarray:
    """Convert unit quaternion ``[w, x, y, z]`` to 3x3 body-to-world rotation matrix."""
    w, x, y, z = canonical_quat(quat_wxyz)
    return np.array(
        [
            [
                1.0 - 2.0 * (y * y + z * z),
                2.0 * (x * y - w * z),
                2.0 * (x * z + w * y),
            ],
            [
                2.0 * (x * y + w * z),
                1.0 - 2.0 * (x * x + z * z),
                2.0 * (y * z - w * x),
            ],
            [
                2.0 * (x * z - w * y),
                2.0 * (y * z + w * x),
                1.0 - 2.0 * (x * x + y * y),
            ],
        ],
        dtype=np.float64,
    )


@dataclass(frozen=True)
class EKFConfig:
    """Noise covariances, initial uncertainties, and Mahalanobis chi-squared gates."""

    # Continuous-time process noise standard deviations
    accel_noise_std_mps2: float = 0.10
    gyro_noise_std_radps: float = 0.006
    accel_bias_rw_std: float = 0.006
    gyro_bias_rw_std: float = 0.0005
    pos_process_floor_std_m: float = 0.01

    # Initial 1-sigma uncertainties
    init_pos_std_m: float = 0.5
    init_vel_std_mps: float = 0.3
    init_att_std_rad: float = 0.015
    init_accel_bias_std_mps2: float = 0.10
    init_gyro_bias_std_radps: float = 0.006

    # Mahalanobis squared-distance (chi-squared) innovation gate thresholds
    # chi2(df=1, 0.999) = 10.83, chi2(df=3, 0.999) = 16.27, chi2(df=6, 0.999) = 22.46
    gate_chi2_1d: float = 12.0
    gate_chi2_3d: float = 16.27
    gate_chi2_6d: float = 24.0

    # IMU pre-mechanization innovation gate stds (protects against imu_spike faults)
    imu_accel_gate_std_mps2: float = 7.5
    imu_accel_gate_unmodelled_std_mps2: float = 12.0
    imu_gyro_gate_std_radps: float = 0.65

    # Online 3D wind Kalman estimator parameters
    wind_process_std_mps: float = 0.65
    wind_meas_std_mps: float = 2.8
    wind_max_speed_mps: float = 40.0
    wind_gate_chi2_3d: float = 18.0

    # Barometric altimeter effective measurement std (noise + unmodeled pressure bias)
    baro_effective_std_m: float = 0.85

    # Foot geometry for exact radar AGL measurement model
    foot_z_m: float = -7.2
    foot_span_m: float = 2.4
    foot_radius_m: float = 0.15


@dataclass(frozen=True)
class EKFState:
    """Immutable snapshot of the ES-EKF nominal state, covariance, and diagnostics."""

    pos_world_m: np.ndarray
    vel_world_mps: np.ndarray
    quat_wxyz: np.ndarray
    ang_vel_world_radps: np.ndarray
    ang_vel_body_radps: np.ndarray
    accel_bias_mps2: np.ndarray
    gyro_bias_radps: np.ndarray
    wind_est_mps: np.ndarray
    pos_sigma_m: np.ndarray
    vel_sigma_mps: np.ndarray
    att_sigma_rad: np.ndarray
    covariance: np.ndarray
    rejected_imu_count: int
    rejected_measurement_count: int
    last_imu_gated: bool
    last_mahalanobis_d2: float


class NavigationEKF:
    """15-state Error-State Extended Kalman Filter with Joseph-form updates & wind observer."""

    def __init__(self, config: EKFConfig | None = None) -> None:
        self.config = EKFConfig() if config is None else config

        # Nominal state
        self.pos = np.zeros(3, dtype=np.float64)
        self.vel = np.zeros(3, dtype=np.float64)
        self.quat = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
        self.accel_bias = np.zeros(3, dtype=np.float64)
        self.gyro_bias = np.zeros(3, dtype=np.float64)

        # Filtered body-frame rates and specific force (for IMU spike gating & obs output)
        self._ang_vel_body = np.zeros(3, dtype=np.float64)
        self._last_valid_spec_force_b = np.array([0.0, 0.0, 9.80665], dtype=np.float64)
        self._last_accel_world = np.zeros(3, dtype=np.float64)
        self._spec_force_initialized = False

        # 15x15 error-state covariance
        self.P = np.eye(_STATE_DIM, dtype=np.float64)

        # Online 3D wind Kalman estimator (diagonal 3x3 covariance)
        self.wind_est = np.zeros(3, dtype=np.float64)
        self._wind_var = np.full(3, 16.0, dtype=np.float64)

        # Diagnostics
        self.rejected_imu_count = 0
        self.rejected_measurement_count = 0
        self.last_imu_gated = False
        self.last_mahalanobis_d2 = 0.0

        self.reset()

    def reset(
        self,
        *,
        pos_world_m: np.ndarray | None = None,
        vel_world_mps: np.ndarray | None = None,
        quat_wxyz: np.ndarray | None = None,
        ang_vel_body_radps: np.ndarray | None = None,
        wind_est_mps: np.ndarray | None = None,
        gravity_world_mps2: np.ndarray | None = None,
    ) -> EKFState:
        """Initialize nominal state, diagonal initial covariance, and wind observer."""
        cfg = self.config
        self.pos = (
            np.zeros(3, dtype=np.float64)
            if pos_world_m is None
            else np.asarray(pos_world_m, dtype=np.float64).copy()
        )
        self.vel = (
            np.zeros(3, dtype=np.float64)
            if vel_world_mps is None
            else np.asarray(vel_world_mps, dtype=np.float64).copy()
        )
        self.quat = (
            np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
            if quat_wxyz is None
            else canonical_quat(quat_wxyz)
        )
        self.accel_bias = np.zeros(3, dtype=np.float64)
        self.gyro_bias = np.zeros(3, dtype=np.float64)
        self._ang_vel_body = (
            np.zeros(3, dtype=np.float64)
            if ang_vel_body_radps is None
            else np.asarray(ang_vel_body_radps, dtype=np.float64).copy()
        )

        g_w = (
            np.array([0.0, 0.0, -9.80665], dtype=np.float64)
            if gravity_world_mps2 is None
            else np.asarray(gravity_world_mps2, dtype=np.float64)
        )
        rot = quat_to_rotmat(self.quat)
        self._last_valid_spec_force_b = rot.T @ (-g_w)
        self._last_accel_world = np.zeros(3, dtype=np.float64)
        self._spec_force_initialized = False

        diag = np.array(
            [cfg.init_pos_std_m**2] * 3
            + [cfg.init_vel_std_mps**2] * 3
            + [cfg.init_att_std_rad**2] * 3
            + [cfg.init_accel_bias_std_mps2**2] * 3
            + [cfg.init_gyro_bias_std_radps**2] * 3,
            dtype=np.float64,
        )
        self.P = np.diag(diag)

        self.wind_est = (
            np.zeros(3, dtype=np.float64)
            if wind_est_mps is None
            else np.asarray(wind_est_mps, dtype=np.float64).copy()
        )
        self._wind_var = np.full(3, 16.0, dtype=np.float64)

        self.rejected_imu_count = 0
        self.rejected_measurement_count = 0
        self.last_imu_gated = False
        self.last_mahalanobis_d2 = 0.0
        return self.state()

    def state(self) -> EKFState:
        """Return an immutable snapshot of the current filter estimate."""
        rot = quat_to_rotmat(self.quat)
        p_diag = np.maximum(0.0, np.diag(self.P))
        return EKFState(
            pos_world_m=self.pos.copy(),
            vel_world_mps=self.vel.copy(),
            quat_wxyz=self.quat.copy(),
            ang_vel_world_radps=(rot @ self._ang_vel_body).copy(),
            ang_vel_body_radps=self._ang_vel_body.copy(),
            accel_bias_mps2=self.accel_bias.copy(),
            gyro_bias_radps=self.gyro_bias.copy(),
            wind_est_mps=self.wind_est.copy(),
            pos_sigma_m=np.sqrt(p_diag[0:3]),
            vel_sigma_mps=np.sqrt(p_diag[3:6]),
            att_sigma_rad=np.sqrt(p_diag[6:9]),
            covariance=self.P.copy(),
            rejected_imu_count=self.rejected_imu_count,
            rejected_measurement_count=self.rejected_measurement_count,
            last_imu_gated=self.last_imu_gated,
            last_mahalanobis_d2=self.last_mahalanobis_d2,
        )

    def predict(
        self,
        accel_body_mps2: np.ndarray,
        gyro_body_radps: np.ndarray,
        dt_s: float,
        *,
        gravity_world_mps2: np.ndarray | None = None,
        expected_specific_force_body_mps2: np.ndarray | None = None,
    ) -> bool:
        """Mechanize IMU measurements through nominal kinematics and propagate covariance.

        Returns ``True`` if the IMU sample passed Mahalanobis gating, ``False`` if gated
        (rejected as an ``imu_spike`` fault, in which case the filter coasts safely).
        """
        dt = float(dt_s)
        if dt <= 0.0:
            return True
        cfg = self.config
        g_w = (
            np.array([0.0, 0.0, -9.80665], dtype=np.float64)
            if gravity_world_mps2 is None
            else np.asarray(gravity_world_mps2, dtype=np.float64)
        )

        f_corr = np.asarray(accel_body_mps2, dtype=np.float64) - self.accel_bias
        w_corr = np.asarray(gyro_body_radps, dtype=np.float64) - self.gyro_bias

        # Mahalanobis (chi-squared) innovation gating on IMU before mechanization
        if expected_specific_force_body_mps2 is not None:
            f_ref = np.asarray(expected_specific_force_body_mps2, dtype=np.float64)
            a_gate_var = cfg.imu_accel_gate_std_mps2**2
        elif self._spec_force_initialized:
            f_ref = self._last_valid_spec_force_b
            a_gate_var = cfg.imu_accel_gate_unmodelled_std_mps2**2
        else:
            f_ref = f_corr
            a_gate_var = cfg.imu_accel_gate_unmodelled_std_mps2**2

        y_a = f_corr - f_ref
        s_a = self.P[9:12, 9:12] + a_gate_var * _I3
        d2_a = float(y_a @ np.linalg.solve(s_a, y_a))

        y_g = w_corr - self._ang_vel_body
        g_gate_std = max(
            cfg.imu_gyro_gate_std_radps, 8.0 * dt + cfg.gyro_noise_std_radps
        )
        s_g = self.P[12:15, 12:15] + (g_gate_std**2) * _I3
        d2_g = float(y_g @ np.linalg.solve(s_g, y_g))

        self.last_mahalanobis_d2 = max(d2_a, d2_g)
        imu_accepted = (
            math.isfinite(d2_a)
            and math.isfinite(d2_g)
            and d2_a <= cfg.gate_chi2_3d
            and d2_g <= cfg.gate_chi2_3d
        )

        if imu_accepted:
            f_use = f_corr
            w_use = w_corr
            self._last_valid_spec_force_b = f_use.copy()
            self._ang_vel_body = w_use.copy()
            self._spec_force_initialized = True
            self.last_imu_gated = False
            q_scale = 1.0
        else:
            # Reject spiked IMU sample; propagate safely using reference/coasting state
            self.rejected_imu_count += 1
            self.last_imu_gated = True
            f_use = (
                np.asarray(expected_specific_force_body_mps2, dtype=np.float64)
                if expected_specific_force_body_mps2 is not None
                else self._last_valid_spec_force_b
            )
            w_use = self._ang_vel_body
            q_scale = 4.0

        # Nominal state propagation (midpoint attitude mechanization)
        rot_0 = quat_to_rotmat(self.quat)
        dq_half = rotvec_to_quat(0.5 * w_use * dt)
        q_mid = canonical_quat(quat_mul(self.quat, dq_half))
        rot_mid = quat_to_rotmat(q_mid)

        accel_world = rot_mid @ f_use + g_w
        self.pos = self.pos + self.vel * dt + 0.5 * accel_world * (dt * dt)
        self.vel = self.vel + accel_world * dt
        self.quat = canonical_quat(quat_mul(self.quat, rotvec_to_quat(w_use * dt)))
        self._last_accel_world = accel_world.copy()

        # Continuous-time 15x15 error-state Jacobian F
        F = np.zeros((_STATE_DIM, _STATE_DIM), dtype=np.float64)
        F[0:3, 3:6] = _I3
        F[3:6, 6:9] = -rot_0 @ skew(f_use)
        F[3:6, 9:12] = -rot_0
        F[6:9, 6:9] = -skew(w_use)
        F[6:9, 12:15] = -_I3

        # 2nd-order discrete transition matrix Phi = I + F*dt + 0.5*(F*dt)^2
        F_dt = F * dt
        Phi = _I15 + F_dt + 0.5 * (F_dt @ F_dt)

        # Symmetric PSD discrete process noise Q_d = 0.5 * (Q_c + Phi Q_c Phi^T) * dt
        q_diag = np.array(
            [(cfg.pos_process_floor_std_m**2) * q_scale] * 3
            + [(cfg.accel_noise_std_mps2**2) * q_scale] * 3
            + [(cfg.gyro_noise_std_radps**2) * q_scale] * 3
            + [cfg.accel_bias_rw_std**2] * 3
            + [cfg.gyro_bias_rw_std**2] * 3,
            dtype=np.float64,
        )
        Q_c = np.diag(q_diag)
        Q_d = 0.5 * (Q_c + Phi @ Q_c @ Phi.T) * dt

        self.P = Phi @ self.P @ Phi.T + Q_d
        self.P = 0.5 * (self.P + self.P.T)
        return imu_accepted

    def _joseph_update(
        self,
        innovation: np.ndarray,
        H: np.ndarray,
        R: np.ndarray,
        gate_chi2: float,
    ) -> bool:
        """Apply Mahalanobis-gated Joseph-form ES-EKF update and inject error state."""
        y = np.atleast_1d(np.asarray(innovation, dtype=np.float64))
        H_mat = np.atleast_2d(np.asarray(H, dtype=np.float64))
        R_mat = np.atleast_2d(np.asarray(R, dtype=np.float64))

        S = H_mat @ self.P @ H_mat.T + R_mat
        S = 0.5 * (S + S.T)
        try:
            S_inv_y = np.linalg.solve(S, y)
            d2 = float(y @ S_inv_y)
        except np.linalg.LinAlgError:
            self.rejected_measurement_count += 1
            return False

        self.last_mahalanobis_d2 = d2
        if not math.isfinite(d2) or d2 > gate_chi2:
            self.rejected_measurement_count += 1
            return False

        # Kalman gain K = P H^T S^{-1}
        PHt = self.P @ H_mat.T
        K = np.linalg.solve(S, PHt.T).T
        dx = K @ y

        # Inject error state into nominal state
        self.pos = self.pos + dx[0:3]
        self.vel = self.vel + dx[3:6]
        dtheta = dx[6:9]
        self.quat = canonical_quat(quat_mul(self.quat, rotvec_to_quat(dtheta)))
        self.accel_bias = np.clip(self.accel_bias + dx[9:12], -2.0, 2.0)
        self.gyro_bias = np.clip(self.gyro_bias + dx[12:15], -0.1, 0.1)

        # Joseph-form covariance update: P = (I - K H) P (I - K H)^T + K R K^T
        I_KH = _I15 - K @ H_mat
        P_upd = I_KH @ self.P @ I_KH.T + K @ R_mat @ K.T

        # ES-EKF tangent-space reset Jacobian G_theta = I - 0.5 * [dtheta]_x
        G = _I15.copy()
        G[6:9, 6:9] = _I3 - 0.5 * skew(dtheta)
        P_upd = G @ P_upd @ G.T
        self.P = 0.5 * (P_upd + P_upd.T)
        return True

    def update_gps(
        self,
        gps_pos_world_m: np.ndarray,
        gps_vel_world_mps: np.ndarray,
        *,
        pos_std_m: float = 0.18,
        vel_std_mps: float = 0.08,
        latency_s: float = 0.0,
    ) -> bool:
        """Fuse 6D GPS / optical pad vision position & velocity with latency compensation."""
        tau = max(0.0, float(latency_s))
        z = np.concatenate(
            (
                np.asarray(gps_pos_world_m, dtype=np.float64),
                np.asarray(gps_vel_world_mps, dtype=np.float64),
            )
        )
        # Back-project current state to measurement epoch (t - tau)
        h_pos = self.pos - self.vel * tau + 0.5 * self._last_accel_world * (tau * tau)
        h_vel = self.vel - self._last_accel_world * tau
        y = z - np.concatenate((h_pos, h_vel))

        H = np.zeros((6, _STATE_DIM), dtype=np.float64)
        H[0:3, 0:3] = _I3
        H[0:3, 3:6] = -tau * _I3
        H[3:6, 3:6] = _I3

        R = np.diag([pos_std_m**2] * 3 + [vel_std_mps**2] * 3)
        return self._joseph_update(y, H, R, self.config.gate_chi2_6d)

    def _predict_radar_agl(
        self,
        pad_pos_world_m: np.ndarray,
        pad_up_world: np.ndarray,
    ) -> tuple[float, np.ndarray]:
        """Predict foot-clearance AGL height and the lowest foot body-frame offset."""
        cfg = self.config
        rot = quat_to_rotmat(self.quat)
        feet_body = (
            np.array([cfg.foot_span_m, 0.0, cfg.foot_z_m], dtype=np.float64),
            np.array([-cfg.foot_span_m, 0.0, cfg.foot_z_m], dtype=np.float64),
            np.array([0.0, cfg.foot_span_m, cfg.foot_z_m], dtype=np.float64),
            np.array([0.0, -cfg.foot_span_m, cfg.foot_z_m], dtype=np.float64),
        )
        min_alt = float("inf")
        lowest_foot = feet_body[0]
        for foot_b in feet_body:
            foot_w = self.pos + rot @ foot_b
            alt = (
                float(np.dot(foot_w - pad_pos_world_m, pad_up_world))
                - cfg.foot_radius_m
            )
            if alt < min_alt:
                min_alt = alt
                lowest_foot = foot_b
        return max(0.0, min_alt), lowest_foot

    def update_radar(
        self,
        radar_alt_agl_m: float,
        *,
        noise_std_m: float = 0.10,
        pad_pos_world_m: np.ndarray | None = None,
        pad_up_world: np.ndarray | None = None,
    ) -> bool:
        """Fuse 1D radar altimeter AGL range measurement."""
        pad_p = (
            np.zeros(3, dtype=np.float64)
            if pad_pos_world_m is None
            else np.asarray(pad_pos_world_m, dtype=np.float64)
        )
        pad_n = (
            np.array([0.0, 0.0, 1.0], dtype=np.float64)
            if pad_up_world is None
            else np.asarray(pad_up_world, dtype=np.float64)
        )
        h_val, _ = self._predict_radar_agl(pad_p, pad_n)
        y = np.array([float(radar_alt_agl_m) - h_val], dtype=np.float64)

        H = np.zeros((1, _STATE_DIM), dtype=np.float64)
        H[0, 0:3] = pad_n

        R = np.array([[max(0.02, float(noise_std_m)) ** 2]], dtype=np.float64)
        return self._joseph_update(y, H, R, self.config.gate_chi2_1d)

    def update_baro(
        self,
        baro_alt_m: float,
        *,
        noise_std_m: float | None = None,
    ) -> bool:
        """Fuse 1D barometric altitude measurement."""
        std = (
            self.config.baro_effective_std_m
            if noise_std_m is None
            else max(0.05, float(noise_std_m))
        )
        y = np.array([float(baro_alt_m) - float(self.pos[2])], dtype=np.float64)
        H = np.zeros((1, _STATE_DIM), dtype=np.float64)
        H[0, 2] = 1.0
        R = np.array([[std * std]], dtype=np.float64)
        return self._joseph_update(y, H, R, self.config.gate_chi2_1d)

    def update_wind(
        self,
        *,
        dt_s: float,
        expected_thrust_world_n: np.ndarray | None = None,
        expected_thrust_body_n: np.ndarray | None = None,
        mass_kg: float,
        air_density_kgm3: float,
        side_area_m2: float = 14.4,
        frontal_area_m2: float = 1.13,
        cd_normal: float = 1.15,
        cd_axial: float = 0.78,
        ground_contact_active: bool = False,
    ) -> np.ndarray:
        """Online 3D aerodynamic wind Kalman observer from body-frame specific-force residuals."""
        cfg = self.config
        dt = max(0.0, float(dt_s))
        # Random-walk prediction for wind variance
        if dt > 0.0:
            self._wind_var = np.minimum(
                100.0, self._wind_var + (cfg.wind_process_std_mps**2) * dt
            )

        if (
            self.last_imu_gated
            or ground_contact_active
            or air_density_kgm3 < 1e-4
            or mass_kg <= 1.0
            or (expected_thrust_body_n is None and expected_thrust_world_n is None)
        ):
            return self.wind_est.copy()

        # Compute aerodynamic force directly in body frame so attitude error never leaks
        # thrust vectoring into lateral wind estimates.
        rot = quat_to_rotmat(self.quat)
        if expected_thrust_body_n is not None:
            thrust_b = np.asarray(expected_thrust_body_n, dtype=np.float64)
        else:
            thrust_b = rot.T @ np.asarray(expected_thrust_world_n, dtype=np.float64)
        aero_force_b = self._last_valid_spec_force_b * float(mass_kg) - thrust_b

        # Invert coupled 2D lateral + 1D axial quadratic drag in body frame:
        # F_lat_b ~= 0.5 * rho * Cd_n * A_side * |v_lat| * (v_wind - v)_lat
        # F_z_b   ~= 0.5 * rho * Cd_a * A_front * |v_z| * (v_wind - v)_z
        v_body = rot.T @ self.vel
        k_xy = max(1e-4, 0.5 * air_density_kgm3 * cd_normal * side_area_m2)
        k_z = max(1e-4, 0.5 * air_density_kgm3 * cd_axial * frontal_area_m2)

        f_lat_b = aero_force_b[0:2]
        f_lat_norm = float(np.linalg.norm(f_lat_b))
        # Soft-threshold lateral force inside IMU bias noise floor to prevent phantom hover wind
        noise_floor_n = float(mass_kg) * 0.08
        if f_lat_norm > noise_floor_n:
            eff_norm = f_lat_norm - 0.5 * noise_floor_n
            v_lat_rel = (f_lat_b / f_lat_norm) * math.sqrt(eff_norm / k_xy)
        else:
            v_lat_rel = np.zeros(2, dtype=np.float64)
        fz = float(aero_force_b[2])
        vz_rel = (
            math.copysign(math.sqrt(abs(fz) / k_z), fz)
            if abs(fz) > noise_floor_n
            else 0.0
        )
        v_wind_minus_v_b = np.array(
            [v_lat_rel[0], v_lat_rel[1], vz_rel], dtype=np.float64
        )
        wind_meas_w = rot @ (v_body + v_wind_minus_v_b)
        wind_meas_w[2] *= (
            0.25  # vertical wind is small compared to horizontal crosswind
        )

        # Mahalanobis gate and diagonal Kalman update
        y = wind_meas_w - self.wind_est
        r_var = (cfg.wind_meas_std_mps * 1.4) ** 2
        s_var = self._wind_var + r_var
        d2 = float(np.sum((y * y) / s_var))
        if math.isfinite(d2) and d2 <= cfg.wind_gate_chi2_3d:
            k_gain = self._wind_var / s_var
            self.wind_est = np.clip(
                self.wind_est + k_gain * y,
                -cfg.wind_max_speed_mps,
                cfg.wind_max_speed_mps,
            )
            self._wind_var = (1.0 - k_gain) * self._wind_var
        return self.wind_est.copy()

    def step(
        self,
        reading: SensorReading,
        dt_s: float,
        *,
        gravity_world_mps2: np.ndarray | None = None,
        expected_specific_force_body_mps2: np.ndarray | None = None,
        expected_thrust_world_n: np.ndarray | None = None,
        expected_thrust_body_n: np.ndarray | None = None,
        mass_kg: float | None = None,
        air_density_kgm3: float = 1.225,
        pad_pos_world_m: np.ndarray | None = None,
        pad_up_world: np.ndarray | None = None,
        ground_contact_active: bool = False,
        side_area_m2: float = 14.4,
        frontal_area_m2: float = 1.13,
    ) -> EKFState:
        """Run one complete ES-EKF predict + multi-sensor update + wind observer cycle."""
        self.predict(
            reading.accel_body_mps2,
            reading.gyro_body_radps,
            dt_s,
            gravity_world_mps2=gravity_world_mps2,
            expected_specific_force_body_mps2=expected_specific_force_body_mps2,
        )

        if (
            reading.gps_valid
            and reading.gps_pos_world_m is not None
            and reading.gps_vel_world_mps is not None
        ):
            self.update_gps(
                reading.gps_pos_world_m,
                reading.gps_vel_world_mps,
                pos_std_m=reading.gps_pos_std_m,
                vel_std_mps=reading.gps_vel_std_mps,
                latency_s=reading.gps_latency_ticks * max(0.0, float(dt_s)),
            )

        if reading.radar_alt_agl_m is not None:
            self.update_radar(
                reading.radar_alt_agl_m,
                noise_std_m=reading.radar_noise_std_m,
                pad_pos_world_m=pad_pos_world_m,
                pad_up_world=pad_up_world,
            )

        self.update_baro(reading.baro_alt_m)

        if (
            expected_thrust_body_n is not None or expected_thrust_world_n is not None
        ) and mass_kg is not None:
            self.update_wind(
                dt_s=dt_s,
                expected_thrust_world_n=expected_thrust_world_n,
                expected_thrust_body_n=expected_thrust_body_n,
                mass_kg=mass_kg,
                air_density_kgm3=air_density_kgm3,
                side_area_m2=side_area_m2,
                frontal_area_m2=frontal_area_m2,
                ground_contact_active=ground_contact_active,
            )
        return self.state()

    def to_observation(
        self,
        *,
        fuel_frac: float,
        com_z_m: float,
        gimbal_rad: np.ndarray,
        dynamic_pressure_kpa: float,
        pad_pos_world_m: np.ndarray | None = None,
        pad_up_world: np.ndarray | None = None,
    ) -> np.ndarray:
        """Build a 22-dim policy observation strictly from EKF-estimated state.

        Layout matches ``Apogee/RealisticRocketLanding-v1``:
          ``[pos(3), vel(3), quat_wxyz(4), ang_vel_world(3), fuel_frac(1), com_z_m(1),
             wind_est(3), gimbal_rad(2), dynamic_pressure_kpa(1), est_alt_agl_m(1)]``
        """
        pad_p = (
            np.zeros(3, dtype=np.float64)
            if pad_pos_world_m is None
            else np.asarray(pad_pos_world_m, dtype=np.float64)
        )
        pad_n = (
            np.array([0.0, 0.0, 1.0], dtype=np.float64)
            if pad_up_world is None
            else np.asarray(pad_up_world, dtype=np.float64)
        )
        rot = quat_to_rotmat(self.quat)
        ang_vel_world = rot @ self._ang_vel_body
        est_alt_agl, _ = self._predict_radar_agl(pad_p, pad_n)
        gimbal = np.asarray(gimbal_rad, dtype=np.float64).reshape(2)

        obs = np.concatenate(
            (
                self.pos,
                self.vel,
                self.quat,
                ang_vel_world,
                np.array(
                    [float(np.clip(fuel_frac, 0.0, 1.0)), float(com_z_m)],
                    dtype=np.float64,
                ),
                self.wind_est,
                gimbal,
                np.array(
                    [
                        max(0.0, float(dynamic_pressure_kpa)),
                        max(0.0, float(est_alt_agl)),
                    ],
                    dtype=np.float64,
                ),
            )
        ).astype(np.float32)
        return obs
