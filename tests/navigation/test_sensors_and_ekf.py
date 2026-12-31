"""Tests for apogee_navigation sensors, 15-state ES-EKF, Mahalanobis gating, and MuJoCo closed-loop landing."""

from __future__ import annotations

import math

import gymnasium as gym
import numpy as np
import pytest
from apogee_control.realistic_controller import RealisticAutopilot
from apogee_navigation import (
    EKFConfig,
    NavigationEKF,
    SensorConfig,
    SensorSuite,
)
from apogee_navigation.ekf import quat_mul, quat_to_rotmat, rotvec_to_quat
from apogee_telemetry import analyze_flight

import apogee.envs  # noqa: F401
from apogee.telemetry.v2 import (
    PHYSICS_V2_KEYS,
    PHYSICS_V2_OPTIONAL_KEYS,
    build_recording_v2,
    build_sample_v2,
    parse_recording_v2,
)


def test_sensor_suite_determinism_bias_drift_radar_dropout_and_faults() -> None:
    cfg = SensorConfig(gps_latency_ticks=2)
    s1 = SensorSuite(cfg, seed=123)
    s2 = SensorSuite(cfg, seed=123)

    pos = np.array([2.0, -3.0, 50.0])
    vel = np.array([-1.0, 0.5, -8.0])
    quat = np.array([1.0, 0.0, 0.0, 0.0])
    omega = np.array([0.02, -0.01, 0.0])
    spec_f = np.array([0.0, 0.0, 12.0])

    r1_a = s1.sample(
        time_s=0.0,
        dt_s=0.0,
        pos_world_m=pos,
        vel_world_mps=vel,
        quat_wxyz=quat,
        ang_vel_body_radps=omega,
        specific_force_body_mps2=spec_f,
        alt_agl_m=42.8,
        is_reset=True,
    )
    r2_a = s2.sample(
        time_s=0.0,
        dt_s=0.0,
        pos_world_m=pos,
        vel_world_mps=vel,
        quat_wxyz=quat,
        ang_vel_body_radps=omega,
        specific_force_body_mps2=spec_f,
        alt_agl_m=42.8,
        is_reset=True,
    )
    np.testing.assert_allclose(r1_a.accel_body_mps2, r2_a.accel_body_mps2)
    np.testing.assert_allclose(r1_a.gyro_body_radps, r2_a.gyro_body_radps)
    assert r1_a.radar_alt_agl_m == r2_a.radar_alt_agl_m
    assert r1_a.baro_alt_m == r2_a.baro_alt_m

    # Verify bias drifts over time
    b0 = s1.accel_bias_mps2.copy()
    for k in range(1, 50):
        s1.sample(
            time_s=k * 0.02,
            dt_s=0.02,
            pos_world_m=pos + np.array([0.0, 0.0, -0.1 * k]),
            vel_world_mps=vel,
            quat_wxyz=quat,
            ang_vel_body_radps=omega,
            specific_force_body_mps2=spec_f,
            alt_agl_m=max(0.0, 42.8 - 0.1 * k),
        )
    assert not np.allclose(b0, s1.accel_bias_mps2)

    # Verify radar tilt-dependent noise and extreme-tilt dropout (> 45 deg)
    q_tilted_20 = rotvec_to_quat(np.array([0.0, math.radians(20.0), 0.0]))
    q_tilted_60 = rotvec_to_quat(np.array([0.0, math.radians(60.0), 0.0]))
    r_flat = s1.sample(
        time_s=1.02,
        dt_s=0.02,
        pos_world_m=pos,
        vel_world_mps=vel,
        quat_wxyz=quat,
        ang_vel_body_radps=omega,
        specific_force_body_mps2=spec_f,
        alt_agl_m=42.8,
    )
    r_20 = s1.sample(
        time_s=1.04,
        dt_s=0.02,
        pos_world_m=pos,
        vel_world_mps=vel,
        quat_wxyz=q_tilted_20,
        ang_vel_body_radps=omega,
        specific_force_body_mps2=spec_f,
        alt_agl_m=42.8,
    )
    r_60 = s1.sample(
        time_s=1.06,
        dt_s=0.02,
        pos_world_m=pos,
        vel_world_mps=vel,
        quat_wxyz=q_tilted_60,
        ang_vel_body_radps=omega,
        specific_force_body_mps2=spec_f,
        alt_agl_m=42.8,
    )
    assert r_20.radar_alt_agl_m is not None
    assert r_20.radar_noise_std_m > r_flat.radar_noise_std_m
    assert r_60.radar_alt_agl_m is None

    # Verify fault injection and restore
    s1.inject_fault("gps_blackout")
    r_bo = s1.sample(
        time_s=1.08,
        dt_s=0.02,
        pos_world_m=pos,
        vel_world_mps=vel,
        quat_wxyz=quat,
        ang_vel_body_radps=omega,
        specific_force_body_mps2=spec_f,
        alt_agl_m=42.8,
    )
    assert r_bo.gps_healthy is False
    assert r_bo.gps_valid is False
    assert r_bo.gps_pos_world_m is None

    s1.inject_fault("imu_spike")
    r_sp = s1.sample(
        time_s=1.10,
        dt_s=0.02,
        pos_world_m=pos,
        vel_world_mps=vel,
        quat_wxyz=quat,
        ang_vel_body_radps=omega,
        specific_force_body_mps2=spec_f,
        alt_agl_m=42.8,
    )
    assert r_sp.imu_healthy is False
    assert r_sp.imu_spike_active is True
    assert float(np.linalg.norm(r_sp.accel_body_mps2 - spec_f)) > 50.0

    s1.inject_fault("restore")
    r_ok = s1.sample(
        time_s=1.12,
        dt_s=0.02,
        pos_world_m=pos,
        vel_world_mps=vel,
        quat_wxyz=quat,
        ang_vel_body_radps=omega,
        specific_force_body_mps2=spec_f,
        alt_agl_m=42.8,
    )
    assert r_ok.gps_healthy is True
    assert r_ok.imu_healthy is True
    assert r_ok.gps_valid is True

    with pytest.raises(ValueError, match="unknown sensor fault"):
        s1.inject_fault("bad_fault")


def test_ekf_joseph_covariance_symmetry_psd_and_convergence() -> None:
    dt = 0.02
    g_w = np.array([0.0, 0.0, -9.80665])
    suite = SensorSuite(
        SensorConfig(
            accel_init_bias_std_mps2=0.18,
            gyro_init_bias_std_radps=0.006,
            gps_latency_ticks=1,
        ),
        seed=42,
    )
    ekf = NavigationEKF(EKFConfig(foot_span_m=0.0))

    # Synthetic 3D powered descent maneuver with gentle pitch & lateral acceleration
    pos = np.array([5.0, -4.0, 65.0])
    vel = np.array([-1.5, 1.2, -10.0])
    quat = rotvec_to_quat(np.array([0.04, -0.05, 0.02]))
    omega_b = np.array([0.02, -0.03, 0.01])

    # Initialize EKF with deliberate initial estimation error (1.22 m pos, 0.58 m/s vel)
    init_pos_err = float(np.linalg.norm(np.array([0.8, -0.6, 0.7])))
    ekf.reset(
        pos_world_m=pos + np.array([0.8, -0.6, 0.7]),
        vel_world_mps=vel + np.array([-0.4, 0.3, -0.3]),
        quat_wxyz=quat_mul(quat, rotvec_to_quat(np.array([0.03, -0.02, 0.01]))),
        ang_vel_body_radps=omega_b,
        gravity_world_mps2=g_w,
    )

    pos_errors = []
    vel_errors = []
    for k in range(250):  # 5.0 seconds
        t = k * dt
        # Smooth decelerating specific force in world frame
        a_world = np.array([0.3 * math.sin(t), -0.25 * math.cos(t), 1.6])
        rot = quat_to_rotmat(quat)
        spec_f_b = rot.T @ (a_world - g_w)
        omega_b = np.array([0.04 * math.cos(0.8 * t), -0.05 * math.sin(0.7 * t), 0.005])

        # Advance truth
        pos = pos + vel * dt + 0.5 * a_world * (dt * dt)
        vel = vel + a_world * dt
        quat = quat_mul(quat, rotvec_to_quat(omega_b * dt))
        quat /= float(np.linalg.norm(quat))
        alt_agl = max(0.0, float(pos[2]) - 7.35)

        reading = suite.sample(
            time_s=t + dt,
            dt_s=dt,
            pos_world_m=pos,
            vel_world_mps=vel,
            quat_wxyz=quat,
            ang_vel_body_radps=omega_b,
            specific_force_body_mps2=spec_f_b,
            alt_agl_m=alt_agl,
            is_reset=(k == 0),
        )
        state = ekf.step(reading, dt, gravity_world_mps2=g_w)

        # Joseph-form covariance MUST remain symmetric & PSD at every single step
        P = state.covariance
        assert np.all(np.isfinite(P))
        np.testing.assert_allclose(P, P.T, atol=1e-11)
        min_eig = float(np.linalg.eigvalsh(P)[0])
        assert min_eig >= -1e-10, f"covariance lost PSD at step {k}: min_eig={min_eig}"
        assert math.isclose(float(np.linalg.norm(state.quat_wxyz)), 1.0, abs_tol=1e-6)

        pos_errors.append(float(np.linalg.norm(state.pos_world_m - pos)))
        vel_errors.append(float(np.linalg.norm(state.vel_world_mps - vel)))

    # Converged tail error should be well below 0.25 m and 0.15 m/s
    assert float(np.mean(pos_errors[-50:])) < 0.25
    assert float(np.mean(vel_errors[-50:])) < 0.15
    assert pos_errors[-1] < 0.25 * init_pos_err
    # Observable vertical accelerometer bias converges tightly toward true bias
    z_bias_init = abs(float(suite.accel_bias_mps2[2]))
    z_bias_final = abs(float(ekf.state().accel_bias_mps2[2] - suite.accel_bias_mps2[2]))
    assert z_bias_final < max(0.08, z_bias_init)
    assert (
        float(np.linalg.norm(ekf.state().accel_bias_mps2 - suite.accel_bias_mps2))
        < 0.45
    )


def test_ekf_mahalanobis_gating_rejects_imu_spike_and_gps_outlier() -> None:
    dt = 0.02
    g_w = np.array([0.0, 0.0, -9.80665])
    suite = SensorSuite(SensorConfig(gps_latency_ticks=0), seed=99)
    ekf = NavigationEKF(EKFConfig())

    pos = np.array([0.0, 0.0, 50.0])
    vel = np.array([0.0, 0.0, -5.0])
    quat = np.array([1.0, 0.0, 0.0, 0.0])
    omega_b = np.zeros(3)
    spec_f_b = np.array([0.0, 0.0, 9.80665])  # hover

    ekf.reset(
        pos_world_m=pos,
        vel_world_mps=vel,
        quat_wxyz=quat,
        ang_vel_body_radps=omega_b,
        gravity_world_mps2=g_w,
    )

    # Settle filter for 20 clean ticks
    for k in range(20):
        pos = pos + vel * dt
        r = suite.sample(
            time_s=(k + 1) * dt,
            dt_s=dt,
            pos_world_m=pos,
            vel_world_mps=vel,
            quat_wxyz=quat,
            ang_vel_body_radps=omega_b,
            specific_force_body_mps2=spec_f_b,
            alt_agl_m=float(pos[2]) - 7.35,
            is_reset=(k == 0),
        )
        ekf.step(r, dt, gravity_world_mps2=g_w)

    # Inject severe IMU spike for 5 ticks -> Mahalanobis gate MUST reject every spike
    suite.inject_fault("imu_spike", duration_ticks=5)
    for k in range(20, 25):
        pos = pos + vel * dt
        r = suite.sample(
            time_s=(k + 1) * dt,
            dt_s=dt,
            pos_world_m=pos,
            vel_world_mps=vel,
            quat_wxyz=quat,
            ang_vel_body_radps=omega_b,
            specific_force_body_mps2=spec_f_b,
            alt_agl_m=float(pos[2]) - 7.35,
        )
        st = ekf.step(r, dt, gravity_world_mps2=g_w)
        assert st.last_imu_gated is True
        assert float(np.linalg.norm(st.pos_world_m - pos)) < 0.6
        assert float(np.linalg.norm(st.vel_world_mps - vel)) < 0.6

    assert ekf.rejected_imu_count == 5

    # Inject a massive +50 m GPS spoof outlier -> Mahalanobis gate MUST reject it
    before_pos = ekf.pos.copy()
    accepted = ekf.update_gps(
        pos + np.array([50.0, -40.0, 25.0]),
        vel + np.array([15.0, -10.0, 8.0]),
        pos_std_m=0.18,
        vel_std_mps=0.08,
    )
    assert accepted is False
    assert ekf.rejected_measurement_count >= 1
    np.testing.assert_allclose(ekf.pos, before_pos, atol=1e-12)


def test_ekf_wind_estimator_converges_under_crosswind() -> None:
    dt = 0.02
    g_w = np.array([0.0, 0.0, -9.80665])
    ekf = NavigationEKF(EKFConfig())
    true_wind = np.array([10.0, -6.0, 0.0])
    vel = np.array([0.0, 0.0, -8.0])
    mass_kg = 3200.0
    rho = 1.225
    side_area = 14.4
    frontal_area = 1.13
    cd_n = 1.15
    cd_a = 0.78

    # Physically consistent truth kinematics under coupled lateral crossflow drag
    pos = np.array([0.0, 0.0, 80.0])
    thrust_w = np.array([0.0, 0.0, mass_kg * 9.80665])

    ekf.reset(
        pos_world_m=pos,
        vel_world_mps=vel,
        quat_wxyz=np.array([1.0, 0.0, 0.0, 0.0]),
        gravity_world_mps2=g_w,
    )
    for _ in range(150):
        v_rel = vel - true_wind
        v_lat = v_rel[0:2]
        v_lat_mag = float(np.linalg.norm(v_lat))
        f_lat = -0.5 * rho * cd_n * side_area * v_lat_mag * v_lat
        f_z = -0.5 * rho * cd_a * frontal_area * abs(v_rel[2]) * v_rel[2]
        f_aero = np.array([f_lat[0], f_lat[1], f_z], dtype=np.float64)
        spec_f_b = (thrust_w + f_aero) / mass_kg
        a_world = spec_f_b + g_w
        pos = pos + vel * dt + 0.5 * a_world * (dt * dt)
        vel = vel + a_world * dt

        ekf.predict(spec_f_b, np.zeros(3), dt, gravity_world_mps2=g_w)
        ekf.update_gps(pos, vel, pos_std_m=0.08, vel_std_mps=0.04)
        ekf.update_wind(
            dt_s=dt,
            expected_thrust_world_n=thrust_w,
            mass_kg=mass_kg,
            air_density_kgm3=rho,
            side_area_m2=side_area,
            frontal_area_m2=frontal_area,
        )

    est = ekf.state().wind_est_mps
    assert abs(est[0] - true_wind[0]) < 1.5
    assert abs(est[1] - true_wind[1]) < 1.5


def test_closed_loop_mujoco_landing_with_use_ekf_and_fault_resilience() -> None:
    env = gym.make("Apogee/RealisticRocketLanding-v1", max_seconds=35.0)
    try:
        obs, info0 = env.reset(
            seed=108,
            options={
                "scenario": "evaluation",
                "use_ekf": True,
                "position": (4.0, -3.5, 48.0),
                "velocity": (-1.2, 1.0, -7.5),
                "attitude": (0.04, -0.04, 0.0),
                "mean_wind_mps": (4.0, -2.0, 0.0),
                "turbulence_intensity": 1.0,
            },
        )
        assert env.observation_space.contains(obs)
        assert info0["environment"]["use_ekf"] is True
        for key in (
            "ekf_pos_m",
            "ekf_pos_error_m",
            "ekf_vel_error_mps",
            "ekf_sigma_m",
            "ekf_wind_est_mps",
            "gps_healthy",
            "imu_healthy",
        ):
            assert key in info0["physics"]
        assert set(info0["physics"]).issubset(
            PHYSICS_V2_KEYS | PHYSICS_V2_OPTIONAL_KEYS
        )
        assert info0["physics"]["gps_healthy"] is True
        assert info0["physics"]["imu_healthy"] is True

        autopilot = RealisticAutopilot.from_env(env)
        autopilot.reset()

        samples = [
            build_sample_v2(
                time_s=0.0,
                position_m=env.unwrapped.data.qpos[:3].copy(),
                orientation_wxyz=env.unwrapped.data.qpos[3:7].copy(),
                physics=info0["physics"],
                action=None,
                outcome=None,
                pad=info0["pad"],
            )
        ]

        outcome = None
        step_idx = 0
        saw_gps_blackout = False
        saw_imu_spike = False
        while True:
            # Inject a brief GPS blackout (steps 40..60) and IMU spike (steps 90..94) mid-flight
            if step_idx == 40:
                env.unwrapped.inject_sensor_fault("gps_blackout")
            elif step_idx == 60:
                env.unwrapped.inject_sensor_fault("restore")
            elif step_idx == 90:
                env.unwrapped.inject_sensor_fault("imu_spike", duration_ticks=4)

            action = autopilot.compute_action(obs)
            obs, _, terminated, truncated, info = env.step(action)
            step_idx += 1

            if info["physics"]["gps_healthy"] is False:
                saw_gps_blackout = True
            if info["physics"]["imu_healthy"] is False:
                saw_imu_spike = True

            samples.append(
                build_sample_v2(
                    time_s=info["time"],
                    position_m=env.unwrapped.data.qpos[:3].copy(),
                    orientation_wxyz=env.unwrapped.data.qpos[3:7].copy(),
                    physics=info["physics"],
                    action=action,
                    outcome=info["outcome"],
                    pad=info["pad"],
                )
            )
            if terminated or truncated:
                outcome = info["outcome"]
                break

        assert outcome == "landed", f"EKF closed-loop landing failed: outcome={outcome}"
        assert saw_gps_blackout is True
        assert saw_imu_spike is True
        assert env.unwrapped.ekf.rejected_imu_count >= 1

        # Full recording must validate strictly under Telemetry v2 and Forensics!
        recording = parse_recording_v2(
            build_recording_v2(
                samples=samples,
                vehicle=info0["vehicle"],
                environment=info0["environment"],
            )
        )
        report = analyze_flight(recording)
        assert report["outcome"] == "landed"
        assert report["envelope"]["ekf_present"] is True
        assert report["envelope"]["ekf_pos_rmse_m"] is not None
        assert report["envelope"]["ekf_pos_rmse_m"] < 0.75
        assert report["envelope"]["ekf_vel_rmse_mps"] < 0.65
        assert report["mass_audit"]["conserved"] is True
        anomaly_codes = {a["code"] for a in report["anomalies"]}
        assert "gps_blackout" in anomaly_codes
        assert "imu_fault" in anomaly_codes
    finally:
        env.close()


def test_default_use_ekf_false_preserves_backward_compatibility() -> None:
    env = gym.make("Apogee/RealisticRocketLanding-v1")
    try:
        obs, info0 = env.reset(seed=7, options={"scenario": "debug"})
        assert info0["environment"]["use_ekf"] is False
        assert info0["physics"]["ekf_pos_error_m"] == 0.0
        assert info0["physics"]["ekf_sigma_m"] == [0.0, 0.0, 0.0]
        assert info0["physics"]["gps_healthy"] is True
        assert info0["physics"]["imu_healthy"] is True
        np.testing.assert_allclose(obs[:3], env.unwrapped.data.qpos[:3], atol=1e-5)
        obs1, _, _, _, info1 = env.step(
            np.array([0.0, 0.0, 0.0, 0.0], dtype=np.float32)
        )
        assert info1["physics"]["ekf_pos_error_m"] == 0.0
        np.testing.assert_allclose(obs1[:3], env.unwrapped.data.qpos[:3], atol=1e-5)
        assert env.observation_space.contains(obs)
    finally:
        env.close()
