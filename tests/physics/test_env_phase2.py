"""Integration tests for Phase 2 RealisticRocketLandingEnv scenarios, faults, droneship, and v2 telemetry."""

from __future__ import annotations

import json
import math
from pathlib import Path

import gymnasium as gym
import numpy as np
import pytest

import apogee.envs  # noqa: F401
from apogee.telemetry.v2 import (
    PHYSICS_V2_OPTIONAL_KEYS,
    TelemetryError,
    build_recording_v2,
    build_sample_v2,
    parse_recording_v2,
)


def test_env_engine_out_scheduled_and_manual_produces_asymmetric_torque() -> None:
    env = gym.make("Apogee/RealisticRocketLanding-v1")
    try:
        # 1. Scheduled engine_out scenario (9-engine Octaweb, fails engine #1 at t=0.4s)
        _, info0 = env.reset(
            seed=21,
            options={
                "scenario": "engine_out",
                "position": (0.0, 0.0, 80.0),
                "velocity": (0.0, 0.0, -5.0),
                "attitude": (0.0, 0.0, 0.0),
                "mean_wind_mps": (0.0, 0.0, 0.0),
                "turbulence_intensity": 0.0,
                "engine_out_time_s": 0.4,
                "engine_out_index": 1,
            },
        )
        assert info0["vehicle"]["engine_cluster"] == "9_engine_octaweb"
        assert info0["vehicle"]["num_engines"] == 9
        assert info0["physics"]["engine_health"] == [True] * 9

        # Step at full vertical thrust with zero gimbal until t=0.3s (still healthy & straight)
        for _ in range(15):
            obs_pre, _, _, _, info_pre = env.step(
                np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
            )
        assert all(info_pre["physics"]["engine_health"])
        assert abs(float(obs_pre[11])) < 0.01  # No pitch rotation while symmetric

        # Step past t=0.4s -> outer engine #1 fails (+X side), inducing positive pitch rate (+omega_y)
        for _ in range(30):
            obs_post, _, _, _, info_post = env.step(
                np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
            )
        assert info_post["physics"]["engine_health"][1] is False
        assert sum(info_post["physics"]["engine_health"]) == 8
        assert float(obs_post[11]) > 0.03
        assert info_post["physics"]["pressure_ratio"] > 0.1

        # 2. Manual runtime inject_engine_out() on 3-engine cluster
        env.reset(
            seed=22,
            options={
                "scenario": "debug",
                "engine_cluster": "3_engine",
                "position": (0.0, 0.0, 80.0),
            },
        )
        failed = env.unwrapped.inject_engine_out(0)
        assert failed == 0
        _, _, _, _, info_m = env.step(np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32))
        assert info_m["physics"]["engine_health"] == [False, True, True]
    finally:
        env.close()


def test_env_slosh_com_shift_and_gust_injection_live_mujoco() -> None:
    env = gym.make("Apogee/RealisticRocketLanding-v1")
    try:
        env.reset(
            seed=31,
            options={
                "scenario": "debug",
                "position": (0.0, 0.0, 90.0),
                "velocity": (0.0, 0.0, -4.0),
                "propellant_fraction": 0.85,
            },
        )
        # Inject strong crosswind gust + lateral gimbal maneuver to excite lateral propellant slosh
        gust = env.unwrapped.inject_gust((18.0, -8.0, 0.0), decay_time_s=3.0)
        np.testing.assert_allclose(gust, [18.0, -8.0, 0.0])

        max_slosh = 0.0
        max_com_xy = 0.0
        for _ in range(40):
            _, _, term, trunc, info = env.step(
                np.array([0.85, 0.8, 0.0, 0.0], dtype=np.float32)
            )
            slosh_xy = info["physics"]["slosh_xy_m"]
            com_xyz = info["physics"]["com_body_m"]
            max_slosh = max(max_slosh, math.hypot(slosh_xy[0], slosh_xy[1]))
            max_com_xy = max(max_com_xy, math.hypot(com_xyz[0], com_xyz[1]))
            if term or trunc:
                break

        assert max_slosh > 0.005
        assert max_com_xy > 1e-4
        # Live MuJoCo body_ipos matches the 3D slosh-shifted CoM
        raw = env.unwrapped
        np.testing.assert_allclose(
            raw.model.body_ipos[raw.rocket],
            info["physics"]["com_body_m"],
            atol=1e-9,
        )
    finally:
        env.close()


def test_env_droneship_moving_deck_landing_and_telemetry_v2_pad() -> None:
    env = gym.make("Apogee/RealisticRocketLanding-v1", max_seconds=35.0)
    try:
        obs, reset_info = env.reset(
            seed=42,
            options={
                "scenario": "droneship",
                "droneship_sea_state": 0.85,
                "position": (0.0, 0.0, 26.0),
                "velocity": (0.0, 0.0, -3.5),
                "attitude": (0.0, 0.0, 0.0),
                "mean_wind_mps": (0.0, 0.0, 0.0),
                "turbulence_intensity": 0.0,
                "propellant_fraction": 0.60,
            },
        )
        assert reset_info["environment"]["pad_mode"] == "droneship"

        samples = [
            build_sample_v2(
                time_s=0.0,
                position_m=obs[:3],
                orientation_wxyz=obs[6:10],
                physics=reset_info["physics"],
                action=None,
                outcome=None,
                pad=reset_info["pad"],
            )
        ]

        max_thrust = reset_info["vehicle"]["max_thrust_n"]
        min_throttle = reset_info["vehicle"]["min_throttle"]
        g0 = reset_info["environment"]["gravity_surface_mps2"]
        pad_z_history = [float(reset_info["pad"]["position_m"][2])]
        outcome = None

        for _ in range(900):
            phys = samples[-1]["physics"]
            alt_agl = float(obs[21])
            pad_pos = np.array(phys["pad_pos_m"], dtype=np.float64)
            pad_vel = np.array(phys["pad_vel_mps"], dtype=np.float64)
            rel_vz = float(obs[5]) - float(pad_vel[2])
            mass = float(phys["mass_kg"])

            # Vertical deck-velocity tracking + attitude-rate damping controller
            if (alt_agl < 0.25 and abs(rel_vz) < 0.8) or phys["ground_contact_n"] > 0.0:
                throttle_cmd = -1.0
                gp_cmd, gy_cmd = 0.0, 0.0
            else:
                v_des = float(pad_vel[2]) - min(5.0, 0.35 * alt_agl + 0.45)
                a_des = g0 + 2.2 * (v_des - float(obs[5]))
                t_frac = min(1.0, max(0.0, mass * a_des) / max_thrust)
                if t_frac < 0.05:
                    throttle_cmd = -1.0
                else:
                    u = 0.02 + 0.98 * max(0.0, t_frac - min_throttle) / (
                        1.0 - min_throttle
                    )
                    throttle_cmd = float(np.clip(2.0 * u - 1.0, -1.0, 1.0))

                # Dampen attitude rates cleanly over moving barge center
                rel_x = float(obs[0]) - float(pad_pos[0])
                rel_y = float(obs[1]) - float(pad_pos[1])
                gp_cmd = float(np.clip(-0.02 * rel_x - 1.2 * float(obs[11]), -0.4, 0.4))
                gy_cmd = float(np.clip(0.02 * rel_y - 1.2 * float(obs[10]), -0.4, 0.4))

            action = np.array([throttle_cmd, gp_cmd, gy_cmd, 0.0], dtype=np.float32)
            obs, _, term, trunc, info = env.step(action)
            outcome = info["outcome"]
            pad_z_history.append(float(info["pad"]["position_m"][2]))
            samples.append(
                build_sample_v2(
                    time_s=info["time"],
                    position_m=obs[:3],
                    orientation_wxyz=obs[6:10],
                    physics=info["physics"],
                    action=action,
                    outcome=outcome,
                    pad=info["pad"],
                )
            )
            if term or trunc:
                break

        # Verify drone ship deck actually heaved & pitched during the episode and rocket landed!
        assert max(pad_z_history) - min(pad_z_history) > 0.30
        assert outcome == "landed"
        assert samples[-1]["physics"]["leg_stroke_m"] > 0.05

        # Full JSON round-trip & strict Telemetry v2 validation with per-sample moving `pad`
        rec = build_recording_v2(
            samples=samples,
            vehicle=reset_info["vehicle"],
            environment=reset_info["environment"],
            pad_position_m=tuple(reset_info["pad"]["position_m"]),
            pad_orientation_wxyz=tuple(reset_info["pad"]["orientation_wxyz"]),
        )
        decoded = json.loads(json.dumps(rec, allow_nan=False))
        validated = parse_recording_v2(decoded)
        assert "pad" in validated["samples"][-1]
        assert set(PHYSICS_V2_OPTIONAL_KEYS).issubset(
            set(validated["samples"][-1]["physics"])
        )
    finally:
        env.close()


def test_env_reentry_burn_and_sensor_noise_determinism() -> None:
    env = gym.make("Apogee/RealisticRocketLanding-v1")
    try:
        # 1. Reentry burn scenario produces strong aero-heating, G-load, and stress ratio
        _, info0 = env.reset(seed=51, options={"scenario": "reentry_burn"})
        assert info0["vehicle"]["engine_cluster"] == "3_engine"
        assert info0["physics"]["hull_temp_k"] > 500.0
        for _ in range(25):
            _, _, term, trunc, info = env.step(
                np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
            )
            if term or trunc:
                break
        assert info["physics"]["aero_heat_flux_w_m2"] > 1_000.0
        assert info["physics"]["g_load"] > 1.5
        assert info["physics"]["stress_ratio"] > 0.0

        # 2. Sensor noise scenario: deterministic for identical seed, differs from clean ground truth
        o1, i1 = env.reset(seed=88, options={"scenario": "sensor_noisy"})
        o2, _ = env.reset(seed=88, options={"scenario": "sensor_noisy"})
        np.testing.assert_allclose(o1, o2, atol=1e-12)
        np.testing.assert_allclose(o1, i1["physics"]["sensor_obs"], atol=1e-6)

        act = np.array([0.5, 0.05, -0.05, 0.0], dtype=np.float32)
        seq1 = []
        for _ in range(12):
            o, _, _, _, _ = env.step(act)
            seq1.append(o.copy())

        env.reset(seed=88, options={"scenario": "sensor_noisy"})
        seq2 = []
        for _ in range(12):
            o, _, _, _, _ = env.step(act)
            seq2.append(o.copy())
        for a, b in zip(seq1, seq2, strict=True):
            np.testing.assert_allclose(a, b, atol=1e-12)

        # Clean run with same seed/options except sensor_noise=False differs from noisy obs
        o_clean, _ = env.reset(
            seed=88, options={"scenario": "sensor_noisy", "sensor_noise": False}
        )
        assert not np.allclose(o1, o_clean)
    finally:
        env.close()


def test_telemetry_v2_backward_compatibility_and_phase2_validation() -> None:
    # 1. Existing bundled Phase 1 realistic-demo-v2.json parses cleanly without Phase 2 fields
    demo_path = Path("apps/viewer/realistic-demo-v2.json")
    if demo_path.exists():
        demo_data = json.loads(demo_path.read_text(encoding="utf-8"))
        validated = parse_recording_v2(demo_data)
        assert validated["schema_version"] == 2
        assert len(validated["samples"]) > 10

    # 2. Malformed optional Phase 2 fields are rejected strictly
    base_physics = {
        "mass_kg": 3000.0,
        "propellant_kg": 1000.0,
        "propellant_fraction": 0.55,
        "lox_fraction": 0.55,
        "fuel_fraction": 0.55,
        "com_body_m": [0.0, 0.0, -0.9],
        "cop_body_m": [0.0, 0.0, 0.5],
        "inertia_diag_kgm2": [45000.0, 45000.0, 1100.0],
        "thrust_n": 30000.0,
        "thrust_vector_world_n": [0.0, 0.0, 30000.0],
        "gimbal_rad": [0.0, 0.0],
        "rcs_torque_body_nm": [0.0, 0.0, 0.0],
        "wind_world_mps": [2.0, 0.0, 0.0],
        "drag_world_n": [-50.0, 0.0, 120.0],
        "gravity_world_mps2": [0.0, 0.0, -9.80665],
        "dynamic_pressure_pa": 150.0,
        "air_density_kgm3": 1.225,
        "mach": 0.05,
        "nozzle_temp_k": 900.0,
        "leg_deploy": 0.5,
        "ground_contact_n": 0.0,
    }
    vehicle = {
        "material_preset": "al_li_2195",
        "hull_length_m": 12.0,
        "hull_radius_m": 0.6,
        "dry_mass_kg": 1990.0,
        "max_propellant_kg": 1800.0,
        "max_thrust_n": 75000.0,
    }
    environment = {
        "planet": "earth",
        "gravity_surface_mps2": 9.80665,
        "mean_wind_mps": [0.0, 0.0, 0.0],
        "turbulence_intensity": 0.0,
    }

    # Invalid negative stress_ratio
    bad_stress = dict(base_physics, stress_ratio=-0.1)
    with pytest.raises(TelemetryError, match="stress_ratio"):
        build_recording_v2(
            samples=[
                build_sample_v2(
                    time_s=0.0,
                    position_m=[0, 0, 20],
                    orientation_wxyz=[1, 0, 0, 0],
                    physics=bad_stress,
                )
            ],
            vehicle=vehicle,
            environment=environment,
        )

    # Invalid non-bool engine_health
    bad_health = dict(base_physics, engine_health=[1, 0, 1])
    sample_bad_health = {
        "time_s": 0.0,
        "rocket": {
            "position_m": [0.0, 0.0, 20.0],
            "orientation_wxyz": [1.0, 0.0, 0.0, 0.0],
        },
        "action": None,
        "outcome": None,
        "physics": bad_health,
    }
    with pytest.raises(TelemetryError, match="engine_health"):
        parse_recording_v2(
            {
                "schema_version": 2,
                "frame": "world_z_up_body_z_thrust_wxyz",
                "units": "SI",
                "pad": {
                    "position_m": [0.0, 0.0, 0.0],
                    "orientation_wxyz": [1.0, 0.0, 0.0, 0.0],
                },
                "vehicle": vehicle,
                "environment": environment,
                "samples": [sample_bad_health],
            }
        )

    # Unknown garbage key rejected
    bad_unknown = dict(base_physics, warp_drive_factor=9.9)
    with pytest.raises(TelemetryError, match="unexpected"):
        build_recording_v2(
            samples=[
                build_sample_v2(
                    time_s=0.0,
                    position_m=[0, 0, 20],
                    orientation_wxyz=[1, 0, 0, 0],
                    physics=bad_unknown,
                )
            ],
            vehicle=vehicle,
            environment=environment,
        )
