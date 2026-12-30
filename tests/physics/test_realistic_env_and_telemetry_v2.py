"""Integration tests for Apogee/RealisticRocketLanding-v1 and Telemetry v2."""

from __future__ import annotations

import json
import math

import gymnasium as gym
import numpy as np
import pytest

import apogee.envs  # noqa: F401
from apogee.telemetry.v2 import (
    PHYSICS_V2_KEYS,
    PHYSICS_V2_OPTIONAL_KEYS,
    TelemetryError,
    build_recording_v2,
    build_sample_v2,
    parse_recording_v2,
)


def test_env_registration_spaces_and_determinism() -> None:
    env = gym.make("Apogee/RealisticRocketLanding-v1")
    try:
        assert env.action_space.shape == (4,)
        assert env.action_space.dtype == np.float32
        assert env.observation_space.shape == (22,)
        assert env.observation_space.dtype == np.float32

        obs1, info1 = env.reset(
            seed=77,
            options={"scenario": "windy"},
        )
        assert env.observation_space.contains(obs1)
        assert set(PHYSICS_V2_KEYS).issubset(set(info1["physics"]))
        assert set(info1["physics"]).issubset(
            PHYSICS_V2_KEYS | PHYSICS_V2_OPTIONAL_KEYS
        )
        assert info1["vehicle"]["material_preset"] == "al_li_2195"
        assert info1["environment"]["planet"] == "earth"

        traj1 = [obs1.copy()]
        for _ in range(10):
            o, _, term, trunc, info = env.step(
                np.array([0.4, 0.1, -0.05, 0.2], dtype=np.float32)
            )
            assert env.observation_space.contains(o)
            assert set(PHYSICS_V2_KEYS).issubset(set(info["physics"]))
            assert set(info["physics"]).issubset(
                PHYSICS_V2_KEYS | PHYSICS_V2_OPTIONAL_KEYS
            )
            traj1.append(o.copy())
            if term or trunc:
                break

        obs2, _ = env.reset(seed=77, options={"scenario": "windy"})
        traj2 = [obs2.copy()]
        for _ in range(len(traj1) - 1):
            o, _, term, trunc, _ = env.step(
                np.array([0.4, 0.1, -0.05, 0.2], dtype=np.float32)
            )
            traj2.append(o.copy())
            if term or trunc:
                break

        for a, b in zip(traj1, traj2, strict=True):
            np.testing.assert_allclose(a, b, atol=1e-6)
    finally:
        env.close()


def test_live_env_conserves_mass_com_inertia_and_material_presets() -> None:
    env = gym.make("Apogee/RealisticRocketLanding-v1")
    try:
        raw = env.unwrapped
        _, info0 = env.reset(
            seed=1,
            options={
                "scenario": "debug",
                "material_preset": "al_li_2195",
                "propellant_fraction": 0.9,
            },
        )
        m0 = info0["physics"]["mass_kg"]
        com0 = info0["physics"]["com_body_m"][2]
        ixx0 = info0["physics"]["inertia_diag_kgm2"][0]

        for _ in range(40):
            _, _, term, trunc, info = env.step(
                np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
            )
            if term or trunc:
                break

        m1 = info["physics"]["mass_kg"]
        com1 = info["physics"]["com_body_m"][2]
        ixx1 = info["physics"]["inertia_diag_kgm2"][0]
        assert m1 < m0 - 15.0
        assert com1 < com0
        assert ixx1 < ixx0
        # Verify MuJoCo model itself holds the updated live mass, CoM, and inertia
        assert raw.model.body_mass[raw.rocket] == pytest.approx(m1, rel=1e-9)
        np.testing.assert_allclose(
            raw.model.body_ipos[raw.rocket],
            info["physics"]["com_body_m"],
            atol=1e-9,
        )
        np.testing.assert_allclose(
            raw.model.body_inertia[raw.rocket],
            info["physics"]["inertia_diag_kgm2"],
            rtol=1e-9,
        )

        # Compare hull material presets: carbon < al-li < steel
        masses = {}
        for mat in ("carbon_composite", "al_li_2195", "steel_304l"):
            _, info_m = env.reset(
                seed=2,
                options={"scenario": "debug", "material_preset": mat},
            )
            masses[mat] = info_m["physics"]["mass_kg"]
        assert masses["carbon_composite"] < masses["al_li_2195"] < masses["steel_304l"]
    finally:
        env.close()


def test_planets_vacuum_drag_tvc_sign_convention_and_zero_fuel_cutoff() -> None:
    env = gym.make("Apogee/RealisticRocketLanding-v1")
    try:
        # Free-fall comparison across Earth, Mars, Moon
        vz_after = {}
        drag_after = {}
        for planet in ("earth", "mars", "moon"):
            env.reset(
                seed=5,
                options={
                    "scenario": "debug",
                    "planet": planet,
                    "position": (0.0, 0.0, 80.0),
                    "velocity": (0.0, 0.0, -5.0),
                    "mean_wind_mps": (12.0, 0.0, 0.0),
                },
            )
            for _ in range(25):
                obs, _, term, trunc, info = env.step(
                    np.array([-1.0, 0.0, 0.0, 0.0], dtype=np.float32)
                )
                if term or trunc:
                    break
            vz_after[planet] = float(obs[5])
            drag_after[planet] = float(np.linalg.norm(info["physics"]["drag_world_n"]))

        # Earth pulls downward fastest, then Mars, then Moon
        assert vz_after["earth"] < vz_after["mars"] < vz_after["moon"]
        assert drag_after["moon"] == 0.0
        assert drag_after["earth"] > drag_after["mars"] > 0.0

        # TVC pitch/yaw and RCS roll sign checks
        env.reset(seed=6, options={"scenario": "debug", "position": (0.0, 0.0, 80.0)})
        for _ in range(15):
            obs_p, _, _, _, _ = env.step(
                np.array([0.8, 1.0, 0.0, 0.0], dtype=np.float32)
            )
        assert obs_p[11] > 0.05  # +gimbal_pitch => +omega_y (nose tilts toward +X)

        env.reset(seed=6, options={"scenario": "debug", "position": (0.0, 0.0, 80.0)})
        for _ in range(15):
            obs_y, _, _, _, _ = env.step(
                np.array([0.8, 0.0, 1.0, 0.0], dtype=np.float32)
            )
        assert obs_y[10] > 0.05  # +gimbal_yaw => +omega_x

        env.reset(seed=6, options={"scenario": "debug", "position": (0.0, 0.0, 80.0)})
        for _ in range(15):
            obs_r, _, _, _, _ = env.step(
                np.array([-1.0, 0.0, 0.0, 1.0], dtype=np.float32)
            )
        assert obs_r[12] > 0.05  # +rcs_roll => +omega_z

        # Zero propellant => strict zero thrust
        env.reset(
            seed=7,
            options={
                "scenario": "debug",
                "position": (0.0, 0.0, 80.0),
                "propellant_fraction": 0.0,
            },
        )
        _, _, _, _, info_dry = env.step(
            np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
        )
        assert info_dry["physics"]["thrust_n"] == 0.0
        assert info_dry["physics"]["propellant_kg"] == 0.0
    finally:
        env.close()


def test_controlled_soft_landing_and_telemetry_v2_roundtrip() -> None:
    env = gym.make("Apogee/RealisticRocketLanding-v1")
    try:
        obs, reset_info = env.reset(
            seed=11,
            options={
                "scenario": "debug",
                "position": (0.0, 0.0, 32.2),
                "velocity": (0.0, 0.0, -4.0),
                "propellant_fraction": 0.65,
            },
        )
        samples = [
            build_sample_v2(
                time_s=0.0,
                position_m=obs[:3],
                orientation_wxyz=obs[6:10],
                physics=reset_info["physics"],
                action=None,
                outcome=None,
            )
        ]

        outcome = None
        last_reward = 0.0
        max_thrust = reset_info["vehicle"]["max_thrust_n"]
        min_throttle = reset_info["vehicle"]["min_throttle"]
        g0 = reset_info["environment"]["gravity_surface_mps2"]

        for _ in range(900):
            alt_agl = float(obs[21])
            vz = float(obs[5])
            mass = float(samples[-1]["physics"]["mass_kg"])
            if alt_agl < 0.25 and abs(vz) < 0.6:
                # MECO just above pad so ground effect clears and legs bear weight cleanly
                throttle_cmd = -1.0
            else:
                v_des = -min(6.0, 0.35 * alt_agl + 0.45)
                a_des = g0 + 1.8 * (v_des - vz)
                thrust_des = max(0.0, mass * a_des)
                throttle_frac = min(1.0, thrust_des / max_thrust)
                if throttle_frac < 0.05:
                    throttle_cmd = -1.0
                else:
                    u = 0.02 + 0.98 * max(0.0, throttle_frac - min_throttle) / (
                        1.0 - min_throttle
                    )
                    throttle_cmd = float(np.clip(2.0 * u - 1.0, -1.0, 1.0))

            action = np.array([throttle_cmd, 0.0, 0.0, 0.0], dtype=np.float32)
            obs, reward, term, trunc, info = env.step(action)
            last_reward = reward
            outcome = info["outcome"]
            samples.append(
                build_sample_v2(
                    time_s=info["time"],
                    position_m=obs[:3],
                    orientation_wxyz=obs[6:10],
                    physics=info["physics"],
                    action=action,
                    outcome=outcome,
                )
            )
            if term or trunc:
                break

        assert outcome == "landed"
        assert last_reward > 100.0
        assert samples[-1]["physics"]["leg_deploy"] == pytest.approx(1.0)
        assert samples[-1]["physics"]["ground_contact_n"] > 0.0

        recording = build_recording_v2(
            samples=samples,
            vehicle=reset_info["vehicle"],
            environment=reset_info["environment"],
        )
        # Round-trip through JSON to verify clean serialization & strict validation
        decoded = json.loads(json.dumps(recording, allow_nan=False))
        validated = parse_recording_v2(decoded)
        assert validated["schema_version"] == 2
        assert len(validated["samples"]) == len(samples)
    finally:
        env.close()


def test_telemetry_v2_validation_rejects_malformed_payloads() -> None:
    valid_physics = {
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
    sample = build_sample_v2(
        time_s=0.0,
        position_m=[0.0, 0.0, 30.0],
        orientation_wxyz=[1.0, 0.0, 0.0, 0.0],
        physics=valid_physics,
    )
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
    rec = build_recording_v2(samples=[sample], vehicle=vehicle, environment=environment)
    assert parse_recording_v2(rec)["schema_version"] == 2

    # Wrong schema version
    bad_ver = dict(rec, schema_version=1)
    with pytest.raises(TelemetryError, match="schema_version"):
        parse_recording_v2(bad_ver)

    # Missing physics key
    bad_phys = dict(valid_physics)
    del bad_phys["mach"]
    bad_sample = dict(sample, physics=bad_phys)
    with pytest.raises(TelemetryError, match="physics"):
        parse_recording_v2(dict(rec, samples=[bad_sample]))

    # Non-positive mass
    neg_mass = dict(valid_physics, mass_kg=-5.0)
    with pytest.raises(TelemetryError, match="mass_kg"):
        parse_recording_v2(dict(rec, samples=[dict(sample, physics=neg_mass)]))

    # Non-finite value
    nan_phys = dict(valid_physics, thrust_n=math.nan)
    with pytest.raises(TelemetryError, match="finite number"):
        parse_recording_v2(dict(rec, samples=[dict(sample, physics=nan_phys)]))
