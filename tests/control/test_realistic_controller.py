"""Unit and live MuJoCo closed-loop tests for the physics-aware realistic autopilot."""

from __future__ import annotations

import math
from types import SimpleNamespace

import gymnasium as gym
import numpy as np
import pytest
from apogee_aerodynamics import AtmosphereModel
from apogee_material import build_vehicle_spec
from apogee_physics import PropulsionModel, compute_mass_properties

import apogee.envs  # noqa: F401 - registers Apogee/RealisticRocketLanding-v1
from apogee.control import (
    ACTION_DIM,
    OBS_DIM,
    RealisticAutopilot,
    VehicleControllerParams,
    load_realistic_config,
    map_thrust_to_throttle_cmd,
    quat_to_rotmat,
    tilt_angle_rad,
)


def _make_obs(
    *,
    pos=(0.0, 0.0, 40.0),
    vel=(0.0, 0.0, -5.0),
    quat=(1.0, 0.0, 0.0, 0.0),
    ang_vel=(0.0, 0.0, 0.0),
    fuel_frac=0.8,
    com_z_m=-0.4,
    wind=(0.0, 0.0, 0.0),
    gimbal=(0.0, 0.0),
    q_kpa=0.05,
    alt_agl=None,
) -> np.ndarray:
    if alt_agl is None:
        alt_agl = pos[2] - 7.2
    return np.array(
        [
            *pos,
            *vel,
            *quat,
            *ang_vel,
            fuel_frac,
            com_z_m,
            *wind,
            *gimbal,
            q_kpa,
            alt_agl,
        ],
        dtype=np.float32,
    )


def _run_live_episode(
    env: gym.Env,
    *,
    seed: int,
    options: dict,
    max_steps: int = 2400,
) -> dict:
    obs, info = env.reset(seed=seed, options=options)
    ap = RealisticAutopilot.from_env(env)
    ap.reset()
    total_reward = 0.0
    outcome = "timeout"
    for _ in range(max_steps):
        action = ap(obs, info=info)
        assert action.shape == (ACTION_DIM,)
        assert np.all(np.isfinite(action))
        assert np.all(np.abs(action) <= 1.0)
        obs, reward, terminated, truncated, info = env.step(action)
        total_reward += float(reward)
        if terminated or truncated:
            outcome = str(
                info.get("outcome") or ("timeout" if truncated else "crashed")
            )
            break
    return {
        "outcome": outcome,
        "reward": total_reward,
        "pos_xy_m": float(np.linalg.norm(obs[:2])),
        "vz_mps": float(abs(obs[5])),
        "vxy_mps": float(np.linalg.norm(obs[3:5])),
        "tilt_deg": math.degrees(tilt_angle_rad(obs[6:10])),
        "fuel_frac": float(obs[13]),
    }


def test_realistic_config_loads_and_builds_autopilot():
    cfg = load_realistic_config()
    assert cfg["schema_version"] == 2
    assert cfg["environment"] == "Apogee/RealisticRocketLanding-v1"
    ap = RealisticAutopilot.from_config(cfg)
    obs = _make_obs()
    action = ap(obs)
    assert action.shape == (ACTION_DIM,)
    assert action.dtype == np.float32
    assert np.all(action >= -1.0) and np.all(action <= 1.0)


def test_observation_validation_rejects_bad_inputs():
    ap = RealisticAutopilot()
    with pytest.raises(ValueError, match=str(OBS_DIM)):
        ap(np.zeros(13, dtype=np.float32))
    bad = _make_obs()
    bad[0] = np.nan
    with pytest.raises(ValueError):
        ap(bad)


def test_throttle_mapping_inverts_real_propulsion_model():
    spec = build_vehicle_spec("al_li_2195")
    prop = PropulsionModel(spec)
    cmd_off = map_thrust_to_throttle_cmd(0.0, spec.max_thrust_n, spec.min_throttle)
    assert prop._command_to_target_throttle(cmd_off) == 0.0
    for frac in (spec.min_throttle, 0.35, 0.5, 0.75, 1.0):
        cmd = map_thrust_to_throttle_cmd(
            frac * spec.max_thrust_n,
            spec.max_thrust_n,
            spec.min_throttle,
            allow_cutoff=False,
        )
        got = prop._command_to_target_throttle(cmd)
        assert got == pytest.approx(frac, abs=1e-3)


def test_from_env_reads_real_planet_and_vehicle_specs():
    for planet, expected_g, expected_rho in [
        ("earth", 9.80665, 1.225),
        ("mars", 3.72076, 0.020),
        ("moon", 1.625, 0.0),
    ]:
        spec = build_vehicle_spec("steel_304l")
        atmo = AtmosphereModel(planet)
        mock_env = SimpleNamespace(
            vehicle_spec=spec, atmosphere=atmo, propulsion=PropulsionModel(spec)
        )
        ap = RealisticAutopilot.from_env(mock_env)
        assert ap.params.gravity_mps2 == pytest.approx(expected_g)
        assert ap.params.air_density_kgm3 == pytest.approx(expected_rho)
        assert ap.params.dry_mass_kg == pytest.approx(spec.dry_mass_kg)
        assert ap.params.max_thrust_n == pytest.approx(spec.max_thrust_n)


def test_lever_arm_and_mass_gain_scheduling():
    ap = RealisticAutopilot()
    angle = math.radians(1.5)
    quat_tilted = (math.cos(angle / 2), 0.0, math.sin(angle / 2), 0.0)
    obs_high_com = _make_obs(quat=quat_tilted, com_z_m=1.0, fuel_frac=0.9)
    obs_low_com = _make_obs(quat=quat_tilted, com_z_m=-3.0, fuel_frac=0.9)
    act_high = ap(obs_high_com)
    ap.reset()
    act_low = ap(obs_low_com)
    assert abs(float(act_low[1])) > abs(float(act_high[1]))
    assert abs(float(act_high[1])) < 1.0


def test_tvc_torque_sign_restores_tilted_booster_with_real_propulsion():
    spec = build_vehicle_spec("al_li_2195")
    prop = PropulsionModel(spec)
    prop.reset(propellant_fraction=0.8, initial_throttle=0.6)
    mp = compute_mass_properties(spec, prop.lox_kg, prop.rp1_kg)
    ap = RealisticAutopilot(
        VehicleControllerParams(
            dry_mass_kg=spec.dry_mass_kg,
            max_propellant_kg=spec.max_propellant_kg,
            max_thrust_n=spec.max_thrust_n,
        )
    )
    ang = math.radians(8.0)
    quat_pos_y = np.array([math.cos(ang / 2), 0.0, math.sin(ang / 2), 0.0])
    obs = _make_obs(
        pos=(0.0, 0.0, 35.0),
        vel=(0.0, 0.0, -3.0),
        quat=quat_pos_y,
        com_z_m=float(mp.com_body_m[2]),
    )
    act = ap(obs)
    out = prop.step(
        dt_s=0.05,
        action=act,
        ambient_pressure_pa=101325.0,
        ambient_temp_k=288.15,
        com_body_m=mp.com_body_m,
        altitude_agl_m=28.0,
        rot_body_to_world=quat_to_rotmat(quat_pos_y),
    )
    assert float(out.tvc_torque_body_nm[1]) < 0.0


def test_touchdown_cutoff_latches_on_soft_contact():
    ap = RealisticAutopilot()
    obs = _make_obs(pos=(0.2, -0.1, 7.22), vel=(0.05, -0.05, -0.1), alt_agl=0.02)
    action = ap(obs, info={"physics": {"ground_contact_n": 15000.0, "mass_kg": 2200.0}})
    assert float(action[0]) == -1.0
    assert ap.last_diagnostics["phase"] == "touchdown_cutoff"


@pytest.mark.parametrize(
    "options",
    [
        {"scenario": "debug"},
        {"scenario": "windy"},
        {"scenario": "hover_slam"},
        {"scenario": "evaluation", "planet": "mars"},
        {"scenario": "evaluation", "planet": "moon"},
        {"scenario": "evaluation", "material_preset": "steel_304l"},
        {"scenario": "evaluation", "material_preset": "carbon_composite"},
    ],
)
def test_autopilot_lands_live_on_realistic_mujoco_env(options):
    with gym.make("Apogee/RealisticRocketLanding-v1", max_seconds=45.0) as env:
        res = _run_live_episode(env, seed=42, options=options)
    assert res["outcome"] == "landed"
    assert res["vz_mps"] < 1.5
    assert res["fuel_frac"] > 0.0


def test_autopilot_windy_multi_seed_landing_rate_live_mujoco():
    trials = 10
    landed = 0
    with gym.make("Apogee/RealisticRocketLanding-v1", max_seconds=45.0) as env:
        for i in range(trials):
            res = _run_live_episode(env, seed=1000 + i, options={"scenario": "windy"})
            if res["outcome"] == "landed":
                landed += 1
    assert landed / trials >= 0.90
