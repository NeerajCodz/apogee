"""Unit and live MuJoCo closed-loop tests for `apogee_guidance` (G-FOLD & Adaptive MPC)."""

from __future__ import annotations

import math

import gymnasium as gym
import numpy as np
import pytest
from apogee_guidance import (
    AdaptiveMPCController,
    GFOLDGuidance,
    plan_trajectory,
    solve_discrete_lqr_gain,
)
from apogee_material import build_vehicle_spec

import apogee.envs  # noqa: F401 - register Apogee/RealisticRocketLanding-v1


def _make_obs(
    *,
    pos=(0.0, 0.0, 45.0),
    vel=(0.0, 0.0, -6.0),
    quat=(1.0, 0.0, 0.0, 0.0),
    ang_vel=(0.0, 0.0, 0.0),
    fuel_frac=0.80,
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
    controller_cls: type[GFOLDGuidance | AdaptiveMPCController],
    *,
    seed: int,
    options: dict,
    max_steps: int = 2400,
) -> dict:
    obs, info = env.reset(seed=seed, options=options)
    ctrl = controller_cls.from_env(env)
    ctrl.reset()
    total_reward = 0.0
    outcome = "timeout"
    for _ in range(max_steps):
        action = ctrl(obs, info=info)
        assert action.shape == (4,)
        assert action.dtype == np.float32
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
        "fuel_frac": float(obs[13]),
    }


def test_gfold_plan_trajectory_structure_and_feasibility():
    spec = build_vehicle_spec("al_li_2195")
    res = plan_trajectory(
        state={
            "position_m": [14.0, -8.0, 68.0],
            "velocity_mps": [-2.5, 1.5, -10.0],
            "propellant_fraction": 0.85,
            "wind_mps": [5.0, -2.0, 0.0],
        },
        target_pad={"position_m": [0.0, 0.0, 0.0], "velocity_mps": [0.0, 0.0, 0.0]},
        vehicle_spec=spec,
        planet="earth",
    )
    assert res["feasible"] is True
    assert res["time_to_go_s"] > 2.0
    assert res["est_fuel_kg"] > 0.0
    assert res["est_delta_v_mps"] > 0.0
    assert res["max_g_load"] > 0.8
    assert res["max_q_pa"] >= 0.0
    assert len(res["points_m"]) == len(res["profile"]) >= 20
    # Final trajectory point converges cleanly onto pad center at foot offset
    end_pt = res["points_m"][-1]
    assert math.hypot(end_pt[0], end_pt[1]) < 0.1
    assert abs(end_pt[2] - (-spec.foot_z_m)) < 0.15
    for row in res["profile"]:
        assert set(row.keys()) == {"t", "alt", "speed", "thrust_kn", "g_load", "q_kpa"}


def test_gfold_plan_trajectory_moving_pad_and_infeasible_fuel():
    gfold = GFOLDGuidance()
    moving = gfold.plan_trajectory(
        state={
            "position_m": [10.0, 0.0, 65.0],
            "velocity_mps": [0.0, 0.0, -8.0],
            "propellant_fraction": 0.85,
        },
        target_pad={"position_m": [2.0, -1.0, 0.2], "velocity_mps": [0.4, -0.2, 0.15]},
        planet="earth",
    )
    assert moving["feasible"] is True
    tf = moving["time_to_go_s"]
    end_pt = moving["points_m"][-1]
    assert end_pt[0] == pytest.approx(2.0 + 0.4 * tf, abs=0.25)
    assert end_pt[1] == pytest.approx(-1.0 - 0.2 * tf, abs=0.25)

    # Tiny propellant budget must be flagged infeasible
    starved = gfold.plan_trajectory(
        state={
            "position_m": [20.0, 0.0, 80.0],
            "velocity_mps": [0.0, 0.0, -18.0],
            "propellant_fraction": 0.005,
        },
        planet="earth",
    )
    assert starved["feasible"] is False
    assert "insufficient_propellant" in starved["infeasibility_reasons"]


def test_gfold_plan_trajectory_planets_scale_fuel_with_gravity():
    state = {
        "position_m": [8.0, -6.0, 58.0],
        "velocity_mps": [-1.0, 1.0, -6.0],
        "propellant_fraction": 0.85,
    }
    earth = plan_trajectory(state, planet="earth")
    mars = plan_trajectory(state, planet="mars")
    moon = plan_trajectory(state, planet="moon")
    assert earth["feasible"] and mars["feasible"] and moon["feasible"]
    assert earth["est_fuel_kg"] > mars["est_fuel_kg"] > moon["est_fuel_kg"]


def test_lqr_gain_and_adaptive_mpc_slosh_and_engine_out():
    dt = 0.15
    a_mat = np.array([[1.0, dt], [0.0, 1.0]])
    b_mat = np.array([[0.5 * dt * dt], [dt]])
    k_gain = solve_discrete_lqr_gain(
        a_mat, b_mat, np.diag([1.5, 3.0]), np.array([[1.5]])
    )
    assert k_gain.shape == (1, 2)
    assert k_gain[0, 0] > 0.0 and k_gain[0, 1] > 0.0

    mpc = AdaptiveMPCController()
    obs = _make_obs(pos=(0.0, 0.0, 40.0), vel=(0.0, 0.0, -5.0))
    # Lateral slosh CoM shift (+x) must produce negative gimbal pitch command to cancel +tau_y
    act_center = mpc(
        obs,
        info={"physics": {"com_body_m": [0.0, 0.0, -0.4], "slosh_xy_m": [0.0, 0.0]}},
    )
    mpc.reset()
    act_slosh_x = mpc(
        obs,
        info={"physics": {"com_body_m": [0.18, 0.0, -0.4], "slosh_xy_m": [0.18, 0.0]}},
    )
    assert float(act_slosh_x[1]) < float(act_center[1])

    # Engine-out (e.g. 2 of 3 engines healthy) commands higher throttle during active braking
    obs_brake = _make_obs(pos=(0.0, 0.0, 22.0), vel=(0.0, 0.0, -9.0))
    mpc.reset()
    act_nom = mpc(obs_brake, info={"physics": {"engine_health": [True, True, True]}})
    mpc.reset()
    act_out = mpc(obs_brake, info={"physics": {"engine_health": [True, False, True]}})
    assert float(act_out[0]) > float(act_nom[0])

    # Online disturbance observer detects persistent unmodeled pitch angular acceleration
    mpc.reset()
    for step in range(10):
        obs_dist = _make_obs(ang_vel=(0.0, 0.04 * step, 0.0))
        mpc(obs_dist, info={"physics": {"mass_kg": 3000.0}})
    assert abs(mpc.last_diagnostics["torque_dist_est_nm"][1]) > 50.0


@pytest.mark.parametrize("controller_cls", [GFOLDGuidance, AdaptiveMPCController])
@pytest.mark.parametrize(
    "options",
    [
        {"scenario": "debug"},
        {"scenario": "windy"},
        {"scenario": "hover_slam"},
        {"scenario": "droneship"},
        {"scenario": "engine_out"},
        {"scenario": "evaluation", "planet": "mars"},
        {"scenario": "evaluation", "planet": "moon"},
    ],
)
def test_guidance_controllers_land_live_mujoco(controller_cls, options):
    with gym.make("Apogee/RealisticRocketLanding-v1", max_seconds=45.0) as env:
        res = _run_live_episode(env, controller_cls, seed=42, options=options)
    assert res["outcome"] == "landed"
    assert res["vz_mps"] < 2.0
    assert res["fuel_frac"] > 0.0


@pytest.mark.parametrize("controller_cls", [GFOLDGuidance, AdaptiveMPCController])
def test_guidance_controllers_windy_multi_seed_reliability(controller_cls):
    trials = 10
    landed = 0
    with gym.make("Apogee/RealisticRocketLanding-v1", max_seconds=45.0) as env:
        for i in range(trials):
            res = _run_live_episode(
                env, controller_cls, seed=2000 + i, options={"scenario": "windy"}
            )
            if res["outcome"] == "landed":
                landed += 1
    assert landed / trials >= 0.90
