"""Configured Gymnasium runs and physically sampled touchdown diagnostics."""

import math
from dataclasses import asdict, replace

import gymnasium as gym
import mujoco
import numpy as np
import pytest

from apogee.configuration import default_config, resolve_config
from apogee.envs import RocketLandingEnv


def settings(**overrides):
    return resolve_config(asdict(default_config()), overrides)


def test_config_applies_timing_task_and_reward_weights():
    config = settings(
        **{
            "simulation.physics_dt_s": 0.005,
            "simulation.control_substeps": 3,
            "task.max_episode_steps": 2,
            "reward.timeout": 7,
            "reward.control_effort": 2.0,
        }
    )
    with gym.make("Apogee/RocketLanding-v0", config=config) as env:
        env.reset(seed=1)
        for step in (1, 2):
            _, total, terminated, truncated, info = env.step([1, 0, 0, 0])
            assert not terminated and truncated == (step == 2)
            assert info["time"] == pytest.approx(0.015 * step)
            assert info["reward_weighted"]["timeout"] == (-7 if step == 2 else 0)
            assert info["reward_weighted"]["control_effort"] == pytest.approx(-0.03)
            assert info["first_contact"] is None
            assert total == pytest.approx(sum(info["reward_weighted"].values()))


def test_config_separation_and_missing_fuel():
    config = default_config()
    with pytest.raises(ValueError, match="either"):
        RocketLandingEnv(max_seconds=1, config=config)
    with pytest.raises(ValueError, match="fuel"):
        RocketLandingEnv(config=settings(**{"reward.fuel": 1}))
    for count in (0, 1.5, True):
        with pytest.raises(ValueError, match="control_substeps"):
            RocketLandingEnv(
                config=replace(
                    config,
                    simulation=replace(config.simulation, control_substeps=count),
                )
            )


def test_seeded_ranges_and_independent_replay():
    options = {
        "position": ((-1, -2, 3), (1, 2, 4)),
        "velocity": ((-2, -1, -3), (2, 1, 0)),
        "attitude": ((0.0, 0.0, -0.4), (0.0, 0.0, 0.4)),
    }
    env = RocketLandingEnv()
    for seed in range(10):
        obs, _ = env.reset(seed=seed, options=options)
        assert env.observation_space.contains(obs)
        assert env.data.ncon == 0
        for key, vector in (("position", obs[:3]), ("velocity", obs[3:6])):
            low, high = options[key]
            assert np.all(vector >= low) and np.all(vector <= high)
        np.testing.assert_allclose(obs[7:9], 0)
        assert abs(2 * math.atan2(obs[9], obs[6])) <= 0.4
        assert np.linalg.norm(obs[6:10]) == pytest.approx(1)
    repeat = RocketLandingEnv()
    repeat.reset(seed=seed, options=options)
    for _ in range(3):
        a = env.step([-1, 0, 0, 0])
        b = repeat.step([-1, 0, 0, 0])
        np.testing.assert_allclose(a[0], b[0], rtol=1e-6, atol=1e-6)
        assert a[1:] == b[1:]


def test_exact_initial_condition_is_applied_before_observation():
    env = RocketLandingEnv()
    options = {
        "scenario": "evaluation",
        "position": (-1, 1, 2.5),
        "velocity": (0, 0, -1),
    }
    obs, info = env.reset(seed=9000, options=options)
    np.testing.assert_array_equal(obs, [-1, 1, 2.5, 0, 0, -1, 1, 0, 0, 0, 0, 0, 0])
    assert info["scenario"] == "evaluation"


@pytest.mark.parametrize(
    "options",
    [
        {"velocity": ((0, 1, 2), (0, 0, 2))},
        {"velocity": [np.nan, 0, 0]},
        {"attitude": [math.pi + 0.01, 0, 0]},
        {"position": [0, 0, 1]},
        {"position": [21, 0, 2]},
        {"position": [1, 2]},
        {"scenario": "debug", "velocity": [1, 0, 0]},
    ],
)
def test_invalid_reset_options(options):
    with pytest.raises(ValueError):
        RocketLandingEnv().reset(options=options)


def test_bounds_are_inclusive_and_stop_on_the_first_violation():
    for bounds in ((0, 0, 10), (10, 0, 0), (10, 0, np.inf)):
        with pytest.raises(ValueError):
            RocketLandingEnv(bounds=bounds)
    env = RocketLandingEnv(bounds=(10, 0, 10))
    env.reset(options={"position": (10, 0, 3), "velocity": (1, 0, 0)})
    _, _, terminated, truncated, info = env.step([0, 0, 0, 0])
    assert terminated and not truncated and info["outcome"] == "out_of_bounds"
    assert info["time"] == pytest.approx(0.01)
    assert info["first_contact"] is None


@pytest.mark.parametrize(
    ("spin", "tilt", "z", "expected"),
    [
        (0.2, 0, 1.19, None),
        (0.200001, 0, 1.19, "crashed"),
        (0, math.pi / 18, 1.24, None),
        (0, math.pi / 18 + 1e-6, 1.24, "crashed"),
    ],
)
def test_inclusive_contact_thresholds_use_simulator_precision(spin, tilt, z, expected):
    env = RocketLandingEnv()
    env.reset(options={"scenario": "debug"})
    env.data.qpos[2] = z
    env.data.qvel[3] = spin
    mujoco.mju_euler2Quat(env.data.qpos[3:7], np.array([tilt, 0.0, 0.0]), "xyz")
    mujoco.mj_forward(env.model, env.data)
    assert env.data.ncon > 0
    assert env._classify() == expected


def test_first_contact_is_a_snapshot_and_hold_excludes_time_in_air():
    config = settings(**{"task.stable_contact_s": 0.1})
    env = RocketLandingEnv(config=config)
    env.reset(options={"position": (0, 0, 1.21), "velocity": (0, 0, -0.1)})
    _, _, terminated, truncated, info = env.step([-1, 0, 0, 0])
    assert not terminated and not truncated
    first = info["first_contact"].copy()
    assert 0 < first["time"] < info["time"]
    assert first["observation"][5] < 0
    info["first_contact"].clear()
    for _ in range(4):
        _, _, terminated, truncated, info = env.step([-1, 0, 0, 0])
        if terminated or truncated:
            break
    assert info["outcome"] == "landed"
    assert info["first_contact"] == first
    assert info["time"] - first["time"] == pytest.approx(0.1)
    env.reset()
    assert env.step([-1, 0, 0, 0])[-1]["first_contact"] is None


def test_stricter_touchdown_speed_is_used():
    config = settings(**{"task.max_vertical_speed_m_s": 0.1})
    env = RocketLandingEnv(config=config)
    env.reset(options={"position": (0, 0, 1.21), "velocity": (0, 0, -0.1)})
    _, _, terminated, truncated, info = env.step([-1, 0, 0, 0])
    assert terminated and not truncated
    assert info["outcome"] == "crashed"
    assert info["time"] == info["first_contact"]["time"]
