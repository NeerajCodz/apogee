"""Regression checks for terminal accounting and finite Gymnasium transitions."""

import mujoco
import numpy as np
import pytest

from apogee.envs import RocketLandingEnv


@pytest.mark.parametrize("seconds", [True, 1e-14, 1e308, 10**400, "0.01", np.inf])
def test_invalid_horizon(seconds):
    with pytest.raises(ValueError):
        RocketLandingEnv(max_seconds=seconds)


def test_inverted_observation_at_pi_is_valid():
    env = RocketLandingEnv()
    env.reset(options={"scenario": "debug"})
    env.data.qpos[3:7] = (0, 1, 0, 0)
    mujoco.mj_forward(env.model, env.data)
    obs, reward, _, _, info = env.step([-1, 0, 0, 0])
    assert env.observation_space.contains(obs)
    assert np.isfinite(reward)
    assert info["reward_raw"]["tilt"] == pytest.approx(-np.pi * info["time"])


def test_step_requires_a_live_episode_and_charges_timeout_once():
    env = RocketLandingEnv(max_seconds=0.01)
    with pytest.raises(RuntimeError, match="reset"):
        env.step(np.zeros(4))
    for _ in range(2):
        env.reset(seed=1)
        _, _, terminated, truncated, info = env.step(np.zeros(4))
        assert truncated and not terminated
        assert info["reward_raw"]["timeout"] == -1
        with pytest.raises(RuntimeError, match="reset"):
            env.step(np.zeros(4))
        assert env.data.time == pytest.approx(0.01)


@pytest.mark.parametrize(
    "action",
    [
        np.zeros(4, dtype=complex),
        np.full(4, np.iinfo(np.int64).min),
        ["0"] * 4,
        [2**128, 0, 0, 0],
        [np.inf, 0, 0, 0],
        np.zeros((4, 1)),
    ],
)
def test_reject_before_advancing(action):
    env = RocketLandingEnv()
    env.reset(seed=15)
    with pytest.raises(ValueError):
        env.step(action)
    assert env.data.time == 0
    np.testing.assert_array_equal(env.data.ctrl, np.zeros(4))


@pytest.mark.parametrize("degrees,expected", [(10.0, None), (10.0001, "crashed")])
def test_tilt_boundary_uses_simulator_precision(degrees, expected):
    env = RocketLandingEnv()
    env.reset(options={"scenario": "debug"})
    env.data.qpos[:3] = (0, 0, 1.24)
    mujoco.mju_euler2Quat(env.data.qpos[3:7], np.deg2rad([0, degrees, 0]), "xyz")
    mujoco.mj_forward(env.model, env.data)
    assert env.data.ncon > 0
    assert env._classify() == expected
