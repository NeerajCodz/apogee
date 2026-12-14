"""End-to-end checks for the registered task, independent of any renderer."""

import gymnasium as gym
import mujoco
import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env

from apogee.envs import RocketLandingEnv

TASK = "Apogee/RocketLanding-v0"


def test_registered_instances_are_independent_and_repeatable():
    with gym.make(TASK) as left, gym.make(TASK) as right:
        check_env(left.unwrapped)
        assert left.unwrapped.model is not right.unwrapped.model
        assert left.unwrapped.data is not right.unwrapped.data
        for space, size in ((left.action_space, 4), (left.observation_space, 13)):
            assert isinstance(space, gym.spaces.Box)
            assert space.shape == (size,)
            assert space.dtype == np.float32
        for seed in (5, 17, 5):
            first, _ = left.reset(seed=seed)
            second, _ = right.reset(seed=seed)
            np.testing.assert_allclose(first, second, rtol=1e-6, atol=1e-6)
            left.action_space.seed(seed + 77)
            for _ in range(20):
                action = left.action_space.sample()
                a = left.step(action)
                b = right.step(action)
                assert left.observation_space.contains(a[0])
                assert np.isfinite(a[0]).all() and np.isfinite(a[1])
                np.testing.assert_allclose(a[0], b[0], rtol=1e-6, atol=1e-6)
                assert a[1] == pytest.approx(b[1], abs=1e-6)
                assert a[2:4] == b[2:4]
                assert a[4]["outcome"] == b[4]["outcome"]
                if a[2] or a[3]:
                    break
    left.close()
    right.close()


@pytest.mark.parametrize(
    ("command", "controls"),
    [
        ((-1, 0, 0, 0), (0, 0, 0, 0)),
        ((0, 0, 0, 0), (90, 0, 0, 0)),
        ((1, 1, -1, 1), (180, 10, -10, 10)),
        ((0, -1, 1, -1), (90, -10, 10, -10)),
    ],
)
def test_boundary_actions_map_to_the_model(command, controls):
    with gym.make(TASK) as env:
        env.reset(options={"scenario": "debug"})
        action = np.array(command, dtype=np.float32)
        assert env.action_space.contains(action)
        _, _, terminated, truncated, info = env.step(action)
        assert not terminated and not truncated
        np.testing.assert_array_equal(env.unwrapped.data.ctrl, controls)
        assert info["time"] == pytest.approx(5 * env.unwrapped.model.opt.timestep)


def test_rotated_thrust_and_canonical_observations():
    env = RocketLandingEnv()
    env.reset(options={"scenario": "debug"})
    env.data.qpos[3:7] = (0, -1, 0, 0)
    assert tuple(env._obs()[6:10]) == (0, 1, 0, 0)
    env.data.qpos[3:7] = (-np.sqrt(0.5), 0, -np.sqrt(0.5), 0)
    mujoco.mj_forward(env.model, env.data)
    obs, *_ = env.step([1, 0, 0, 0])
    np.testing.assert_allclose(obs[3:6], [0.9, 0, -0.4905], atol=1e-6)
    assert obs[6] > 0 and obs[8] > 0


@pytest.mark.parametrize(
    ("seconds", "position", "velocity", "outcome", "term"),
    [
        (0.01, (0, 0, 1.205), (0, 0, -1), "crashed", "crash"),
        (0.01, (8, 0, 1.1505), (0, 0, -0.1), "crashed", "crash"),
        (0.29, (0, 0, 1.21), (0, 0, -0.1), "landed", "success"),
        (0.01, (20, 0, 3), (1, 0, 0), "out_of_bounds", "out_of_bounds"),
        (0.28, (0, 0, 1.21), (0, 0, -0.1), "timeout", "timeout"),
    ],
)
def test_ties_at_deadline_pay_one_terminal_reward(
    seconds, position, velocity, outcome, term
):
    env = RocketLandingEnv(max_seconds=seconds)
    env.reset(options={"position": position, "velocity": velocity})
    terminal_keys = ("crash", "success", "out_of_bounds", "timeout")
    for _ in range(6):
        _, reward, terminated, truncated, info = env.step([-1, 0, 0, 0])
        assert reward == pytest.approx(sum(info["reward_weighted"].values()))
        paid = [key for key in terminal_keys if info["reward_raw"][key]]
        if terminated or truncated:
            assert paid == [term]
            break
        assert not paid
    assert info["time"] == pytest.approx(seconds)
    assert info["outcome"] == outcome
    assert terminated == (outcome != "timeout")
    assert truncated == (outcome == "timeout")
    with pytest.raises(RuntimeError, match="reset"):
        env.step([-1, 0, 0, 0])
    _, reset_info = env.reset(seed=1)
    assert reset_info["time"] == 0 and reset_info["first_contact"] is None
