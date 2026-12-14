import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env

from apogee.envs import RocketLandingEnv


def test_checker_and_reproducible():
    env = RocketLandingEnv()
    check_env(env, skip_render_check=True)
    a, _ = env.reset(seed=42)
    first = env.step(np.zeros(4, dtype=np.float32))
    b, _ = env.reset(seed=42)
    second = env.step(np.zeros(4, dtype=np.float32))
    np.testing.assert_array_equal(a, b)
    np.testing.assert_allclose(first[0], second[0])


def test_action_and_timeout():
    env = RocketLandingEnv(max_seconds=0.03)
    env.reset(seed=1)
    for a in ([1, 2, 0, 0], [np.nan, 0, 0, 0], [0]):
        with pytest.raises(ValueError):
            env.step(a)
    _, _, terminated, truncated, info = env.step(np.zeros(4))
    assert not terminated and truncated and info["outcome"] == "timeout"
    assert info["time"] == pytest.approx(0.03)


def test_contact_classification_and_precedence():
    import mujoco

    env = RocketLandingEnv(max_seconds=0.01)
    env.reset()
    env.data.qpos[:3] = (0, 0, 1.19)
    env.data.qvel[:] = 0
    mujoco.mj_forward(env.model, env.data)
    assert env._classify() is None
    env.data.qpos[:3] = (0, 0, 0.99)
    mujoco.mj_forward(env.model, env.data)
    assert env._classify() == "crashed"
    env.data.qpos[:3] = (8, 0, 1.14)
    mujoco.mj_forward(env.model, env.data)
    assert env._classify() == "crashed"


def test_boundary_terminates_and_requires_reset():
    env = RocketLandingEnv()
    env.reset()
    env.data.qpos[0] = 21
    _, _, terminated, truncated, info = env.step(np.array([-1, 0, 0, 0]))
    assert terminated and not truncated and info["outcome"] == "out_of_bounds"
    with pytest.raises(RuntimeError):
        env.step(np.zeros(4))


def test_reward_diagnostics_and_seed_variation():
    env = RocketLandingEnv()
    first, _ = env.reset(seed=1)
    second, _ = env.reset(seed=2)
    assert not np.array_equal(first, second)
    _, reward, _, _, info = env.step(np.zeros(4))
    assert reward == pytest.approx(sum(info["reward_weighted"].values()))
    assert info["reward_raw"]


def test_packaged_model_matches_source():
    from importlib.resources import files
    from pathlib import Path

    root = Path(__file__).resolve().parents[2]
    assert (
        files("apogee").joinpath("assets/rocket_landing.xml").read_bytes()
        == (root / "assets/mujoco/rocket_landing.xml").read_bytes()
    )


def test_gym_registration():
    import gymnasium as gym

    env = gym.make("Apogee/RocketLanding-v0")
    obs, _ = env.reset(seed=3)
    assert env.observation_space.contains(obs)
    env.close()


@pytest.mark.parametrize("velocity", [(1, 0, 0), (0, 0, -1)])
def test_unsafe_touchdown_is_crash(velocity):
    import mujoco

    env = RocketLandingEnv()
    env.reset(seed=1)
    env.data.qpos[:3] = [0, 0, 1.19]
    env.data.qvel[:3] = velocity
    mujoco.mj_forward(env.model, env.data)
    assert env._classify() == "crashed"


def test_tipped_body_contact_is_crash():
    import mujoco

    env = RocketLandingEnv()
    env.reset(seed=1)
    env.data.qpos[:3] = [0, 0, 0.24]
    env.data.qpos[3:7] = [2**-0.5, 0, 2**-0.5, 0]
    mujoco.mj_forward(env.model, env.data)
    assert env._classify() == "crashed"


def test_split_and_debug_reset():
    env = RocketLandingEnv()
    train, _ = env.reset(seed=31, options={"scenario": "train"})
    evaluation, info = env.reset(seed=31, options={"scenario": "evaluation"})
    again, _ = env.reset(seed=31, options={"scenario": "evaluation"})
    assert 3 <= train[2] < 4 and 4.5 <= evaluation[2] < 5.5
    np.testing.assert_array_equal(again, evaluation)
    assert info["scenario"] == "evaluation"
    debug, _ = env.reset(options={"scenario": "debug"})
    np.testing.assert_array_equal(debug[:3], [0, 0, 3])
    with pytest.raises(ValueError):
        env.reset(options={"scenario": "bogus"})


def test_simulated_safe_and_unsafe_touchdown():
    import mujoco

    env = RocketLandingEnv()
    env.reset(seed=1)
    env.data.qpos[:3] = [0, 0, 1.21]
    env.data.qvel[2] = -0.1
    mujoco.mj_forward(env.model, env.data)
    for _ in range(20):
        _, _, terminated, truncated, info = env.step([-1, 0, 0, 0])
        if terminated or truncated:
            break
    assert info["outcome"] == "landed"
    env.reset(seed=1)
    env.data.qpos[:3] = [0, 0, 1.25]
    env.data.qvel[2] = -1.0
    mujoco.mj_forward(env.model, env.data)
    for _ in range(20):
        _, _, terminated, truncated, info = env.step([-1, 0, 0, 0])
        if terminated or truncated:
            break
    assert info["outcome"] == "crashed"


def test_near_hover_does_not_count_as_supported_landing():
    import mujoco

    env = RocketLandingEnv(max_seconds=1.0)
    env.reset(options={"scenario": "debug"})
    env.data.qpos[:3] = [0, 0, 1.2]
    mujoco.mj_forward(env.model, env.data)
    throttle = 98.099 / 90 - 1
    for _ in range(10):
        _, _, terminated, truncated, info = env.step([throttle, 0, 0, 0])
        if terminated or truncated:
            break
    assert info["outcome"] is None
    assert env._settled == 0


def test_horizon_is_whole_physics_steps():
    with pytest.raises(ValueError, match="integer multiple"):
        RocketLandingEnv(max_seconds=0.015)


def test_rotated_world_velocity():
    import mujoco

    env = RocketLandingEnv()
    env.reset()
    env.data.qpos[3:7] = [2**-0.5, 0, 2**-0.5, 0]
    env.data.qvel[:] = [1, 2, 3, 1, 0, 0]
    mujoco.mj_forward(env.model, env.data)
    obs = env._obs()
    np.testing.assert_allclose(obs[3:6], [1, 2, 3], atol=1e-6)
    np.testing.assert_allclose(obs[10:13], [0, 0, -1], atol=1e-6)
