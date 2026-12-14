"""Test the v0 PID debug baseline without a renderer or training dependencies."""

import numpy as np
import pytest

from apogee.envs import RocketLandingEnv
from apogee.evaluation.pid import PIDController, PIDGains


def upright():
    return np.array([0, 0, 3, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0], dtype=np.float32)


def test_hover_and_descent():
    hover = PIDController(hover_height_m=3)
    obs = upright()
    throttle = 9.81 / 9 - 1
    np.testing.assert_allclose(hover(obs), [throttle, 0, 0, 0])
    assert PIDController()(obs)[0] < throttle
    obs[2] -= 0.25
    assert hover(obs)[0] > throttle


def test_lateral_signs_body_frame_and_quaternion_equivalence():
    obs = upright()
    obs[:2] = [0.2, 0.1]
    action = PIDController()(obs)
    assert action[1] > 0 and action[2] < 0
    # After +90 degrees yaw, body +X points along world +Y.
    obs[6:10] = [2**-0.5, 0, 0, 2**-0.5]
    original = obs.copy()
    rotated = PIDController()(obs)
    np.testing.assert_array_equal(obs, original)
    np.testing.assert_allclose(rotated[1:3], [action[2], -action[1]], atol=1e-6)
    obs[6:10] *= -1
    np.testing.assert_array_equal(PIDController()(obs), rotated)


def test_angular_damping_and_saturation():
    obs = upright()
    obs[5] = -20
    obs[10:] = [20, -20, 20]
    np.testing.assert_array_equal(PIDController()(obs), [1, -1, 1, -1])
    obs[5] = 20
    assert PIDController()(obs)[0] == -1
    obs = upright()
    obs[6:10] = [np.cos(0.01), 0, np.sin(0.01), 0]
    assert PIDController()(obs)[2] < 0


def test_integral_is_bounded_and_reset_clears_history():
    controller = PIDController(hover_height_m=3)
    obs = upright()
    obs[5] = -0.2
    first = controller(obs)
    assert controller(obs)[0] > first[0]
    for _ in range(100):
        action = controller(obs)
    g = controller.gains
    expected = (9.81 + 0.2 * g.speed_p + g.speed_i * g.integral_limit_m) / 9 - 1
    assert action[0] == pytest.approx(expected)
    obs[5] = -20
    controller(obs)
    controller.reset()
    obs[5] = -0.2
    np.testing.assert_array_equal(controller(obs), first)


def test_saturation_freezes_integral():
    controller = PIDController(hover_height_m=3)
    obs = upright()
    obs[5] = -20
    for _ in range(50):
        assert controller(obs)[0] == 1
    controller(upright())  # Flush the derivative after the measurement jump.
    assert controller(upright())[0] == pytest.approx(9.81 / 9 - 1)


@pytest.mark.parametrize("bad", [np.nan, -np.inf, 0, -1, True, "0.05"])
def test_reject_bad_parameters(bad):
    with pytest.raises(ValueError):
        PIDController(dt_s=bad)
    with pytest.raises(ValueError):
        PIDGains(speed_p=bad)


def test_invalid_settings_and_measurements():
    with pytest.raises(ValueError):
        PIDController(hover_height_m=1.2)
    with pytest.raises(ValueError):
        PIDGains(touchdown_m_s=1.2)
    for obs in (
        np.zeros(13),
        np.zeros((13, 1)),
        np.full(13, np.inf),
        np.full(13, np.nan),
        np.full(13, 1e80),
    ):
        with pytest.raises(ValueError):
            PIDController()(obs)


@pytest.mark.parametrize("hover_height_m", [None, 3.0])
def test_episode_smoke(hover_height_m):
    controller = PIDController(hover_height_m=hover_height_m)
    with RocketLandingEnv(max_seconds=5) as env:
        obs, _ = env.reset(seed=42, options={"scenario": "debug"})
        for _ in range(100):
            action = controller(obs)
            assert action.dtype == np.float32 and env.action_space.contains(action)
            obs, _, terminated, truncated, info = env.step(action)
            if terminated or truncated:
                break
        assert terminated != truncated
        assert info["outcome"] in {"landed", "crashed", "out_of_bounds", "timeout"}
        if hover_height_m is not None:
            assert truncated
            assert obs[2] == pytest.approx(hover_height_m, abs=1e-4)
