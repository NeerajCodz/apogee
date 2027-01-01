"""Comprehensive physics, plume cross-wash, separation safety, and sync landing tests for DualBoosterEnv."""

from __future__ import annotations

import gymnasium as gym
import numpy as np
import pytest
from apogee_catch_tower import (
    LZ1_POS_M,
    LZ2_POS_M,
    MIN_SAFE_SEPARATION_M,
    DualBoosterConfig,
    DualBoosterCoordinator,
    DualBoosterEnv,
    compute_plume_crosswash_force,
    run_dual_booster_mission,
)

import apogee.envs  # noqa: F401
from apogee.telemetry.v2 import (
    _pose,
    _validate_environment,
    _validate_physics,
    _validate_vehicle,
)


def test_plume_crosswash_inverse_square_and_altitude_physics() -> None:
    """Inter-booster exhaust cross-wash pushes outward, decays inverse-square in distance and exp in altitude."""
    p_src = np.array([-14.0, 0.0, 9.0], dtype=np.float64)
    p_near = np.array([-2.0, 0.0, 9.0], dtype=np.float64)
    p_far = np.array([14.0, 0.0, 9.0], dtype=np.float64)
    p_high = np.array([14.0, 0.0, 45.0], dtype=np.float64)

    f_zero, t_zero = compute_plume_crosswash_force(p_src, p_far, 0.0)
    assert np.allclose(f_zero, 0.0)
    assert np.allclose(t_zero, 0.0)

    f_near, t_near = compute_plume_crosswash_force(p_src, p_near, 50_000.0)
    f_far, _ = compute_plume_crosswash_force(p_src, p_far, 50_000.0)
    f_high, _ = compute_plume_crosswash_force(p_src, p_high, 50_000.0)

    # Pushes target outward (+X) with zero Z component
    assert f_near[0] > 0.0
    assert f_far[0] > 0.0
    assert abs(f_near[2]) < 1e-12
    # Strictly stronger when closer and lower
    assert f_near[0] > f_far[0] > f_high[0] > 0.0
    # Lower-fuselage impingement generates nonzero pitching torque
    assert float(np.linalg.norm(t_near)) > 0.0


def test_gym_registration_and_env_spaces() -> None:
    """Apogee/DualBoosterLanding-v1 registers cleanly with 8D action and 46D observation spaces."""
    env = gym.make("Apogee/DualBoosterLanding-v1")
    try:
        assert isinstance(env.unwrapped, DualBoosterEnv)
        obs, info = env.reset(seed=42)
        assert env.observation_space.contains(obs)
        assert obs.shape == (46,)
        assert env.action_space.shape == (8,)
        assert info["outcome_a"] is None
        assert info["outcome_b"] is None
        assert info["separation_m"] > MIN_SAFE_SEPARATION_M
    finally:
        env.close()


@pytest.mark.parametrize("seed", [42, 13])
def test_dual_booster_synchronized_landing_with_crosswash(seed: int) -> None:
    """Both boosters land simultaneously onto LZ-1 and LZ-2 under wind & plume cross-wash coupling."""
    rec = run_dual_booster_mission(
        DualBoosterConfig(
            wind_speed_mps=4.0,
            turbulence_intensity=0.8,
            enable_crosswash=True,
            seed=seed,
        )
    )

    assert rec["schema_version"] == 2
    assert rec["mission_type"] == "dual_booster"
    assert rec["pads"] == [list(LZ1_POS_M), list(LZ2_POS_M)]

    summary = rec["summary"]
    assert summary["outcome_a"] == "landed"
    assert summary["outcome_b"] == "landed"
    assert summary["both_landed"] is True
    assert summary["sync_delta_s"] < 1.5
    assert summary["min_separation_m"] > MIN_SAFE_SEPARATION_M
    assert summary["error_a_m"] < 2.5
    assert summary["error_b_m"] < 2.5
    assert summary["peak_crosswash_n"] > 20.0
    assert summary["fuel_a_remaining_pct"] > 0.0
    assert summary["fuel_b_remaining_pct"] > 0.0

    _pose(rec["pad"], "$.pad")
    _validate_vehicle(rec["vehicle"], "$.vehicle")
    _validate_environment(rec["environment"], "$.environment")

    samples = rec["samples"]
    assert len(samples) >= 30
    prev_t = -1.0
    for idx, s in enumerate(samples):
        assert s["time_s"] > prev_t
        prev_t = s["time_s"]
        _pose(s["rocket"], f"$.samples[{idx}].rocket")
        _validate_physics(s["physics"], f"$.samples[{idx}].physics")
        bb = s["booster_b"]
        _pose(bb["rocket"], f"$.samples[{idx}].booster_b.rocket")
        _validate_physics(bb["physics"], f"$.samples[{idx}].booster_b.physics")
        assert s["separation_m"] > MIN_SAFE_SEPARATION_M
        if idx < len(samples) - 1:
            assert s["outcome"] is None
            assert bb["outcome"] is None
        else:
            assert s["outcome"] == "landed"
            assert bb["outcome"] == "landed"


def test_separation_violation_triggers_crash() -> None:
    """Violating minimum inter-booster separation triggers crash safety detection."""
    env = DualBoosterEnv(mean_wind_mps=(0.0, 0.0, 0.0), turbulence_intensity=0.0)
    env.reset(
        seed=5,
        options={
            "position_a": (-0.9, 0.0, 45.0),
            "position_b": (0.9, 0.0, 45.0),
            "velocity_a": (0.0, 0.0, -2.0),
            "velocity_b": (0.0, 0.0, -2.0),
            "attitude_a": (0.0, 0.0, 0.0),
            "attitude_b": (0.0, 0.0, 0.0),
        },
    )
    _obs, _r, term, _trunc, info = env.step(np.zeros(8, dtype=np.float32))
    assert term is True
    assert info["outcome_a"] == "crashed"
    assert info["outcome_b"] == "crashed"


def test_dual_booster_coordinator_direct_loop_and_determinism() -> None:
    """Direct DualBoosterCoordinator loop lands both boosters cleanly and deterministically."""
    env = DualBoosterEnv(mean_wind_mps=(3.0, -1.0, 0.0), turbulence_intensity=0.5)
    obs, info = env.reset(seed=77)
    coord = DualBoosterCoordinator(env)
    done = False
    while not done:
        act = coord(obs, info)
        obs, _r, term, trunc, info = env.step(act)
        done = bool(term or trunc)
    assert info["outcome_a"] == "landed"
    assert info["outcome_b"] == "landed"
    assert info["min_separation_m"] > MIN_SAFE_SEPARATION_M

    r1 = run_dual_booster_mission(DualBoosterConfig(seed=31))
    r2 = run_dual_booster_mission(DualBoosterConfig(seed=31))
    assert r1["summary"] == r2["summary"]
    assert len(r1["samples"]) == len(r2["samples"])
