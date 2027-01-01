"""Comprehensive physics, hydraulic pin-arrest, and Gym registration tests for Mechazilla catch tower."""

from __future__ import annotations

import math

import gymnasium as gym
import numpy as np
import pytest
from apogee_catch_tower import (
    CATCH_Z_M,
    TOWER_BASE_POS_M,
    TOWER_HEIGHT_M,
    CatchTowerAutopilot,
    CatchTowerConfig,
    CatchTowerEnv,
    run_catch_tower_mission,
)

import apogee.envs  # noqa: F401
from apogee.telemetry.v2 import (
    _pose,
    _validate_environment,
    _validate_physics,
    _validate_vehicle,
)


def test_gym_registration_and_env_contract() -> None:
    """Apogee/CatchTowerLanding-v1 is registered in Gymnasium and exposes valid spaces."""
    env = gym.make("Apogee/CatchTowerLanding-v1")
    try:
        assert isinstance(env.unwrapped, CatchTowerEnv)
        obs, info = env.reset(seed=42)
        assert env.observation_space.contains(obs)
        assert obs.shape == (26,)
        assert info["outcome"] is None
        assert "tower_state" in info
        assert math.isclose(info["tower_state"]["arm_open_rad"], 0.65, abs_tol=1e-4)
        assert info["tower_state"]["clamping"] is False
        assert info["tower_state"]["pin_load_kn"] == 0.0
    finally:
        env.close()


@pytest.mark.parametrize("seed", [42, 7, 19])
def test_mechazilla_autopilot_catches_booster(seed: int) -> None:
    """CatchTowerAutopilot genuinely catches the legless booster at z=16m within pin-load limits."""
    rec = run_catch_tower_mission(
        CatchTowerConfig(wind_speed_mps=4.0, turbulence_intensity=0.8, seed=seed)
    )

    assert rec["schema_version"] == 2
    assert rec["mission_type"] == "catch_tower"
    assert rec["tower"]["base_pos_m"] == list(TOWER_BASE_POS_M)
    assert rec["tower"]["height_m"] == TOWER_HEIGHT_M
    assert rec["tower"]["catch_z_m"] == CATCH_Z_M

    summary = rec["summary"]
    assert summary["outcome"] == "caught"
    assert summary["caught"] is True
    assert 0.0 < summary["peak_pin_load_kn"] <= summary["pin_load_limit_kn"]
    assert abs(summary["final_z_m"] - CATCH_Z_M) < 0.75
    assert summary["catch_error_m"] < 1.0
    assert summary["min_arm_open_rad"] <= 0.12
    assert summary["fuel_remaining_pct"] > 0.0

    _pose(rec["pad"], "$.pad")
    _validate_vehicle(rec["vehicle"], "$.vehicle")
    _validate_environment(rec["environment"], "$.environment")

    samples = rec["samples"]
    assert len(samples) >= 30
    prev_t = -1.0
    saw_open = False
    saw_clamping = False
    for idx, s in enumerate(samples):
        assert s["time_s"] > prev_t
        prev_t = s["time_s"]
        _pose(s["rocket"], f"$.samples[{idx}].rocket")
        _validate_physics(s["physics"], f"$.samples[{idx}].physics")
        assert s["physics"]["leg_deploy"] == 0.0
        ts = s["tower_state"]
        assert set(ts) == {"arm_height_m", "arm_open_rad", "clamping", "pin_load_kn"}
        if ts["arm_open_rad"] > 0.50:
            saw_open = True
        if ts["clamping"]:
            saw_clamping = True
            assert ts["pin_load_kn"] >= 0.0
        if idx < len(samples) - 1:
            assert s["outcome"] is None
        else:
            assert s["outcome"] == "caught"

    assert saw_open
    assert saw_clamping


def test_pin_load_structural_limit_failure() -> None:
    """Excessive pin impact load triggers structural pin failure (outcome == 'crashed')."""
    env = CatchTowerEnv(
        mean_wind_mps=(0.0, 0.0, 0.0),
        turbulence_intensity=0.0,
        pin_load_limit_kn=25.0,
    )
    obs, info = env.reset(
        seed=1,
        options={
            "position": (0.0, 0.0, CATCH_Z_M + 1.0),
            "velocity": (0.0, 0.0, -3.2),
            "attitude": (0.0, 0.0, 0.0),
        },
    )
    assert obs.shape == (26,)
    outcome = None
    for _ in range(30):
        obs, _r, term, trunc, info = env.step(
            np.array([-1.0, 0.0, 0.0, 0.0], dtype=np.float32)
        )
        if term or trunc:
            outcome = info["outcome"]
            break
    assert outcome == "crashed"


def test_tower_mast_collision_and_ground_crash() -> None:
    """Hitting the tower mast at x=-3.8m or missing the chopsticks to the ground crashes."""
    env = CatchTowerEnv(mean_wind_mps=(0.0, 0.0, 0.0), turbulence_intensity=0.0)
    env.reset(
        seed=2,
        options={
            "position": (-3.0, 0.0, 20.0),
            "velocity": (-1.0, 0.0, -1.0),
            "attitude": (0.0, 0.0, 0.0),
        },
    )
    _obs, _r, term, _trunc, info = env.step(
        np.array([-1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    )
    assert term is True
    assert info["outcome"] == "crashed"

    # Free-fall far from tower hits ground and crashes
    env.reset(
        seed=3,
        options={
            "position": (18.0, 0.0, 14.0),
            "velocity": (0.0, 0.0, -8.0),
            "attitude": (0.0, 0.0, 0.0),
        },
    )
    outcome = None
    for _ in range(150):
        _obs, _r, term, trunc, info = env.step(
            np.array([-1.0, 0.0, 0.0, 0.0], dtype=np.float32)
        )
        if term or trunc:
            outcome = info["outcome"]
            break
    assert outcome == "crashed"


def test_catch_tower_autopilot_direct_env_loop_and_determinism() -> None:
    """Direct CatchTowerAutopilot loop catches cleanly and identical seeds are deterministic."""
    env = CatchTowerEnv(mean_wind_mps=(2.5, -1.0, 0.0), turbulence_intensity=0.5)
    obs, info = env.reset(seed=99)
    pilot = CatchTowerAutopilot(env)
    done = False
    while not done:
        act = pilot(obs, info)
        obs, _r, term, trunc, info = env.step(act)
        done = bool(term or trunc)
    assert info["outcome"] == "caught"

    r1 = run_catch_tower_mission(CatchTowerConfig(seed=55))
    r2 = run_catch_tower_mission(CatchTowerConfig(seed=55))
    assert r1["summary"] == r2["summary"]
    assert len(r1["samples"]) == len(r2["samples"])
