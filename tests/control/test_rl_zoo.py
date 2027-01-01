"""Tests for the Phase 4 Multi-Algorithm RL Zoo (PPO, SAC, TD3) and OOD benchmark."""

from __future__ import annotations

import gymnasium as gym
import numpy as np
import pytest
from apogee_control.policy_xray import inspect_policy_step
from apogee_control.realistic_controller import ACTION_DIM
from apogee_control.realistic_train import REALISTIC_ENV_ID, evaluate_policy_on_env
from apogee_control.rl_zoo import (
    canonical_zoo_name,
    find_zoo_checkpoint,
    is_zoo_policy,
    list_zoo_checkpoints,
    load_zoo_benchmark,
    load_zoo_policy,
)

import apogee.envs  # noqa: F401 - register Apogee/RealisticRocketLanding-v1


def test_zoo_name_normalization_and_validation():
    assert canonical_zoo_name("rl") == "rl_ppo"
    assert canonical_zoo_name("ppo") == "rl_ppo"
    assert canonical_zoo_name("rl_ppo") == "rl_ppo"
    assert canonical_zoo_name("rl_sac") == "rl_sac"
    assert canonical_zoo_name("sac") == "rl_sac"
    assert canonical_zoo_name("rl_td3") == "rl_td3"
    assert canonical_zoo_name("td3") == "rl_td3"
    assert is_zoo_policy("rl_sac") is True
    assert is_zoo_policy("rl_td3") is True
    assert is_zoo_policy("autopilot") is False

    with pytest.raises(ValueError, match="unknown RL Zoo policy"):
        canonical_zoo_name("dqn")


@pytest.mark.parametrize(
    "policy_key,expected_alg",
    [
        ("rl_ppo", "ppo"),
        ("rl_sac", "sac"),
        ("rl_td3", "td3"),
    ],
)
def test_bundled_zoo_policies_compact_pure_neural_and_land_live_mujoco(
    policy_key: str, expected_alg: str
):
    ckpt_dir = find_zoo_checkpoint(policy_key)
    assert ckpt_dir is not None, f"missing bundled checkpoint for {policy_key}"
    assert (ckpt_dir / "model.zip").exists()
    assert (ckpt_dir / "vecnormalize.pkl").exists()
    assert (ckpt_dir / "manifest.json").exists()

    # Enforce compact < 300 KB bundle budget (excluding optional benchmark.json)
    ckpt_bytes = sum(
        p.stat().st_size
        for p in ckpt_dir.iterdir()
        if p.is_file() and p.name != "benchmark.json"
    )
    assert ckpt_bytes < 300_000, f"{policy_key} checkpoint too large: {ckpt_bytes} B"

    policy = load_zoo_policy(policy_key)
    assert policy.mode == "direct"
    assert policy._autopilot is None
    assert str(policy.manifest["algorithm"]).lower() == expected_alg

    # Verify live X-Ray inspection works on every bundled zoo policy
    with gym.make(REALISTIC_ENV_ID, max_seconds=45.0) as env:
        obs, info = env.reset(seed=6123)
        act = policy(obs, info)
        assert act.shape == (ACTION_DIM,)
        assert np.all(np.isfinite(act))
        assert np.all(np.abs(act) <= 1.0)
        xray = inspect_policy_step(policy, obs)
        assert xray["algorithm"] == expected_alg
        assert xray["layers"]["layer_0"]["l2_norm"] > 0.0
        assert float(np.linalg.norm(xray["jacobian"])) > 0.01

    # Verify real unseen windy MuJoCo landings (>= 80% on 5 unseen seeds)
    report = evaluate_policy_on_env(
        lambda: gym.make(REALISTIC_ENV_ID, max_seconds=45.0),
        policy,
        policy_reset=policy.reset,
        seeds=[6200, 6201, 6202, 6203, 6204],
        wind_speed_mps=5.0,
        turbulence=0.30,
    )
    assert report["episodes_count"] == 5
    assert report["landing_rate"] >= 0.80, (
        f"{policy_key} landing rate too low on unseen windy seeds: {report}"
    )


def test_zoo_metadata_and_benchmark_json():
    ckpts = list_zoo_checkpoints()
    by_pol = {c["policy"]: c for c in ckpts}
    assert set(by_pol.keys()) == {"rl_ppo", "rl_sac", "rl_td3"}
    for key in ("rl_ppo", "rl_sac", "rl_td3"):
        assert by_pol[key]["installed"] is True
        assert by_pol[key]["pure_neural"] is True
        assert by_pol[key]["checkpoint_bytes"] < 300_000

    bench = load_zoo_benchmark()
    assert bench["schema_version"] == 4
    assert set(bench["policies"]) == {
        "rl_ppo",
        "rl_sac",
        "rl_td3",
        "gfold",
        "mpc",
        "autopilot",
    }

    scenarios = bench["scenarios"]
    for sc in ("windy_5000", "hard_windy_6000", "ekf_noisy_6000", "droneship_6000"):
        assert sc in scenarios
        res = scenarios[sc]["results"]
        for pol in ("rl_ppo", "rl_sac", "rl_td3", "gfold", "mpc", "autopilot"):
            assert pol in res
            assert 0.0 <= res[pol]["landing_rate"] <= 1.0

    # Core quality bar on held-out windy benchmark
    assert scenarios["windy_5000"]["results"]["rl_ppo"]["landing_rate"] >= 0.85
    assert scenarios["windy_5000"]["results"]["rl_sac"]["landing_rate"] >= 0.85
    assert scenarios["windy_5000"]["results"]["rl_td3"]["landing_rate"] >= 0.85

    # OOD stress frontier sweeps
    ood = bench["ood_stress"]
    assert ood["wind_levels_mps"] == [0.0, 4.0, 8.0, 12.0, 16.0]
    assert ood["tilt_levels_deg"] == [0.0, 10.0, 20.0, 30.0]
    assert ood["planets"] == ["earth", "mars", "moon"]
    for pol in ("rl_ppo", "rl_sac", "rl_td3"):
        assert len(ood["wind_sweep"][pol]) == 5
        assert len(ood["tilt_sweep"][pol]) == 4
        assert len(ood["gravity_transfer"][pol]) == 3
