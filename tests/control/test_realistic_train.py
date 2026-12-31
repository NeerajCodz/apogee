"""Integration tests for the realistic RL training pipeline on live MuJoCo env."""

from __future__ import annotations

import json
import threading

import gymnasium as gym
import numpy as np
import pytest

import apogee.envs  # noqa: F401 - register Apogee/RealisticRocketLanding-v1
from apogee.control import ACTION_DIM
from apogee.training.realistic_train import (
    REALISTIC_ENV_ID,
    RealisticTrainConfig,
    evaluate_policy_on_env,
    list_realistic_checkpoints,
    load_realistic_policy,
    train_realistic,
)


def _live_env_factory():
    return gym.make(REALISTIC_ENV_ID, max_seconds=35.0)


def test_ppo_residual_train_checkpoint_load_and_land_live_mujoco(tmp_path):
    snapshots: list[dict] = []
    cfg = RealisticTrainConfig(
        algorithm="ppo",
        mode="residual",
        total_timesteps=256,
        seed=7,
        residual_scale=0.15,
        net_arch=[32, 32],
    )
    run_dir = train_realistic(
        cfg,
        output=tmp_path,
        env_factory=_live_env_factory,
        on_progress=snapshots.append,
    )
    assert (run_dir / "model.zip").exists()
    assert (run_dir / "vecnormalize.pkl").exists()
    assert (run_dir / "manifest.json").exists()
    assert (run_dir / "metrics.jsonl").exists()
    assert len(snapshots) >= 1

    listed = list_realistic_checkpoints(tmp_path)
    assert len(listed) == 1
    assert listed[0]["algorithm"] == "ppo"

    policy = load_realistic_policy(run_dir)
    report = evaluate_policy_on_env(
        _live_env_factory,
        policy,
        policy_reset=policy.reset,
        seeds=[200, 201, 202],
        wind_speed_mps=4.0,
        turbulence=0.2,
    )
    assert report["episodes_count"] == 3
    assert report["landing_rate"] >= 0.66


def test_direct_bc_warmstart_and_sac_training_live_mujoco(tmp_path):
    cfg = RealisticTrainConfig(
        algorithm="sac",
        mode="direct",
        total_timesteps=128,
        seed=11,
        bc_warmstart_episodes=1,
        bc_epochs=2,
        net_arch=[32, 32],
    )
    run_dir = train_realistic(
        cfg,
        output=tmp_path,
        env_factory=_live_env_factory,
    )
    manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["algorithm"] == "sac"
    assert manifest["mode"] == "direct"
    assert manifest["bc_warmstart"]["samples"] > 0

    policy = load_realistic_policy(run_dir)
    with _live_env_factory() as env:
        obs, info = env.reset(seed=1)
        policy.reset(env)
        act = policy(obs, info)
        assert act.shape == (ACTION_DIM,)
        assert np.all(np.isfinite(act))
        assert np.all(np.abs(act) <= 1.0)


def test_checkpoint_integrity_rejects_corrupted_archive(tmp_path):
    cfg = RealisticTrainConfig(
        algorithm="ppo",
        mode="residual",
        total_timesteps=128,
        seed=3,
        net_arch=[16, 16],
    )
    run_dir = train_realistic(cfg, output=tmp_path, env_factory=_live_env_factory)
    (run_dir / "model.zip").write_bytes(b"corrupted")
    with pytest.raises(ValueError, match="sha256"):
        load_realistic_policy(run_dir)


def test_training_supports_early_cancellation(tmp_path):
    cancel = threading.Event()

    def _on_progress(_snap):
        cancel.set()

    cfg = RealisticTrainConfig(
        algorithm="ppo",
        mode="residual",
        total_timesteps=512,
        seed=5,
        net_arch=[16, 16],
    )
    run_dir = train_realistic(
        cfg,
        output=tmp_path,
        env_factory=_live_env_factory,
        on_progress=_on_progress,
        cancel_event=cancel,
    )
    assert (run_dir / "manifest.json").exists()


def test_bundled_rl_checkpoint_loads_and_lands_live_mujoco():
    from pathlib import Path

    from apogee.training.realistic_train import find_bundled_checkpoint

    ckpt_dir = find_bundled_checkpoint()
    assert ckpt_dir is not None, "bundled models/rl_landing_ppo checkpoint missing"
    assert (ckpt_dir / "model.zip").exists()
    assert (ckpt_dir / "vecnormalize.pkl").exists()
    assert (ckpt_dir / "manifest.json").exists()
    assert (ckpt_dir / "benchmark.json").exists()

    total_bytes = sum(p.stat().st_size for p in ckpt_dir.rglob("*") if p.is_file())
    assert total_bytes < 512_000, f"bundled checkpoint too large: {total_bytes} bytes"

    policy = load_realistic_policy(ckpt_dir)
    assert policy.mode == "direct"
    assert policy._autopilot is None

    bench = json.loads((ckpt_dir / "benchmark.json").read_text(encoding="utf-8"))
    assert bench["results"]["rl"]["landing_rate"] >= 0.90
    if "scenarios" in bench and "hard_windy_6000" in bench["scenarios"]:
        assert (
            bench["scenarios"]["hard_windy_6000"]["results"]["rl"]["landing_rate"]
            >= 0.90
        )

    report = evaluate_policy_on_env(
        lambda: gym.make(REALISTIC_ENV_ID, max_seconds=45.0),
        policy,
        policy_reset=policy.reset,
        seeds=[6100, 6101, 6102, 6103, 6104],
        wind_speed_mps=4.5,
        turbulence=0.25,
    )
    assert report["episodes_count"] == 5
    assert report["landing_rate"] >= 0.80
    assert Path(ckpt_dir).name == "rl_landing_ppo"
