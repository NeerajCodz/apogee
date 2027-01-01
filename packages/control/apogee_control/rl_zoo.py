"""Multi-Algorithm RL Zoo (PPO, SAC, TD3) loader, trainer, and OOD benchmark suite.

Manages APOGEE's bundled pure-neural direct continuous landing policies:
- `rl_ppo` (`models/rl_landing_ppo/`)
- `rl_sac` (`models/rl_landing_sac/`)
- `rl_td3` (`models/rl_landing_td3/`)

Provides:
- `load_zoo_policy(name)` supporting `"rl"`, `"rl_ppo"`, `"rl_sac"`, `"rl_td3"`
- `list_zoo_checkpoints()` returning verified metadata and byte sizes
- `train_zoo_offpolicy(...)` for BC + DAgger + critic-warmed off-policy SAC/TD3 training
- `run_rl_zoo_benchmark(...)` generating `models/rl_zoo_benchmark.json` across
  PPO, SAC, TD3, G-FOLD, MPC, and Autopilot plus Wind/Tilt/Gravity OOD stress curves
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import os
import time
from collections.abc import Callable
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import gymnasium as gym
import numpy as np
import stable_baselines3 as sb3
import torch
from apogee_guidance import AdaptiveMPCController, GFOLDGuidance
from stable_baselines3 import SAC, TD3
from stable_baselines3.common.noise import NormalActionNoise
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

import apogee.envs  # noqa: F401 - register APOGEE environments
from apogee_control.realistic_controller import (
    ACTION_DIM,
    OBS_DIM,
    RealisticAutopilot,
    tilt_angle_rad,
)
from apogee_control.realistic_train import (
    REALISTIC_ENV_ID,
    DomainRandomizationWrapper,
    RealisticPolicy,
    RealisticTrainConfig,
    RealisticTrainingCallback,
    _file_sha256,
    _recompress_zip_deflated,
    _repo_root,
    load_realistic_policy,
)

ZOO_MODEL_SUBDIRS: dict[str, Path] = {
    "rl_ppo": Path("models") / "rl_landing_ppo",
    "rl_sac": Path("models") / "rl_landing_sac",
    "rl_td3": Path("models") / "rl_landing_td3",
}

ZOO_POLICY_ALIASES: dict[str, str] = {
    "rl": "rl_ppo",
    "ppo": "rl_ppo",
    "rl_ppo": "rl_ppo",
    "sac": "rl_sac",
    "rl_sac": "rl_sac",
    "td3": "rl_td3",
    "rl_td3": "rl_td3",
}

ZOO_BENCHMARK_RELPATH = Path("models") / "rl_zoo_benchmark.json"


def canonical_zoo_name(name: str) -> str:
    """Normalize policy alias (`rl`, `ppo`, `rl_ppo`, `rl_sac`, `rl_td3`) to canonical key."""
    key = str(name).strip().lower()
    if key not in ZOO_POLICY_ALIASES:
        raise ValueError(
            f"unknown RL Zoo policy {name!r}; expected one of ('rl', 'rl_ppo', 'rl_sac', 'rl_td3')"
        )
    return ZOO_POLICY_ALIASES[key]


def is_zoo_policy(name: str) -> bool:
    """Return True if `name` names a bundled RL Zoo policy (`rl`, `rl_ppo`, `rl_sac`, `rl_td3`)."""
    return str(name).strip().lower() in ("rl", "rl_ppo", "rl_sac", "rl_td3")


def find_zoo_checkpoint(
    name: str = "rl_ppo",
    repo_root: str | Path | None = None,
) -> Path | None:
    """Locate a bundled RL Zoo checkpoint directory if present and valid."""
    canonical = canonical_zoo_name(name)
    root = _repo_root() if repo_root is None else Path(repo_root)
    candidate = root / ZOO_MODEL_SUBDIRS[canonical]
    if (candidate / "manifest.json").exists() and (candidate / "model.zip").exists():
        return candidate
    return None


def load_zoo_policy(
    name: str = "rl_ppo",
    *,
    repo_root: str | Path | None = None,
) -> RealisticPolicy:
    """Load and SHA-256 verify a bundled RL Zoo policy (`rl`/`rl_ppo`, `rl_sac`, `rl_td3`)."""
    canonical = canonical_zoo_name(name)
    ckpt_dir = find_zoo_checkpoint(canonical, repo_root=repo_root)
    if ckpt_dir is None:
        raise ValueError(
            f"bundled RL Zoo checkpoint for {canonical!r} not found under {ZOO_MODEL_SUBDIRS[canonical]}"
        )
    return load_realistic_policy(ckpt_dir)


def list_zoo_checkpoints(
    repo_root: str | Path | None = None,
) -> list[dict[str, Any]]:
    """Return metadata for all installed bundled RL Zoo checkpoints."""
    root = _repo_root() if repo_root is None else Path(repo_root)
    items: list[dict[str, Any]] = []
    for key, rel_dir in ZOO_MODEL_SUBDIRS.items():
        ckpt_dir = root / rel_dir
        manifest_path = ckpt_dir / "manifest.json"
        if not manifest_path.exists() or not (ckpt_dir / "model.zip").exists():
            items.append(
                {
                    "policy": key,
                    "algorithm": key.replace("rl_", ""),
                    "installed": False,
                    "path": str(ckpt_dir),
                }
            )
            continue
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        cfg_path = ckpt_dir / "config.json"
        net_arch = [64, 64]
        if cfg_path.exists():
            try:
                cfg_data = json.loads(cfg_path.read_text(encoding="utf-8"))
                net_arch = list(cfg_data.get("net_arch", [64, 64]))
            except (OSError, json.JSONDecodeError):
                pass
        model_bytes = (ckpt_dir / "model.zip").stat().st_size
        total_bytes = sum(
            p.stat().st_size
            for p in ckpt_dir.iterdir()
            if p.is_file() and p.name != "benchmark.json"
        )
        items.append(
            {
                "policy": key,
                "run_id": manifest.get("run_id", ckpt_dir.name),
                "algorithm": str(
                    manifest.get("algorithm", key.replace("rl_", ""))
                ).lower(),
                "mode": manifest.get("mode", "direct"),
                "pure_neural": manifest.get("mode") == "direct",
                "installed": True,
                "path": str(ckpt_dir),
                "rel_path": str(rel_dir).replace("\\", "/"),
                "net_arch": net_arch,
                "model_bytes": int(model_bytes),
                "checkpoint_bytes": int(total_bytes),
                "total_timesteps": int(manifest.get("total_timesteps", 0)),
                "mean_reward": float(manifest.get("mean_reward", 0.0)),
                "landing_rate": float(manifest.get("landing_rate", 0.0)),
                "created_utc": manifest.get("created_utc"),
            }
        )
    return items


_POLICY_LABELS: dict[str, str] = {
    "rl_ppo": "RL PPO (Direct MLP)",
    "rl_sac": "RL SAC (Direct MLP)",
    "rl_td3": "RL TD3 (Direct MLP)",
    "gfold": "G-FOLD Optimal",
    "mpc": "Adaptive MPC",
    "autopilot": "Physics Autopilot",
}


def _build_frontend_zoo_views(
    scenarios: dict[str, Any],
    ood_stress: dict[str, Any],
    checkpoints: list[dict[str, Any]],
    policy_names: list[str],
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Build UI-friendly `policies_summary` and `ood_sweeps` directly from measured data."""
    ckpt_by_pol = {c["policy"]: c for c in checkpoints}
    policies_summary: dict[str, Any] = {}
    for pol in policy_names:
        w5 = scenarios.get("windy_5000", {}).get("results", {}).get(pol, {})
        hw = scenarios.get("hard_windy_6000", {}).get("results", {}).get(pol, {})
        ek = scenarios.get("ekf_noisy_6000", {}).get("results", {}).get(pol, {})
        ds = scenarios.get("droneship_6000", {}).get("results", {}).get(pol, {})
        ckpt_meta = ckpt_by_pol.get(pol)
        size_kb = (
            round(ckpt_meta["checkpoint_bytes"] / 1024.0, 1)
            if ckpt_meta and ckpt_meta.get("installed")
            else 0
        )
        policies_summary[pol] = {
            "label": _POLICY_LABELS.get(pol, pol.upper()),
            "size_kb": size_kb,
            "windy_rate": float(w5.get("landing_rate", 0.0)),
            "hard_windy_rate": float(hw.get("landing_rate", 0.0)),
            "ekf_noisy_rate": float(ek.get("landing_rate", 0.0)),
            "droneship_rate": float(ds.get("landing_rate", 0.0)),
            "mean_err_m": float(w5.get("mean_landing_error_m", 0.0)),
        }

    def _pct_curve(entries: list[dict[str, Any]]) -> list[float]:
        return [round(float(e.get("landing_rate", 0.0)) * 100.0, 1) for e in entries]

    wind_levels = ood_stress.get("wind_levels_mps", [0.0, 4.0, 8.0, 12.0, 16.0])
    tilt_levels = ood_stress.get("tilt_levels_deg", [0.0, 10.0, 20.0, 30.0])
    planet_labels = {
        "earth": "Earth (9.81)",
        "mars": "Mars (3.72)",
        "moon": "Moon (1.62)",
    }
    planets = ood_stress.get("planets", ["earth", "mars", "moon"])

    ood_sweeps = {
        "wind": {
            "x_labels": [f"{int(w)} m/s" for w in wind_levels],
            "curves": {
                pol: _pct_curve(ood_stress.get("wind_sweep", {}).get(pol, []))
                for pol in policy_names
            },
        },
        "tilt": {
            "x_labels": [f"{int(d)}°" for d in tilt_levels],
            "curves": {
                pol: _pct_curve(ood_stress.get("tilt_sweep", {}).get(pol, []))
                for pol in policy_names
            },
        },
        "gravity": {
            "x_labels": [planet_labels.get(p, p.title()) for p in planets],
            "curves": {
                pol: _pct_curve(ood_stress.get("gravity_transfer", {}).get(pol, []))
                for pol in policy_names
            },
        },
    }
    return policies_summary, ood_sweeps


def load_zoo_benchmark(repo_root: str | Path | None = None) -> dict[str, Any]:
    """Load `models/rl_zoo_benchmark.json` alongside live installed checkpoint metadata."""
    root = _repo_root() if repo_root is None else Path(repo_root)
    bench_path = root / ZOO_BENCHMARK_RELPATH
    checkpoints = list_zoo_checkpoints(root)
    if bench_path.exists():
        data = json.loads(bench_path.read_text(encoding="utf-8"))
        data["checkpoints"] = checkpoints
        raw_pols = data.get("policies", [])
        pol_names = (
            list(raw_pols.keys()) if isinstance(raw_pols, dict) else list(raw_pols)
        )
        policies_summary, ood_sweeps = _build_frontend_zoo_views(
            data.get("scenarios", {}),
            data.get("ood_stress", {}),
            checkpoints,
            pol_names,
        )
        data["policy_names"] = pol_names
        data["policies"] = policies_summary
        data["ood_sweeps"] = ood_sweeps
        data["source"] = "measured_mujoco_zoo"
        return data
    return {
        "schema_version": 4,
        "available": False,
        "checkpoints": checkpoints,
        "policies": {},
        "scenarios": {},
        "ood_stress": {},
        "ood_sweeps": {},
    }


def _collect_shared_expert_demos(
    *,
    episodes: int = 36,
    wind_speed_mps: float = 8.0,
    turbulence: float = 0.45,
    obs_noise_scale: float = 0.18,
    droneship_prob: float = 0.15,
    seed: int = 42,
) -> tuple[
    list[np.ndarray],
    list[np.ndarray],
    list[tuple[np.ndarray, np.ndarray, float, np.ndarray, bool]],
]:
    """Collect domain-randomized expert trajectories once for reuse across zoo algorithms."""
    env = DomainRandomizationWrapper(
        gym.make(
            REALISTIC_ENV_ID,
            planet="earth",
            material_preset="al_li_2195",
            max_seconds=45.0,
        ),
        planet="earth",
        material_preset="al_li_2195",
        base_wind_speed_mps=wind_speed_mps,
        base_turbulence=turbulence,
        curriculum=True,
        domain_randomization=True,
        obs_noise_scale=obs_noise_scale,
        droneship_prob=droneship_prob,
        total_timesteps=max(1, episodes * 700),
        seed=seed,
    )
    obs_list: list[np.ndarray] = []
    act_list: list[np.ndarray] = []
    transitions: list[tuple[np.ndarray, np.ndarray, float, np.ndarray, bool]] = []
    try:
        for ep in range(episodes):
            obs_raw, info = env.reset(seed=seed + 20_000 + ep)
            expert = RealisticAutopilot.from_env(env)
            expert.reset()
            record = ep >= episodes // 3
            for _ in range(1200):
                clean_obs = getattr(env, "last_clean_obs", None)
                expert_obs = obs_raw if clean_obs is None else clean_obs
                expert_act = expert(expert_obs, info=info)
                obs_arr = np.asarray(obs_raw, dtype=np.float32)
                act_arr = np.asarray(expert_act, dtype=np.float32)
                obs_list.append(obs_arr)
                act_list.append(act_arr)
                next_obs, rew, terminated, truncated, info = env.step(act_arr)
                if record:
                    transitions.append(
                        (
                            obs_arr,
                            act_arr,
                            float(rew),
                            np.asarray(next_obs, dtype=np.float32),
                            bool(terminated or truncated),
                        )
                    )
                obs_raw = next_obs
                if terminated or truncated:
                    break
    finally:
        env.close()
    return obs_list, act_list, transitions


def _offpolicy_bc_dagger_and_critic_warmup(
    model: SAC | TD3,
    vec_env: VecNormalize,
    *,
    bc_episodes: int = 36,
    bc_epochs: int = 40,
    bc_learning_rate: float = 3.5e-3,
    dagger_rounds: int = 2,
    dagger_episodes_per_round: int = 14,
    critic_warmup_steps: int = 250,
    seed: int = 42,
    shared_demos: tuple[
        list[np.ndarray],
        list[np.ndarray],
        list[tuple[np.ndarray, np.ndarray, float, np.ndarray, bool]],
    ]
    | None = None,
) -> dict[str, Any]:
    """Warm-start SAC/TD3 actor via terminal-weighted BC+DAgger, seed replay buffer, and warm-up twin critics."""
    raw_obs_list: list[np.ndarray] = []
    act_list: list[np.ndarray] = []
    transitions: list[tuple[np.ndarray, np.ndarray, float, np.ndarray, bool]] = []
    raw_env = vec_env.venv.envs[0]
    policy = model.policy

    def _fast_student_action(obs_arr: np.ndarray) -> np.ndarray:
        obs_n = vec_env.normalize_obs(obs_arr)
        with torch.no_grad():
            t = torch.as_tensor(
                obs_n, dtype=torch.float32, device=model.device
            ).unsqueeze(0)
            if isinstance(model, SAC):
                mean_a, _, _ = policy.actor.get_action_dist_params(t)
                a = torch.tanh(mean_a)[0].cpu().numpy()
            else:
                a = policy.actor(t)[0].cpu().numpy()
        return np.clip(a.astype(np.float32), -1.0, 1.0)

    def _collect_episode(
        ep_idx: int, *, use_student: bool, record_transitions: bool
    ) -> None:
        obs_raw, info = raw_env.reset(seed=seed + 25_000 + ep_idx)
        expert = RealisticAutopilot.from_env(raw_env)
        expert.reset()
        for _ in range(1200):
            clean_obs = getattr(raw_env, "last_clean_obs", None)
            expert_obs = obs_raw if clean_obs is None else clean_obs
            expert_act = expert(expert_obs, info=info)
            obs_arr = np.asarray(obs_raw, dtype=np.float32)
            raw_obs_list.append(obs_arr)
            act_list.append(np.asarray(expert_act, dtype=np.float32))
            if not use_student:
                vec_env.obs_rms.update(obs_arr.astype(np.float64)[None, :])
                step_act = expert_act
            else:
                step_act = _fast_student_action(obs_arr)
            next_obs, rew, terminated, truncated, info = raw_env.step(step_act)
            if record_transitions:
                transitions.append(
                    (
                        obs_arr,
                        np.asarray(step_act, dtype=np.float32),
                        float(rew),
                        np.asarray(next_obs, dtype=np.float32),
                        bool(terminated or truncated),
                    )
                )
            obs_raw = next_obs
            if terminated or truncated:
                break

    if shared_demos is not None:
        s_obs, s_act, s_trans = shared_demos
        raw_obs_list.extend(s_obs)
        act_list.extend(s_act)
        transitions.extend(s_trans)
        obs_mat_init = np.asarray(s_obs, dtype=np.float64)
        vec_env.obs_rms.update(obs_mat_init)
    else:
        for ep in range(bc_episodes):
            _collect_episode(
                ep, use_student=False, record_transitions=(ep >= bc_episodes // 3)
            )

    if isinstance(model, SAC):
        # Train only latent_pi + mu during BC; set log_std explicitly afterwards so
        # std regularization never competes with deterministic control accuracy.
        actor_params = list(policy.actor.latent_pi.parameters()) + list(
            policy.actor.mu.parameters()
        )
    else:
        actor_params = list(policy.actor.parameters())
    rng = np.random.default_rng(seed)

    def _fit_actor(n_epochs: int, lr: float) -> float:
        obs_mat = np.asarray(raw_obs_list, dtype=np.float32)
        obs_normed = vec_env.normalize_obs(obs_mat).astype(np.float32)
        # Upweight terminal flare & MECO touchdown transitions so Tanh/ReLU actors trigger crisp cutoff
        alt_agl = obs_mat[:, 21]
        y_np = np.asarray(act_list, dtype=np.float32)
        is_meco = y_np[:, 0] <= -0.95
        weights = np.where(
            is_meco,
            8.0,
            np.where(alt_agl < 3.0, 4.0, np.where(alt_agl < 8.0, 2.0, 1.0)),
        ).astype(np.float32)
        x = torch.as_tensor(obs_normed, device=model.device)
        y = torch.as_tensor(y_np, device=model.device)
        w_t = torch.as_tensor(weights, device=model.device).unsqueeze(-1)
        meco_t = torch.as_tensor(is_meco, device=model.device)
        optimizer = torch.optim.Adam(actor_params, lr=lr)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=max(1, n_epochs), eta_min=lr * 0.10
        )
        batch_size = min(512, len(raw_obs_list))
        final_loss = 0.0
        policy.set_training_mode(True)
        for _ in range(max(1, n_epochs)):
            idx = rng.permutation(len(raw_obs_list))
            for start in range(0, len(raw_obs_list), batch_size):
                batch = idx[start : start + batch_size]
                xb = x[batch]
                yb = torch.clamp(y[batch], -0.999, 0.999)
                wb = w_t[batch]
                mb = meco_t[batch]
                if isinstance(model, SAC):
                    mean_actions, _, _ = policy.actor.get_action_dist_params(xb)
                    pred = torch.tanh(mean_actions)
                    # Margin loss pushes pre-tanh throttle <= -3.0 (tanh <= -0.995) on MECO samples
                    meco_margin = (
                        torch.mean(torch.relu(mean_actions[mb, 0] + 3.0) ** 2)
                        if bool(mb.any())
                        else torch.tensor(0.0, device=model.device)
                    )
                else:
                    pred = policy.actor(xb)
                    meco_margin = torch.tensor(0.0, device=model.device)
                per_elem = torch.nn.functional.smooth_l1_loss(
                    pred, yb, beta=0.06, reduction="none"
                )
                loss = torch.mean(per_elem * wb) + 0.25 * meco_margin
                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(actor_params, 1.0)
                optimizer.step()
                final_loss = float(torch.mean((pred - yb) ** 2).item())
            scheduler.step()
        policy.set_training_mode(False)
        return final_loss

    final_loss = _fit_actor(bc_epochs, bc_learning_rate)

    ep_counter = bc_episodes
    for rnd in range(max(0, dagger_rounds)):
        for _ in range(max(1, dagger_episodes_per_round)):
            _collect_episode(
                ep_counter,
                use_student=True,
                record_transitions=(rnd == dagger_rounds - 1),
            )
            ep_counter += 1
        final_loss = _fit_actor(
            max(18, bc_epochs // 2),
            bc_learning_rate * (0.60 ** (rnd + 1)),
        )

    # Tighten SAC exploration std around the learned control manifold before off-policy fine-tuning
    if isinstance(model, SAC):
        with torch.no_grad():
            policy.actor.log_std.weight.mul_(0.05)
            policy.actor.log_std.bias.fill_(-3.2)

    # Seed the off-policy replay buffer with raw (unnormalized) rewards matching norm_reward=False
    for obs_raw, act, rew, next_obs_raw, done in transitions:
        obs_n = vec_env.normalize_obs(obs_raw)[None, :]
        next_obs_n = vec_env.normalize_obs(next_obs_raw)[None, :]
        model.replay_buffer.add(
            obs_n,
            next_obs_n,
            act[None, :],
            np.array([rew], dtype=np.float32),
            np.array([float(done)], dtype=np.float32),
            [{}],
        )

    # Warm up twin Q-critics on replay buffer with actor frozen
    critic_loss_val = 0.0
    if model.replay_buffer.size() >= model.batch_size and critic_warmup_steps > 0:
        critic_opt = torch.optim.Adam(policy.critic.parameters(), lr=3e-4)
        gamma = float(model.gamma)
        tau = float(model.tau)
        policy.set_training_mode(True)
        for _ in range(critic_warmup_steps):
            replay = model.replay_buffer.sample(model.batch_size)
            with torch.no_grad():
                if isinstance(model, SAC):
                    next_actions, next_log_prob = policy.actor.action_log_prob(
                        replay.next_observations
                    )
                    next_q = torch.cat(
                        policy.critic_target(replay.next_observations, next_actions),
                        dim=1,
                    )
                    next_q, _ = torch.min(next_q, dim=1, keepdim=True)
                    next_q = next_q - 0.0005 * next_log_prob.reshape(-1, 1)
                else:
                    next_actions = policy.actor_target(replay.next_observations)
                    next_q = torch.cat(
                        policy.critic_target(replay.next_observations, next_actions),
                        dim=1,
                    )
                    next_q, _ = torch.min(next_q, dim=1, keepdim=True)
                target_q = replay.rewards + (1.0 - replay.dones) * gamma * next_q

            current_qs = policy.critic(replay.observations, replay.actions)
            c_loss = sum(
                torch.nn.functional.mse_loss(q_val, target_q) for q_val in current_qs
            )
            critic_opt.zero_grad()
            c_loss.backward()
            torch.nn.utils.clip_grad_norm_(policy.critic.parameters(), 1.0)
            critic_opt.step()
            critic_loss_val = float(c_loss.item())

            with torch.no_grad():
                for p, tp in zip(
                    policy.critic.parameters(),
                    policy.critic_target.parameters(),
                    strict=True,
                ):
                    tp.data.mul_(1.0 - tau).add_(p.data, alpha=tau)
        if isinstance(model, TD3):
            policy.actor_target.load_state_dict(policy.actor.state_dict())
        policy.set_training_mode(False)

    return {
        "samples": len(raw_obs_list),
        "replay_seeded": int(model.replay_buffer.size()),
        "final_mse": round(final_loss, 6),
        "critic_warmup_mse": round(critic_loss_val, 6),
        "dagger_rounds": int(dagger_rounds),
        "expert_policy": "autopilot",
    }


def train_zoo_offpolicy(
    algorithm: str,
    output_dir: str | Path,
    *,
    total_timesteps: int = 4096,
    seed: int = 42,
    bc_episodes: int = 36,
    bc_epochs: int = 40,
    dagger_rounds: int = 2,
    dagger_episodes_per_round: int = 14,
    critic_warmup_steps: int = 250,
    learning_rate: float = 2.5e-6,
    wind_speed_mps: float = 8.0,
    turbulence: float = 0.45,
    obs_noise_scale: float = 0.18,
    droneship_prob: float = 0.15,
    shared_demos: tuple[
        list[np.ndarray],
        list[np.ndarray],
        list[tuple[np.ndarray, np.ndarray, float, np.ndarray, bool]],
    ]
    | None = None,
) -> Path:
    """Train a compact pure-neural direct SAC or TD3 policy and save a verified checkpoint."""
    alg = str(algorithm).strip().lower()
    if alg not in ("sac", "td3"):
        raise ValueError(f"algorithm must be 'sac' or 'td3', got {algorithm!r}")

    run_dir = Path(output_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    run_id = run_dir.name

    cfg = RealisticTrainConfig(
        algorithm=alg,
        total_timesteps=int(total_timesteps),
        seed=int(seed),
        device="cpu",
        mode="direct",
        residual_scale=0.3,
        bc_warmstart_episodes=int(bc_episodes),
        bc_epochs=int(bc_epochs),
        bc_learning_rate=3.5e-3,
        dagger_rounds=int(dagger_rounds),
        dagger_episodes_per_round=int(dagger_episodes_per_round),
        curriculum=True,
        domain_randomization=True,
        obs_noise_scale=float(obs_noise_scale),
        droneship_prob=float(droneship_prob),
        planet="earth",
        material_preset="al_li_2195",
        wind_speed_mps=float(wind_speed_mps),
        turbulence=float(turbulence),
        learning_rate=float(learning_rate),
        net_arch=[64, 64],
    )

    config_path = run_dir / "config.json"
    metrics_path = run_dir / "metrics.jsonl"
    if metrics_path.exists():
        metrics_path.unlink()
    config_path.write_text(
        json.dumps(asdict(cfg), indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )

    prev_threads = torch.get_num_threads()
    torch.set_num_threads(1)

    def _make_wrapped() -> gym.Env:
        env = gym.make(
            REALISTIC_ENV_ID,
            planet=cfg.planet,
            material_preset=cfg.material_preset,
            max_seconds=45.0,
        )
        return DomainRandomizationWrapper(
            env,
            planet=cfg.planet,
            material_preset=cfg.material_preset,
            base_wind_speed_mps=cfg.wind_speed_mps,
            base_turbulence=cfg.turbulence,
            curriculum=cfg.curriculum,
            domain_randomization=cfg.domain_randomization,
            obs_noise_scale=cfg.obs_noise_scale,
            droneship_prob=cfg.droneship_prob,
            total_timesteps=cfg.total_timesteps,
            seed=cfg.seed,
        )

    vec_env: VecNormalize | None = None
    try:
        dummy = DummyVecEnv([_make_wrapped])
        vec_env = VecNormalize(
            dummy,
            norm_obs=True,
            norm_reward=False,
            clip_obs=10.0,
            clip_reward=10.0,
        )
        policy_kwargs = {"net_arch": [64, 64]}
        if alg == "sac":
            model: SAC | TD3 = SAC(
                "MlpPolicy",
                vec_env,
                learning_rate=cfg.learning_rate,
                buffer_size=80_000,
                learning_starts=0,
                batch_size=128,
                tau=0.005,
                gamma=0.99,
                train_freq=16,
                gradient_steps=1,
                ent_coef=0.0005,
                policy_kwargs=policy_kwargs,
                device="cpu",
                seed=cfg.seed,
                verbose=0,
            )
        else:
            action_noise = NormalActionNoise(
                mean=np.zeros(ACTION_DIM, dtype=np.float32),
                sigma=0.015 * np.ones(ACTION_DIM, dtype=np.float32),
            )
            model = TD3(
                "MlpPolicy",
                vec_env,
                learning_rate=cfg.learning_rate,
                buffer_size=80_000,
                learning_starts=0,
                batch_size=128,
                tau=0.005,
                gamma=0.99,
                train_freq=16,
                gradient_steps=1,
                policy_delay=4,
                target_policy_noise=0.03,
                target_noise_clip=0.08,
                action_noise=action_noise,
                policy_kwargs=policy_kwargs,
                device="cpu",
                seed=cfg.seed,
                verbose=0,
            )

        bc_stats = _offpolicy_bc_dagger_and_critic_warmup(
            model,
            vec_env,
            bc_episodes=bc_episodes,
            bc_epochs=bc_epochs,
            bc_learning_rate=cfg.bc_learning_rate,
            dagger_rounds=dagger_rounds,
            dagger_episodes_per_round=dagger_episodes_per_round,
            critic_warmup_steps=critic_warmup_steps,
            seed=cfg.seed,
            shared_demos=shared_demos,
        )
        print(
            f"[{alg.upper()}] BC+DAgger+Critic warmup done: {bc_stats}",
            flush=True,
        )

        # Freeze VecNormalize stats during fine-tuning so observation scaling matches BC
        vec_env.training = False
        callback = RealisticTrainingCallback(
            total_timesteps=cfg.total_timesteps,
            metrics_path=metrics_path,
            report_every=max(256, cfg.total_timesteps // 16),
        )
        model.learn(
            total_timesteps=cfg.total_timesteps,
            callback=callback,
            log_interval=None,
            progress_bar=False,
        )

        model_path = run_dir / "model.zip"
        vecnorm_path = run_dir / "vecnormalize.pkl"
        model.save(model_path)
        _recompress_zip_deflated(model_path)
        vec_env.save(str(vecnorm_path))

        last_snap = callback.history[-1] if callback.history else {}
        manifest = {
            "schema_version": 2,
            "run_id": run_id,
            "created_utc": datetime.now(UTC).isoformat(),
            "environment": cfg.env_id,
            "algorithm": alg,
            "mode": "direct",
            "residual_scale": cfg.residual_scale,
            "seed": cfg.seed,
            "total_timesteps": int(model.num_timesteps),
            "target_timesteps": int(cfg.total_timesteps),
            "episodes": callback.episodes,
            "mean_reward": last_snap.get("reward", 0.0),
            "landing_rate": last_snap.get("landing_rate", 0.0),
            "bc_warmstart": bc_stats,
            "sb3_version": sb3.__version__,
            "obs_dim": OBS_DIM,
            "action_dim": ACTION_DIM,
            "files": {
                "model": {
                    "name": model_path.name,
                    "sha256": _file_sha256(model_path),
                },
                "vecnormalize": {
                    "name": vecnorm_path.name,
                    "sha256": _file_sha256(vecnorm_path),
                },
                "config": {
                    "name": config_path.name,
                    "sha256": _file_sha256(config_path),
                },
            },
        }
        tmp = run_dir / "manifest.tmp"
        tmp.write_text(
            json.dumps(manifest, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        tmp.replace(run_dir / "manifest.json")
        return run_dir
    finally:
        if vec_env is not None:
            vec_env.close()
        torch.set_num_threads(prev_threads)


def _eval_controller_batch(
    policy_name: str,
    *,
    seeds: list[int],
    planet: str = "earth",
    material_preset: str = "al_li_2195",
    wind_speed_mps: float = 5.0,
    turbulence: float = 0.30,
    fixed_wind: bool = False,
    fixed_tilt_deg: float | None = None,
    pad_mode: str = "fixed",
    sensor_noise: bool = False,
    use_ekf: bool = False,
    max_seconds: float = 45.0,
    rl_cache: dict[str, RealisticPolicy] | None = None,
    repo_root: Path | None = None,
) -> dict[str, Any]:
    """Run one controller across deterministic seeds and summarize landing metrics."""
    rl_pol: RealisticPolicy | None = None
    if is_zoo_policy(policy_name):
        canonical = canonical_zoo_name(policy_name)
        if rl_cache is not None and canonical in rl_cache:
            rl_pol = rl_cache[canonical]
        else:
            rl_pol = load_zoo_policy(canonical, repo_root=repo_root)
            if rl_cache is not None:
                rl_cache[canonical] = rl_pol

    env = gym.make(
        REALISTIC_ENV_ID,
        planet=planet,
        material_preset=material_preset,
        pad_mode=pad_mode,
        sensor_noise=sensor_noise,
        use_ekf=use_ekf,
        max_seconds=max_seconds,
    )
    episodes: list[dict[str, Any]] = []
    max_steps = round(max_seconds / 0.02) + 20
    try:
        for seed in seeds:
            rng = np.random.default_rng(seed)
            az = float(rng.uniform(0.0, 2.0 * math.pi))
            w_mag = (
                float(wind_speed_mps)
                if fixed_wind
                else float(rng.uniform(0.3 * wind_speed_mps, 1.3 * wind_speed_mps))
            )
            if fixed_tilt_deg is not None:
                tilt_x = math.radians(float(fixed_tilt_deg))
                tilt_y = 0.0
            else:
                tilt_x = math.radians(float(rng.uniform(-6.0, 6.0)))
                tilt_y = math.radians(float(rng.uniform(-6.0, 6.0)))

            opts: dict[str, Any] = {
                "planet": planet,
                "material_preset": material_preset,
                "propellant_fraction": float(rng.uniform(0.72, 0.92)),
                "mean_wind_mps": [w_mag * math.cos(az), w_mag * math.sin(az), 0.0],
                "turbulence_intensity": float(turbulence),
                "pad_mode": pad_mode,
                "sensor_noise": sensor_noise,
                "use_ekf": use_ekf,
                "position": [
                    float(rng.uniform(-7.0, 7.0)),
                    float(rng.uniform(-7.0, 7.0)),
                    float(rng.uniform(42.0, 62.0)),
                ],
                "velocity": [
                    float(rng.uniform(-1.8, 1.8)),
                    float(rng.uniform(-1.8, 1.8)),
                    float(rng.uniform(-8.0, -4.0)),
                ],
                "attitude": [tilt_x, tilt_y, 0.0],
            }
            obs, info = env.reset(seed=int(seed), options=opts)
            if rl_pol is not None:
                rl_pol.reset(env)
                ctrl: Callable[[np.ndarray, dict[str, Any] | None], np.ndarray] = rl_pol
            elif policy_name == "gfold":
                gfold = GFOLDGuidance.from_env(env)
                gfold.reset()
                ctrl = gfold
            elif policy_name == "mpc":
                mpc = AdaptiveMPCController.from_env(env)
                mpc.reset()
                ctrl = mpc
            else:
                ap = RealisticAutopilot.from_env(env)
                ap.reset()
                ctrl = ap

            total_reward = 0.0
            outcome = "timeout"
            for _ in range(max_steps):
                act = ctrl(obs, info=info)
                obs, rew, terminated, truncated, info = env.step(act)
                total_reward += float(rew)
                if terminated or truncated:
                    outcome = str(
                        info.get("outcome") or ("timeout" if truncated else "crashed")
                    )
                    break

            pad_pos = info.get("physics", {}).get("pad_pos_m", [0.0, 0.0, 0.0])
            err_m = float(
                math.hypot(
                    float(obs[0]) - float(pad_pos[0]),
                    float(obs[1]) - float(pad_pos[1]),
                )
            )
            td_vz = float(abs(obs[5]))
            td_tilt = float(math.degrees(tilt_angle_rad(obs[6:10])))
            fuel_rem = float(obs[13])
            episodes.append(
                {
                    "seed": int(seed),
                    "outcome": outcome,
                    "reward": round(total_reward, 3),
                    "landing_error_m": round(err_m, 3),
                    "touchdown_vz_mps": round(td_vz, 3),
                    "touchdown_tilt_deg": round(td_tilt, 2),
                    "fuel_remaining_frac": round(fuel_rem, 4),
                }
            )
    finally:
        env.close()

    n = max(1, len(episodes))
    landed = sum(1 for e in episodes if e["outcome"] == "landed")
    return {
        "episodes_count": len(episodes),
        "landing_rate": round(landed / n, 4),
        "mean_reward": round(float(np.mean([e["reward"] for e in episodes])), 3),
        "mean_landing_error_m": round(
            float(np.mean([e["landing_error_m"] for e in episodes])), 3
        ),
        "mean_touchdown_vz_mps": round(
            float(np.mean([e["touchdown_vz_mps"] for e in episodes])), 3
        ),
        "mean_touchdown_tilt_deg": round(
            float(np.mean([e["touchdown_tilt_deg"] for e in episodes])), 2
        ),
        "mean_fuel_remaining_frac": round(
            float(np.mean([e["fuel_remaining_frac"] for e in episodes])), 4
        ),
    }


def _eval_batch_worker(task: dict[str, Any]) -> tuple[str, str, Any, dict[str, Any]]:
    """Top-level picklable worker for parallel RL Zoo evaluation."""
    torch.set_num_threads(1)
    res = _eval_controller_batch(
        task["policy"],
        seeds=task["seeds"],
        planet=task.get("planet", "earth"),
        material_preset=task.get("material_preset", "al_li_2195"),
        wind_speed_mps=task.get("wind_speed_mps", 5.0),
        turbulence=task.get("turbulence", 0.30),
        fixed_wind=bool(task.get("fixed_wind", False)),
        fixed_tilt_deg=task.get("fixed_tilt_deg"),
        pad_mode=task.get("pad_mode", "fixed"),
        sensor_noise=bool(task.get("sensor_noise", False)),
        use_ekf=bool(task.get("use_ekf", False)),
        max_seconds=float(task.get("max_seconds", 45.0)),
        repo_root=Path(task["repo_root"]),
    )
    return task["group"], task["policy"], task.get("param"), res


def run_rl_zoo_benchmark(
    *,
    repo_root: str | Path | None = None,
    output_path: str | Path | None = None,
    policies: tuple[str, ...] = (
        "rl_ppo",
        "rl_sac",
        "rl_td3",
        "gfold",
        "mpc",
        "autopilot",
    ),
    ood_seeds_per_point: int = 5,
    max_workers: int | None = None,
) -> dict[str, Any]:
    """Run full PPO vs SAC vs TD3 vs G-FOLD vs MPC vs Autopilot + OOD stress benchmark."""
    t0 = time.perf_counter()
    root = _repo_root() if repo_root is None else Path(repo_root)
    workers = (
        max(1, min(6, (os.cpu_count() or 2)))
        if max_workers is None
        else max(1, int(max_workers))
    )

    scenario_defs: dict[str, dict[str, Any]] = {
        "windy_5000": {
            "label": "Windy Held-Out (5000..5019)",
            "seeds": list(range(5000, 5020)),
            "wind_speed_mps": 5.0,
            "turbulence": 0.30,
        },
        "hard_windy_6000": {
            "label": "Unseen Hard Windy (6000..6019)",
            "seeds": list(range(6000, 6020)),
            "wind_speed_mps": 8.0,
            "turbulence": 0.45,
        },
        "ekf_noisy_6000": {
            "label": "EKF Sensor-Noisy (6000..6009)",
            "seeds": list(range(6000, 6010)),
            "wind_speed_mps": 5.5,
            "turbulence": 0.35,
            "sensor_noise": True,
            "use_ekf": True,
        },
        "droneship_6000": {
            "label": "Offshore Droneship ASDS (6000..6009)",
            "seeds": list(range(6000, 6010)),
            "wind_speed_mps": 5.5,
            "turbulence": 0.30,
            "pad_mode": "droneship",
        },
    }

    ood_seeds = list(range(7000, 7000 + int(ood_seeds_per_point)))
    wind_levels = [0.0, 4.0, 8.0, 12.0, 16.0]
    tilt_levels = [0.0, 10.0, 20.0, 30.0]
    gravity_planets = [
        ("earth", 9.80665, 4.0, 0.20),
        ("mars", 3.72076, 4.0, 0.20),
        ("moon", 1.625, 0.0, 0.0),
    ]

    tasks: list[dict[str, Any]] = []
    for sc_key, sc_cfg in scenario_defs.items():
        for pol in policies:
            tasks.append(
                {
                    "group": f"scenario:{sc_key}",
                    "policy": pol,
                    "param": sc_key,
                    "seeds": sc_cfg["seeds"],
                    "wind_speed_mps": sc_cfg.get("wind_speed_mps", 5.0),
                    "turbulence": sc_cfg.get("turbulence", 0.30),
                    "pad_mode": sc_cfg.get("pad_mode", "fixed"),
                    "sensor_noise": bool(sc_cfg.get("sensor_noise", False)),
                    "use_ekf": bool(sc_cfg.get("use_ekf", False)),
                    "repo_root": str(root),
                }
            )
    for w in wind_levels:
        for pol in policies:
            tasks.append(
                {
                    "group": "ood:wind",
                    "policy": pol,
                    "param": w,
                    "seeds": ood_seeds,
                    "wind_speed_mps": w,
                    "turbulence": 0.25 if w > 0 else 0.0,
                    "fixed_wind": True,
                    "repo_root": str(root),
                }
            )
    for deg in tilt_levels:
        for pol in policies:
            tasks.append(
                {
                    "group": "ood:tilt",
                    "policy": pol,
                    "param": deg,
                    "seeds": ood_seeds,
                    "wind_speed_mps": 4.0,
                    "turbulence": 0.20,
                    "fixed_tilt_deg": deg,
                    "repo_root": str(root),
                }
            )
    for planet_key, g_val, w_spd, turb in gravity_planets:
        for pol in policies:
            tasks.append(
                {
                    "group": "ood:gravity",
                    "policy": pol,
                    "param": (planet_key, g_val),
                    "seeds": ood_seeds,
                    "planet": planet_key,
                    "wind_speed_mps": w_spd,
                    "turbulence": turb,
                    "repo_root": str(root),
                }
            )

    results_by_key: dict[tuple[str, str, Any], dict[str, Any]] = {}
    if workers > 1:
        with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as pool:
            for done_count, (grp, pol, param, res) in enumerate(
                pool.map(_eval_batch_worker, tasks), start=1
            ):
                results_by_key[(grp, pol, param)] = res
                if done_count % 12 == 0 or done_count == len(tasks):
                    print(
                        f"[zoo-bench] {done_count}/{len(tasks)} batches complete ({time.perf_counter() - t0:.1f}s)",
                        flush=True,
                    )
    else:
        for t in tasks:
            grp, pol, param, res = _eval_batch_worker(t)
            results_by_key[(grp, pol, param)] = res

    scenarios_out: dict[str, Any] = {}
    for sc_key, sc_cfg in scenario_defs.items():
        scenarios_out[sc_key] = {
            "label": sc_cfg["label"],
            "eval_config": {k: v for k, v in sc_cfg.items() if k != "label"},
            "results": {
                pol: results_by_key[(f"scenario:{sc_key}", pol, sc_key)]
                for pol in policies
            },
        }

    wind_sweep: dict[str, list[dict[str, Any]]] = {p: [] for p in policies}
    for w in wind_levels:
        for pol in policies:
            res = results_by_key[("ood:wind", pol, w)]
            wind_sweep[pol].append(
                {
                    "wind_mps": w,
                    "landing_rate": res["landing_rate"],
                    "mean_landing_error_m": res["mean_landing_error_m"],
                    "mean_fuel_remaining_frac": res["mean_fuel_remaining_frac"],
                }
            )

    tilt_sweep: dict[str, list[dict[str, Any]]] = {p: [] for p in policies}
    for deg in tilt_levels:
        for pol in policies:
            res = results_by_key[("ood:tilt", pol, deg)]
            tilt_sweep[pol].append(
                {
                    "tilt_deg": deg,
                    "landing_rate": res["landing_rate"],
                    "mean_landing_error_m": res["mean_landing_error_m"],
                }
            )

    gravity_transfer: dict[str, list[dict[str, Any]]] = {p: [] for p in policies}
    for planet_key, g_val, _w_spd, _turb in gravity_planets:
        for pol in policies:
            res = results_by_key[("ood:gravity", pol, (planet_key, g_val))]
            gravity_transfer[pol].append(
                {
                    "planet": planet_key,
                    "gravity_mps2": g_val,
                    "landing_rate": res["landing_rate"],
                    "mean_landing_error_m": res["mean_landing_error_m"],
                    "mean_fuel_remaining_frac": res["mean_fuel_remaining_frac"],
                }
            )

    report = {
        "schema_version": 4,
        "generated_utc": datetime.now(UTC).isoformat(),
        "environment": REALISTIC_ENV_ID,
        "benchmark_wall_s": round(time.perf_counter() - t0, 2),
        "policy_names": list(policies),
        "checkpoints": list_zoo_checkpoints(root),
        "scenarios": scenarios_out,
        "ood_stress": {
            "seeds": ood_seeds,
            "wind_levels_mps": wind_levels,
            "wind_sweep": wind_sweep,
            "tilt_levels_deg": tilt_levels,
            "tilt_sweep": tilt_sweep,
            "planets": [p[0] for p in gravity_planets],
            "gravity_transfer": gravity_transfer,
        },
    }
    policies_summary, ood_sweeps = _build_frontend_zoo_views(
        report["scenarios"],
        report["ood_stress"],
        report["checkpoints"],
        list(policies),
    )
    report["policies"] = policies_summary
    report["ood_sweeps"] = ood_sweeps
    report["source"] = "measured_mujoco_zoo"

    dest = (root / ZOO_BENCHMARK_RELPATH) if output_path is None else Path(output_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return report


def update_policy_in_zoo_benchmark(
    policy_name: str,
    *,
    repo_root: str | Path | None = None,
    max_workers: int | None = None,
) -> dict[str, Any]:
    """Re-benchmark a single policy and merge its measured results into `rl_zoo_benchmark.json`."""
    root = _repo_root() if repo_root is None else Path(repo_root)
    bench_path = root / ZOO_BENCHMARK_RELPATH
    existing = json.loads(bench_path.read_text(encoding="utf-8"))
    partial = run_rl_zoo_benchmark(
        repo_root=root,
        output_path=bench_path.with_suffix(".partial.tmp"),
        policies=(policy_name,),
        max_workers=max_workers,
    )
    bench_path.with_suffix(".partial.tmp").unlink(missing_ok=True)

    for sc_key, sc_data in partial["scenarios"].items():
        if sc_key in existing["scenarios"]:
            existing["scenarios"][sc_key]["results"][policy_name] = sc_data["results"][
                policy_name
            ]
    for sweep_key in ("wind_sweep", "tilt_sweep", "gravity_transfer"):
        existing["ood_stress"][sweep_key][policy_name] = partial["ood_stress"][
            sweep_key
        ][policy_name]

    checkpoints = list_zoo_checkpoints(root)
    existing["checkpoints"] = checkpoints
    raw_pols = existing.get("policy_names") or existing.get("policies", [])
    pol_names = list(raw_pols.keys()) if isinstance(raw_pols, dict) else list(raw_pols)
    if policy_name not in pol_names:
        pol_names.append(policy_name)
    policies_summary, ood_sweeps = _build_frontend_zoo_views(
        existing["scenarios"],
        existing["ood_stress"],
        checkpoints,
        pol_names,
    )
    existing["policy_names"] = pol_names
    existing["policies"] = policies_summary
    existing["ood_sweeps"] = ood_sweeps
    existing["source"] = "measured_mujoco_zoo"
    existing["generated_utc"] = datetime.now(UTC).isoformat()

    bench_path.write_text(
        json.dumps(existing, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return existing


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Train APOGEE RL Zoo (SAC/TD3) and generate RL Zoo benchmark."
    )
    parser.add_argument(
        "--train",
        choices=("sac", "td3", "both", "none"),
        default="none",
    )
    parser.add_argument("--benchmark", action="store_true")
    parser.add_argument("--update-policy", default=None)
    parser.add_argument("--steps", type=int, default=8192)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    root = _repo_root()
    shared_demos = None
    if args.train == "both":
        t_demo = time.perf_counter()
        shared_demos = _collect_shared_expert_demos(episodes=36, seed=args.seed)
        print(
            f"Collected {len(shared_demos[0])} shared expert samples in {time.perf_counter() - t_demo:.1f}s",
            flush=True,
        )

    if args.train in ("sac", "both"):
        t0 = time.perf_counter()
        out = train_zoo_offpolicy(
            "sac",
            root / ZOO_MODEL_SUBDIRS["rl_sac"],
            total_timesteps=args.steps,
            seed=args.seed + 101,
            shared_demos=shared_demos,
        )
        print(f"Trained SAC -> {out} in {time.perf_counter() - t0:.1f}s", flush=True)

    if args.train in ("td3", "both"):
        t0 = time.perf_counter()
        out = train_zoo_offpolicy(
            "td3",
            root / ZOO_MODEL_SUBDIRS["rl_td3"],
            total_timesteps=args.steps,
            seed=args.seed + 202,
            shared_demos=shared_demos,
        )
        print(f"Trained TD3 -> {out} in {time.perf_counter() - t0:.1f}s", flush=True)

    if args.update_policy:
        t0 = time.perf_counter()
        report = update_policy_in_zoo_benchmark(args.update_policy, repo_root=root)
        print(
            f"Updated {args.update_policy} in {time.perf_counter() - t0:.1f}s -> {root / ZOO_BENCHMARK_RELPATH}",
            flush=True,
        )
        for sc, sd in report["scenarios"].items():
            r = sd["results"][args.update_policy]
            print(
                f"  {args.update_policy} {sc:18s}: land={r['landing_rate'] * 100:5.1f}% err={r['mean_landing_error_m']:.2f}m vz={r['mean_touchdown_vz_mps']:.2f}",
                flush=True,
            )
    elif args.benchmark:
        report = run_rl_zoo_benchmark(repo_root=root)
        print(
            f"Benchmark complete in {report['benchmark_wall_s']}s -> {root / ZOO_BENCHMARK_RELPATH}"
        )


if __name__ == "__main__":
    main()
