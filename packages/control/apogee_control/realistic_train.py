"""Realistic RL training, checkpointing, and benchmark evaluation for APOGEE.

Supports PPO, SAC, and TD3 via Stable-Baselines3 with:
- Observation & reward normalization (`VecNormalize`)
- Residual-over-autopilot or direct continuous policy modes
- Optional Behavioral Cloning (BC) warm-start from `RealisticAutopilot`
- Curriculum & domain randomization (wind, gusts, initial pose, propellant load)
- Live progress callback & cancellation for the interactive HTTP studio server
- Self-contained checkpoints (`model.zip`, `vecnormalize.pkl`, `manifest.json`, `metrics.jsonl`)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import pickle
import threading
import time
import zipfile
from collections import deque
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from uuid import uuid4

import gymnasium as gym
import numpy as np
import stable_baselines3 as sb3
import torch
from apogee_guidance import GFOLDGuidance
from stable_baselines3 import PPO, SAC, TD3
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.noise import NormalActionNoise
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

import apogee.envs  # noqa: F401 - register APOGEE environments
from apogee_control.realistic_controller import (
    ACTION_DIM,
    OBS_DIM,
    AutopilotGains,
    RealisticAutopilot,
    load_realistic_config,
    tilt_angle_rad,
)

REALISTIC_ENV_ID = "Apogee/RealisticRocketLanding-v1"
SUPPORTED_ALGORITHMS = ("ppo", "sac", "td3")
SUPPORTED_MODES = ("residual", "direct")
BUNDLED_RL_MODEL_RELPATH = Path("models") / "rl_landing_ppo"


def _repo_root() -> Path:
    here = Path(__file__).resolve()
    for parent in here.parents:
        if (parent / "configs" / "realistic.json").exists():
            return parent
    return here.parents[3]


def find_bundled_checkpoint(repo_root: str | Path | None = None) -> Path | None:
    """Return the bundled verified RL checkpoint directory if present and valid."""
    root = _repo_root() if repo_root is None else Path(repo_root)
    candidate = root / BUNDLED_RL_MODEL_RELPATH
    if (candidate / "manifest.json").exists() and (candidate / "model.zip").exists():
        return candidate
    return None


def _file_sha256(path: Path) -> str:
    return hashlib.file_digest(path.open("rb"), "sha256").hexdigest()


def _recompress_zip_deflated(path: Path) -> None:
    """Recompress an SB3 zip archive with ZIP_DEFLATED level 9 for compact storage."""
    tmp = path.with_suffix(".zip.tmp")
    with (
        zipfile.ZipFile(path, "r") as zin,
        zipfile.ZipFile(
            tmp, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9
        ) as zout,
    ):
        for info in zin.infolist():
            zout.writestr(info.filename, zin.read(info.filename))
    tmp.replace(path)


def _divisor(total: int, limit: int) -> int:
    """Choose a clean rollout/batch divisor for PPO without overrunning budget."""
    cap = min(limit, max(2, total))
    for size in range(cap, 1, -1):
        if total % size == 0:
            return size
    return cap


@dataclass
class RealisticTrainConfig:
    """Configuration for realistic RL training on Apogee/RealisticRocketLanding-v1."""

    algorithm: str = "ppo"
    total_timesteps: int = 40_000
    seed: int = 42
    device: str = "cpu"
    mode: str = "residual"
    residual_scale: float = 0.30
    bc_warmstart_episodes: int = 0
    bc_epochs: int = 10
    bc_learning_rate: float = 1e-3
    dagger_rounds: int = 0
    dagger_episodes_per_round: int = 12
    bc_init_log_std: float = -2.4
    expert_policy: str = "autopilot"
    ppo_clip_range: float = 0.2
    ppo_target_kl: float | None = None
    ent_coef: float = 0.002
    curriculum: bool = True
    domain_randomization: bool = True
    obs_noise_scale: float = 0.0
    droneship_prob: float = 0.0
    planet: str = "earth"
    gravity_mps2: float | None = None
    material_preset: str = "al_li_2195"
    wind_speed_mps: float = 4.0
    turbulence: float = 0.25
    learning_rate: float = 3e-4
    net_arch: list[int] = field(default_factory=lambda: [128, 128])
    eval_episodes: int = 12
    env_id: str = REALISTIC_ENV_ID

    def __post_init__(self) -> None:
        self.algorithm = str(self.algorithm).lower()
        if self.algorithm not in SUPPORTED_ALGORITHMS:
            raise ValueError(
                f"algorithm must be one of {SUPPORTED_ALGORITHMS}, got {self.algorithm!r}"
            )
        self.mode = str(self.mode).lower()
        if self.mode not in SUPPORTED_MODES:
            raise ValueError(
                f"mode must be one of {SUPPORTED_MODES}, got {self.mode!r}"
            )
        if not isinstance(self.total_timesteps, int) or self.total_timesteps < 64:
            raise ValueError("total_timesteps must be an integer >= 64")
        if not (0.0 < float(self.residual_scale) <= 1.0):
            raise ValueError("residual_scale must lie in (0, 1]")
        if self.bc_warmstart_episodes < 0:
            raise ValueError("bc_warmstart_episodes must be >= 0")

    @classmethod
    def from_preset(
        cls,
        preset: dict[str, Any] | None = None,
        **overrides: Any,
    ) -> RealisticTrainConfig:
        """Merge defaults from configs/realistic.json with optional preset & overrides."""
        base = load_realistic_config()
        tr = dict(base.get("training", {}))
        env_d = dict(base.get("environment_defaults", {}))
        merged: dict[str, Any] = {
            "algorithm": tr.get("algorithm", "ppo"),
            "total_timesteps": int(tr.get("total_timesteps", 40_000)),
            "seed": int(tr.get("seed", 42)),
            "device": str(tr.get("device", "cpu")),
            "mode": str(tr.get("mode", "residual")),
            "residual_scale": float(tr.get("residual_scale", 0.30)),
            "bc_warmstart_episodes": int(tr.get("bc_warmstart_episodes", 0)),
            "bc_epochs": int(tr.get("bc_epochs", 10)),
            "curriculum": bool(tr.get("curriculum", True)),
            "domain_randomization": bool(tr.get("domain_randomization", True)),
            "obs_noise_scale": float(tr.get("obs_noise_scale", 0.0)),
            "droneship_prob": float(tr.get("droneship_prob", 0.0)),
            "planet": str(env_d.get("planet", "earth")),
            "gravity_mps2": env_d.get("gravity_mps2"),
            "material_preset": str(env_d.get("material_preset", "al_li_2195")),
            "wind_speed_mps": float(env_d.get("wind_speed_mps", 4.0)),
            "turbulence": float(env_d.get("turbulence", 0.25)),
            "learning_rate": float(tr.get("learning_rate", 3e-4)),
            "net_arch": list(tr.get("net_arch", [128, 128])),
            "eval_episodes": int(tr.get("eval_episodes", 12)),
        }
        if isinstance(preset, dict):
            for k, v in preset.items():
                if v is not None and k in merged:
                    merged[k] = v
        for k, v in overrides.items():
            if v is not None and k in merged:
                merged[k] = v
        return cls(**merged)


class DomainRandomizationWrapper(gym.Wrapper):
    """Curriculum & domain randomization wrapper for realistic rocket landing."""

    def __init__(
        self,
        env: gym.Env,
        *,
        planet: str = "earth",
        gravity_mps2: float | None = None,
        material_preset: str = "al_li_2195",
        base_wind_speed_mps: float = 4.0,
        base_turbulence: float = 0.25,
        curriculum: bool = True,
        domain_randomization: bool = True,
        obs_noise_scale: float = 0.0,
        droneship_prob: float = 0.0,
        total_timesteps: int = 40_000,
        seed: int = 42,
    ) -> None:
        super().__init__(env)
        self.planet = planet
        self.gravity_mps2 = gravity_mps2
        self.material_preset = material_preset
        self.base_wind_speed_mps = max(0.0, float(base_wind_speed_mps))
        self.base_turbulence = max(0.0, float(base_turbulence))
        self.curriculum = bool(curriculum)
        self.domain_randomization = bool(domain_randomization)
        self.obs_noise_scale = max(0.0, float(obs_noise_scale))
        self.droneship_prob = min(1.0, max(0.0, float(droneship_prob)))
        self.total_timesteps = max(1, int(total_timesteps))
        self._rng = np.random.default_rng(seed)
        self._steps = 0
        self._episode_noise_active = False
        self.last_clean_obs: np.ndarray | None = None

    def _apply_obs_jitter(self, obs: np.ndarray) -> np.ndarray:
        if self.obs_noise_scale <= 0.0 or not self._episode_noise_active:
            return obs
        arr = np.asarray(obs, dtype=np.float32).copy()
        s = self.obs_noise_scale
        arr[0:3] += self._rng.normal(0.0, 0.12 * s, size=3).astype(np.float32)
        arr[3:6] += self._rng.normal(0.0, 0.08 * s, size=3).astype(np.float32)
        q = arr[6:10].astype(np.float64) + self._rng.normal(0.0, 0.008 * s, size=4)
        qn = float(np.linalg.norm(q))
        if qn > 1e-8:
            arr[6:10] = (q / qn).astype(np.float32)
        arr[10:13] += self._rng.normal(0.0, 0.015 * s, size=3).astype(np.float32)
        arr[15:18] += self._rng.normal(0.0, 0.35 * s, size=3).astype(np.float32)
        arr[21] = np.float32(
            max(0.0, float(arr[21]) + float(self._rng.normal(0.0, 0.10 * s)))
        )
        return arr

    def _difficulty(self) -> float:
        if not self.curriculum:
            return 1.0
        progress = min(1.0, self._steps / max(1, 0.75 * self.total_timesteps))
        return 0.35 + 0.65 * progress

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        if seed is not None:
            self._rng = np.random.default_rng(seed)
        opts: dict[str, Any] = dict(options or {})
        if self.domain_randomization and not opts:
            d = self._difficulty()
            wind_mag = float(
                self._rng.uniform(0.0, max(1.0, self.base_wind_speed_mps * (0.5 + d)))
            )
            wind_az = float(self._rng.uniform(0.0, 2.0 * math.pi))
            wind_vec = [
                wind_mag * math.cos(wind_az),
                wind_mag * math.sin(wind_az),
                0.0,
            ]
            turb = float(
                self._rng.uniform(0.0, max(0.05, self.base_turbulence * (0.5 + d)))
            )
            xy_span = 2.0 + 7.0 * d
            alt_lo = 36.0
            alt_hi = 48.0 + 18.0 * d
            vx_span = 0.6 + 1.8 * d
            tilt_rad = math.radians(2.0 + 6.0 * d)
            opts = {
                "planet": self.planet,
                "material_preset": self.material_preset,
                "propellant_fraction": float(self._rng.uniform(0.60, 0.95)),
                "mean_wind_mps": wind_vec,
                "turbulence_intensity": turb,
                "position": [
                    float(self._rng.uniform(-xy_span, xy_span)),
                    float(self._rng.uniform(-xy_span, xy_span)),
                    float(self._rng.uniform(alt_lo, alt_hi)),
                ],
                "velocity": [
                    float(self._rng.uniform(-vx_span, vx_span)),
                    float(self._rng.uniform(-vx_span, vx_span)),
                    float(self._rng.uniform(-7.0 - 3.0 * d, -3.0)),
                ],
                "attitude": [
                    float(self._rng.uniform(-tilt_rad, tilt_rad)),
                    float(self._rng.uniform(-tilt_rad, tilt_rad)),
                    float(self._rng.uniform(-0.3, 0.3)),
                ],
            }
            if (
                self.droneship_prob > 0.0
                and float(self._rng.random()) < self.droneship_prob
            ):
                opts["pad_mode"] = "droneship"
            if self.gravity_mps2 is not None:
                opts["gravity_mps2"] = float(self.gravity_mps2)
        self._episode_noise_active = (
            self.obs_noise_scale > 0.0 and float(self._rng.random()) < 0.65
        )
        try:
            obs, info = self.env.reset(seed=seed, options=opts or None)
        except (TypeError, ValueError):
            # Fallback if custom test env uses minimal reset signature.
            obs, info = self.env.reset(seed=seed)
        self.last_clean_obs = np.asarray(obs, dtype=np.float32)
        return self._apply_obs_jitter(obs), info

    def step(
        self, action: np.ndarray
    ) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        self._steps += 1
        obs, reward, terminated, truncated, info = self.env.step(action)
        self.last_clean_obs = np.asarray(obs, dtype=np.float32)
        return self._apply_obs_jitter(obs), reward, terminated, truncated, info


class ResidualAutopilotWrapper(gym.Wrapper):
    """Add bounded RL residual action on top of the physics-aware autopilot."""

    def __init__(
        self,
        env: gym.Env,
        *,
        residual_scale: float = 0.30,
        gains: AutopilotGains | None = None,
    ) -> None:
        super().__init__(env)
        self.residual_scale = float(residual_scale)
        self.gains = gains
        self.autopilot = RealisticAutopilot.from_env(env, gains=gains)
        self._last_obs: np.ndarray | None = None
        self._last_info: dict[str, Any] | None = None

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        obs, info = self.env.reset(seed=seed, options=options)
        self.autopilot = RealisticAutopilot.from_env(self.env, gains=self.gains)
        self.autopilot.reset()
        self._last_obs = np.asarray(obs, dtype=np.float32)
        self._last_info = info
        return obs, info

    def step(
        self, action: np.ndarray
    ) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        rl_act = np.clip(np.asarray(action, dtype=np.float32), -1.0, 1.0)
        if self._last_obs is not None:
            base_act = self.autopilot(self._last_obs, info=self._last_info)
        else:
            base_act = np.zeros(ACTION_DIM, dtype=np.float32)
        combined = np.clip(base_act + self.residual_scale * rl_act, -1.0, 1.0).astype(
            np.float32
        )
        obs, reward, terminated, truncated, info = self.env.step(combined)
        self._last_obs = np.asarray(obs, dtype=np.float32)
        self._last_info = info
        return obs, float(reward), terminated, truncated, info


class RealisticTrainingCallback(BaseCallback):
    """Collect rolling reward/landing metrics, write JSONL, and notify live callers."""

    def __init__(
        self,
        *,
        total_timesteps: int,
        metrics_path: Path | None = None,
        on_progress: Callable[[dict[str, Any]], None] | None = None,
        cancel_event: threading.Event | None = None,
        report_every: int = 512,
    ) -> None:
        super().__init__(verbose=0)
        self.total_timesteps = int(total_timesteps)
        self.metrics_path = metrics_path
        self.on_progress = on_progress
        self.cancel_event = cancel_event
        self.report_every = max(64, int(report_every))

        self._ep_returns: deque[float] = deque(maxlen=40)
        self._ep_landed: deque[float] = deque(maxlen=40)
        self._running_return = 0.0
        self.episodes = 0
        self.history: list[dict[str, Any]] = []
        self._last_report_step = 0
        self._start_time = time.perf_counter()

    def _emit_snapshot(self) -> None:
        mean_rew = (
            float(np.mean(self._ep_returns))
            if self._ep_returns
            else float(self._running_return)
        )
        landing_rate = float(np.mean(self._ep_landed)) if self._ep_landed else 0.0
        snap = {
            "step": int(self.num_timesteps),
            "total_timesteps": self.total_timesteps,
            "reward": round(mean_rew, 4),
            "landing_rate": round(landing_rate, 4),
            "episodes": self.episodes,
            "elapsed_s": round(time.perf_counter() - self._start_time, 3),
        }
        self.history.append(snap)
        if self.metrics_path is not None:
            with self.metrics_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(snap, allow_nan=False) + "\n")
        if self.on_progress is not None:
            self.on_progress(snap)

    def _on_step(self) -> bool:
        if self.cancel_event is not None and self.cancel_event.is_set():
            return False
        rewards = self.locals.get("rewards")
        dones = self.locals.get("dones")
        infos = self.locals.get("infos")
        if rewards is not None and len(rewards) > 0:
            self._running_return += float(rewards[0])
        if dones is not None and len(dones) > 0 and bool(dones[0]):
            self.episodes += 1
            self._ep_returns.append(self._running_return)
            outcome = infos[0].get("outcome") if infos else None
            self._ep_landed.append(1.0 if outcome == "landed" else 0.0)
            self._running_return = 0.0
            self._emit_snapshot()
            self._last_report_step = int(self.num_timesteps)
        elif int(self.num_timesteps) - self._last_report_step >= self.report_every:
            self._emit_snapshot()
            self._last_report_step = int(self.num_timesteps)
        return True

    def _on_training_end(self) -> None:
        if not self.history or self.history[-1]["step"] != int(self.num_timesteps):
            self._emit_snapshot()


def _make_expert(raw_env: Any, expert_policy: str, episode_idx: int) -> Any:
    choice = expert_policy.lower()
    if choice == "gfold" or (choice == "mixed" and episode_idx % 2 == 1):
        ctrl = GFOLDGuidance.from_env(raw_env)
    else:
        ctrl = RealisticAutopilot.from_env(raw_env)
    ctrl.reset()
    return ctrl


def _bc_warmstart(
    model: sb3.common.base_class.BaseAlgorithm,
    vec_env: VecNormalize,
    *,
    episodes: int,
    epochs: int,
    learning_rate: float,
    seed: int,
    dagger_rounds: int = 0,
    dagger_episodes_per_round: int = 12,
    init_log_std: float = -2.4,
    expert_policy: str = "autopilot",
    gamma: float = 0.99,
) -> dict[str, Any]:
    """Warm-start an SB3 continuous actor (and PPO critic) via BC + optional DAgger."""
    raw_obs_list: list[np.ndarray] = []
    act_list: list[np.ndarray] = []
    ret_list: list[float] = []
    raw_env = vec_env.venv.envs[0]

    def _collect_episode(ep_idx: int, *, use_student: bool) -> None:
        obs_raw, info = raw_env.reset(seed=seed + 10_000 + ep_idx)
        expert = _make_expert(raw_env, expert_policy, ep_idx)
        ep_obs: list[np.ndarray] = []
        ep_act: list[np.ndarray] = []
        ep_rew: list[float] = []
        for _ in range(1200):
            clean_obs = getattr(raw_env, "last_clean_obs", None)
            expert_obs = obs_raw if clean_obs is None else clean_obs
            expert_act = expert(expert_obs, info=info)
            ep_obs.append(np.asarray(obs_raw, dtype=np.float32))
            ep_act.append(np.asarray(expert_act, dtype=np.float32))
            if not use_student:
                vec_env.obs_rms.update(np.asarray(obs_raw, dtype=np.float64)[None, :])
                step_act = expert_act
            else:
                obs_n = vec_env.normalize_obs(np.asarray(obs_raw, dtype=np.float32))
                pred_act, _ = model.predict(obs_n, deterministic=True)
                step_act = np.clip(np.asarray(pred_act, dtype=np.float32), -1.0, 1.0)
            obs_raw, rew, terminated, truncated, info = raw_env.step(step_act)
            ep_rew.append(float(rew))
            if terminated or truncated:
                break

        # Compute discounted Monte-Carlo returns for PPO critic warm-start.
        g = 0.0
        ep_returns = [0.0] * len(ep_rew)
        for t in range(len(ep_rew) - 1, -1, -1):
            g = ep_rew[t] + gamma * g
            ep_returns[t] = g
        raw_obs_list.extend(ep_obs)
        act_list.extend(ep_act)
        ret_list.extend(ep_returns)

    for ep in range(episodes):
        _collect_episode(ep, use_student=False)

    if not raw_obs_list:
        return {"samples": 0, "final_mse": None, "dagger_rounds": 0}

    policy = model.policy
    if hasattr(policy, "actor"):
        params = list(policy.actor.parameters())
    else:
        params = list(policy.parameters())

    rng = np.random.default_rng(seed)

    def _fit_supervised(n_epochs: int, lr: float) -> tuple[float, float | None]:
        obs_normed = np.asarray(
            [vec_env.normalize_obs(o) for o in raw_obs_list], dtype=np.float32
        )
        x = torch.as_tensor(obs_normed, device=model.device)
        y = torch.as_tensor(np.asarray(act_list, dtype=np.float32), device=model.device)
        v_target = torch.as_tensor(
            np.asarray(ret_list, dtype=np.float32), device=model.device
        ).unsqueeze(-1)

        optimizer = torch.optim.Adam(params, lr=lr)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=max(1, n_epochs), eta_min=lr * 0.15
        )
        batch_size = min(256, len(raw_obs_list))
        final_actor_loss = 0.0
        final_critic_loss: float | None = None

        policy.set_training_mode(True)
        for _ in range(max(1, n_epochs)):
            idx = rng.permutation(len(raw_obs_list))
            for start in range(0, len(raw_obs_list), batch_size):
                batch = idx[start : start + batch_size]
                xb = x[batch]
                yb = y[batch]
                if isinstance(model, PPO):
                    dist = policy.get_distribution(xb)
                    pred = torch.clamp(dist.distribution.mean, -1.0, 1.0)
                    actor_loss = torch.nn.functional.smooth_l1_loss(pred, yb, beta=0.1)
                    v_pred = policy.predict_values(xb)
                    # Normalize return scale roughly to prevent critic gradients from dominating actor
                    v_scale = max(10.0, float(v_target.std().item()))
                    critic_loss = torch.nn.functional.mse_loss(
                        v_pred / v_scale, v_target[batch] / v_scale
                    )
                    loss = actor_loss + 0.15 * critic_loss
                    final_critic_loss = float(critic_loss.item())
                elif isinstance(model, SAC):
                    mean_actions, _, _ = policy.actor.get_action_dist_params(xb)
                    pred = torch.tanh(mean_actions)
                    actor_loss = torch.nn.functional.mse_loss(pred, yb)
                    loss = actor_loss
                else:
                    pred = policy.actor(xb)
                    actor_loss = torch.nn.functional.mse_loss(pred, yb)
                    loss = actor_loss
                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                optimizer.step()
                final_actor_loss = float(actor_loss.item())
            scheduler.step()
        policy.set_training_mode(False)
        return final_actor_loss, final_critic_loss

    final_loss, critic_loss = _fit_supervised(epochs, learning_rate)

    # Optional DAgger rounds eliminate covariate shift on continuous 3D rocket landing.
    ep_counter = episodes
    for rnd in range(max(0, int(dagger_rounds))):
        for _ in range(max(1, int(dagger_episodes_per_round))):
            _collect_episode(ep_counter, use_student=True)
            ep_counter += 1
        final_loss, critic_loss = _fit_supervised(
            max(8, epochs // 2), learning_rate * (0.7 ** (rnd + 1))
        )

    # Tighten initial Gaussian exploration std for PPO so fine-tuning refines safely.
    if isinstance(model, PPO) and hasattr(policy, "log_std"):
        with torch.no_grad():
            policy.log_std.fill_(float(init_log_std))

    return {
        "samples": len(raw_obs_list),
        "final_mse": round(final_loss, 6),
        "critic_mse": None if critic_loss is None else round(critic_loss, 6),
        "dagger_rounds": int(max(0, dagger_rounds)),
        "expert_policy": expert_policy,
    }


def _build_sb3_model(
    cfg: RealisticTrainConfig,
    vec_env: VecNormalize,
) -> sb3.common.base_class.BaseAlgorithm:
    """Create a CPU-friendly SB3 PPO/SAC/TD3 model."""
    policy_kwargs = {"net_arch": list(cfg.net_arch)}
    if cfg.algorithm == "ppo":
        rollout = _divisor(cfg.total_timesteps, 1024)
        batch = _divisor(rollout, 64)
        return PPO(
            "MlpPolicy",
            vec_env,
            learning_rate=cfg.learning_rate,
            n_steps=rollout,
            batch_size=batch,
            n_epochs=8,
            gamma=0.99,
            gae_lambda=0.95,
            clip_range=cfg.ppo_clip_range,
            target_kl=cfg.ppo_target_kl,
            ent_coef=cfg.ent_coef,
            policy_kwargs=policy_kwargs,
            device=cfg.device,
            seed=cfg.seed,
            verbose=0,
        )
    learning_starts = min(500, max(64, cfg.total_timesteps // 10))
    buffer_size = min(100_000, max(10_000, cfg.total_timesteps * 2))
    batch_size = min(128, learning_starts)
    if cfg.algorithm == "sac":
        return SAC(
            "MlpPolicy",
            vec_env,
            learning_rate=cfg.learning_rate,
            buffer_size=buffer_size,
            learning_starts=learning_starts,
            batch_size=batch_size,
            tau=0.005,
            gamma=0.99,
            policy_kwargs=policy_kwargs,
            device=cfg.device,
            seed=cfg.seed,
            verbose=0,
        )
    action_noise = NormalActionNoise(
        mean=np.zeros(ACTION_DIM, dtype=np.float32),
        sigma=0.12 * np.ones(ACTION_DIM, dtype=np.float32),
    )
    return TD3(
        "MlpPolicy",
        vec_env,
        learning_rate=cfg.learning_rate,
        buffer_size=buffer_size,
        learning_starts=learning_starts,
        batch_size=batch_size,
        action_noise=action_noise,
        tau=0.005,
        gamma=0.99,
        policy_kwargs=policy_kwargs,
        device=cfg.device,
        seed=cfg.seed,
        verbose=0,
    )


def _default_env_factory(cfg: RealisticTrainConfig) -> Callable[[], gym.Env]:
    def _make() -> gym.Env:
        kwargs: dict[str, Any] = {
            "planet": cfg.planet,
            "material_preset": cfg.material_preset,
        }
        if cfg.gravity_mps2 is not None:
            kwargs["gravity_mps2"] = float(cfg.gravity_mps2)
        try:
            return gym.make(cfg.env_id, **kwargs)
        except TypeError:
            return gym.make(cfg.env_id)

    return _make


def train_realistic(
    config: RealisticTrainConfig | None = None,
    *,
    output: str | Path = "runs/realistic",
    exact_dir: bool = False,
    env_factory: Callable[[], gym.Env] | None = None,
    on_progress: Callable[[dict[str, Any]], None] | None = None,
    cancel_event: threading.Event | None = None,
) -> Path:
    """Train a realistic rocket landing RL policy and return its checkpoint directory."""
    cfg = config if config is not None else RealisticTrainConfig.from_preset()
    make_base = env_factory if env_factory is not None else _default_env_factory(cfg)

    if exact_dir:
        run_dir = Path(output)
        run_id = run_dir.name
    else:
        run_id = f"realistic-{cfg.algorithm}-{cfg.mode}-{cfg.seed}-{uuid4().hex[:8]}"
        run_dir = Path(output) / run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    metrics_path = run_dir / "metrics.jsonl"
    config_path = run_dir / "config.json"
    config_path.write_text(
        json.dumps(asdict(cfg), indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )

    prev_threads = torch.get_num_threads()
    torch.set_num_threads(1)

    def _make_wrapped() -> gym.Env:
        env = make_base()
        env = DomainRandomizationWrapper(
            env,
            planet=cfg.planet,
            gravity_mps2=cfg.gravity_mps2,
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
        if cfg.mode == "residual":
            env = ResidualAutopilotWrapper(
                env,
                residual_scale=cfg.residual_scale,
            )
        return env

    vec_env: VecNormalize | None = None
    try:
        dummy = DummyVecEnv([_make_wrapped])
        vec_env = VecNormalize(
            dummy,
            norm_obs=True,
            norm_reward=True,
            clip_obs=10.0,
            clip_reward=10.0,
        )
        model = _build_sb3_model(cfg, vec_env)

        bc_stats = None
        if cfg.mode == "direct" and cfg.bc_warmstart_episodes > 0:
            bc_stats = _bc_warmstart(
                model,
                vec_env,
                episodes=cfg.bc_warmstart_episodes,
                epochs=cfg.bc_epochs,
                learning_rate=cfg.bc_learning_rate,
                seed=cfg.seed,
                dagger_rounds=cfg.dagger_rounds,
                dagger_episodes_per_round=cfg.dagger_episodes_per_round,
                init_log_std=cfg.bc_init_log_std,
                expert_policy=cfg.expert_policy,
            )

        callback = RealisticTrainingCallback(
            total_timesteps=cfg.total_timesteps,
            metrics_path=metrics_path,
            on_progress=on_progress,
            cancel_event=cancel_event,
            report_every=max(256, cfg.total_timesteps // 25),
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
            "algorithm": cfg.algorithm,
            "mode": cfg.mode,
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


class RealisticPolicy:
    """Loaded self-contained RL policy with VecNormalize stats and optional residual autopilot."""

    def __init__(
        self,
        *,
        run_dir: Path,
        model: sb3.common.base_class.BaseAlgorithm,
        manifest: dict[str, Any],
        obs_mean: np.ndarray,
        obs_var: np.ndarray,
        obs_eps: float = 1e-8,
        clip_obs: float = 10.0,
    ) -> None:
        self.run_dir = Path(run_dir)
        self.model = model
        self.manifest = manifest
        self.mode = str(manifest.get("mode", "residual"))
        self.residual_scale = float(manifest.get("residual_scale", 0.30))
        self.obs_mean = np.asarray(obs_mean, dtype=np.float64)
        self.obs_var = np.asarray(obs_var, dtype=np.float64)
        self.obs_eps = float(obs_eps)
        self.clip_obs = float(clip_obs)
        self._autopilot: RealisticAutopilot | None = (
            RealisticAutopilot() if self.mode == "residual" else None
        )

    def reset(self, env: Any | None = None) -> None:
        """Reset internal autopilot state (if residual mode) between episodes."""
        if self.mode == "residual":
            if env is not None:
                self._autopilot = RealisticAutopilot.from_env(env)
            elif self._autopilot is None:
                self._autopilot = RealisticAutopilot()
            self._autopilot.reset()

    def normalize_obs(self, obs: np.ndarray) -> np.ndarray:
        arr = np.asarray(obs, dtype=np.float64)
        normed = (arr - self.obs_mean) / np.sqrt(self.obs_var + self.obs_eps)
        return np.clip(normed, -self.clip_obs, self.clip_obs).astype(np.float32)

    def __call__(
        self,
        obs: np.ndarray,
        info: dict[str, Any] | None = None,
        *,
        deterministic: bool = True,
    ) -> np.ndarray:
        obs_arr = np.asarray(obs, dtype=np.float32)
        obs_norm = self.normalize_obs(obs_arr)
        rl_action, _ = self.model.predict(obs_norm, deterministic=deterministic)
        rl_action = np.clip(np.asarray(rl_action, dtype=np.float32), -1.0, 1.0)
        if self.mode == "residual":
            if self._autopilot is None:
                self._autopilot = RealisticAutopilot()
            base_action = self._autopilot(obs_arr, info=info)
            return np.clip(
                base_action + self.residual_scale * rl_action, -1.0, 1.0
            ).astype(np.float32)
        return rl_action


def load_realistic_policy(run_dir: str | Path) -> RealisticPolicy:
    """Load and verify a saved realistic RL checkpoint for CPU inference."""
    run = Path(run_dir)
    manifest_path = run / "manifest.json"
    if not manifest_path.exists():
        raise ValueError(f"missing manifest.json in {run}")
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest.get("schema_version") != 2:
            raise ValueError("unsupported checkpoint schema_version")
        files = manifest["files"]
        model_path = run / files["model"]["name"]
        vecnorm_path = run / files["vecnormalize"]["name"]
        if _file_sha256(model_path) != files["model"]["sha256"]:
            raise ValueError("model.zip sha256 mismatch")
        if _file_sha256(vecnorm_path) != files["vecnormalize"]["sha256"]:
            raise ValueError("vecnormalize.pkl sha256 mismatch")

        alg = str(manifest["algorithm"]).lower()
        cls = {"ppo": PPO, "sac": SAC, "td3": TD3}[alg]
        model = cls.load(model_path, device="cpu")
        if model.observation_space.shape != (OBS_DIM,) or model.action_space.shape != (
            ACTION_DIM,
        ):
            raise ValueError("checkpoint observation/action space mismatch")

        with vecnorm_path.open("rb") as fh:
            vecnorm = pickle.load(fh)
        obs_rms = vecnorm.obs_rms
        return RealisticPolicy(
            run_dir=run,
            model=model,
            manifest=manifest,
            obs_mean=obs_rms.mean,
            obs_var=obs_rms.var,
            obs_eps=getattr(vecnorm, "epsilon", 1e-8),
            clip_obs=getattr(vecnorm, "clip_obs", 10.0),
        )
    except Exception as exc:
        raise ValueError(f"cannot load realistic policy from {run}: {exc}") from exc


def list_realistic_checkpoints(
    root: str | Path = "runs/realistic",
    *,
    include_bundled: bool = False,
    repo_root: str | Path | None = None,
) -> list[dict[str, Any]]:
    """Discover valid realistic RL checkpoints under ``root`` (and optionally bundled models)."""
    base = Path(root)
    found: list[dict[str, Any]] = []
    seen_paths: set[str] = set()

    def _add_manifest(manifest_path: Path, *, bundled: bool = False) -> None:
        try:
            resolved = str(manifest_path.parent.resolve())
            if resolved in seen_paths:
                return
            data = json.loads(manifest_path.read_text(encoding="utf-8"))
            if data.get("schema_version") != 2:
                return
            seen_paths.add(resolved)
            found.append(
                {
                    "run_id": data.get("run_id", manifest_path.parent.name),
                    "path": str(manifest_path.parent),
                    "algorithm": data.get("algorithm"),
                    "mode": data.get("mode"),
                    "total_timesteps": data.get("total_timesteps"),
                    "mean_reward": data.get("mean_reward"),
                    "landing_rate": data.get("landing_rate"),
                    "created_utc": data.get("created_utc"),
                    "bundled": bundled,
                }
            )
        except (OSError, json.JSONDecodeError, KeyError):
            return

    if base.exists():
        for manifest_path in sorted(base.glob("*/manifest.json"), reverse=True):
            _add_manifest(manifest_path, bundled=False)

    if include_bundled:
        bundled_dir = find_bundled_checkpoint(repo_root)
        if bundled_dir is not None:
            _add_manifest(bundled_dir / "manifest.json", bundled=True)

    return found


def evaluate_policy_on_env(
    env_factory: Callable[[], gym.Env],
    policy_fn: Callable[[np.ndarray, dict[str, Any] | None], np.ndarray] | None,
    *,
    policy_reset: Callable[[Any], None] | None = None,
    seeds: list[int] | tuple[int, ...] = tuple(range(100, 112)),
    wind_speed_mps: float = 4.5,
    turbulence: float = 0.25,
    planet: str = "earth",
    material_preset: str = "al_li_2195",
    max_steps: int = 2500,
) -> dict[str, Any]:
    """Evaluate a policy across deterministic windy/perturbed seeds."""
    episodes: list[dict[str, Any]] = []
    env = env_factory()
    try:
        for seed in seeds:
            rng = np.random.default_rng(seed)
            az = float(rng.uniform(0.0, 2.0 * math.pi))
            w_mag = float(rng.uniform(0.3 * wind_speed_mps, 1.3 * wind_speed_mps))
            tilt = math.radians(float(rng.uniform(-6.0, 6.0)))
            tilt_y = math.radians(float(rng.uniform(-6.0, 6.0)))
            opts = {
                "planet": planet,
                "material_preset": material_preset,
                "propellant_fraction": float(rng.uniform(0.70, 0.92)),
                "mean_wind_mps": [w_mag * math.cos(az), w_mag * math.sin(az), 0.0],
                "turbulence_intensity": float(turbulence),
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
                "attitude": [tilt, tilt_y, 0.0],
            }
            try:
                obs, info = env.reset(seed=int(seed), options=opts)
            except (TypeError, ValueError):
                obs, info = env.reset(seed=int(seed))
            if policy_reset is not None:
                policy_reset(env)
            if policy_fn is None:
                env.action_space.seed(int(seed) + 50_000)

            total_reward = 0.0
            outcome = "timeout"
            steps = 0
            for steps in range(1, max_steps + 1):
                action = (
                    env.action_space.sample()
                    if policy_fn is None
                    else policy_fn(obs, info)
                )
                obs, reward, terminated, truncated, info = env.step(action)
                total_reward += float(reward)
                if terminated or truncated:
                    outcome = str(
                        info.get("outcome") or ("timeout" if truncated else "crashed")
                    )
                    break

            pos_xy = [float(obs[0]), float(obs[1])]
            landing_err = float(math.hypot(pos_xy[0], pos_xy[1]))
            td_vz = float(abs(obs[5]))
            td_vxy = float(math.hypot(float(obs[3]), float(obs[4])))
            td_tilt_deg = float(math.degrees(tilt_angle_rad(obs[6:10])))
            fuel_rem = float(obs[13])
            episodes.append(
                {
                    "seed": int(seed),
                    "outcome": outcome,
                    "reward": round(total_reward, 3),
                    "steps": steps,
                    "duration_s": round(float(info.get("time", steps * 0.02)), 3),
                    "landing_error_m": round(landing_err, 3),
                    "touchdown_xy_m": [round(pos_xy[0], 3), round(pos_xy[1], 3)],
                    "touchdown_vz_mps": round(td_vz, 3),
                    "touchdown_vxy_mps": round(td_vxy, 3),
                    "touchdown_tilt_deg": round(td_tilt_deg, 2),
                    "fuel_remaining_frac": round(fuel_rem, 4),
                }
            )
    finally:
        env.close()

    n = max(1, len(episodes))
    landed = sum(1 for e in episodes if e["outcome"] == "landed")
    crashed = sum(1 for e in episodes if e["outcome"] == "crashed")
    timeouts = sum(1 for e in episodes if e["outcome"] == "timeout")
    return {
        "episodes_count": len(episodes),
        "landing_rate": round(landed / n, 4),
        "crash_rate": round(crashed / n, 4),
        "timeout_rate": round(timeouts / n, 4),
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
        "episodes": episodes,
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Train a realistic APOGEE RL policy.")
    parser.add_argument("--algorithm", choices=SUPPORTED_ALGORITHMS, default="ppo")
    parser.add_argument("--mode", choices=SUPPORTED_MODES, default="residual")
    parser.add_argument("--steps", type=int, default=40_000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--planet", default="earth")
    parser.add_argument("--material", default="al_li_2195")
    parser.add_argument("--wind", type=float, default=4.0)
    parser.add_argument("--turbulence", type=float, default=0.25)
    parser.add_argument("--residual-scale", type=float, default=0.30)
    parser.add_argument("--bc-episodes", type=int, default=0)
    parser.add_argument("--output", type=Path, default=Path("runs/realistic"))
    args = parser.parse_args(argv)

    cfg = RealisticTrainConfig.from_preset(
        algorithm=args.algorithm,
        mode=args.mode,
        total_timesteps=args.steps,
        seed=args.seed,
        planet=args.planet,
        material_preset=args.material,
        wind_speed_mps=args.wind,
        turbulence=args.turbulence,
        residual_scale=args.residual_scale,
        bc_warmstart_episodes=args.bc_episodes,
    )
    run_dir = train_realistic(cfg, output=args.output)
    print(run_dir)


if __name__ == "__main__":
    main()
