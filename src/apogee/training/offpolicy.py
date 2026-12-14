"""Small CPU replay buffers and explicit exploration for comparative smoke runs."""

import numpy as np
from stable_baselines3 import SAC, TD3
from stable_baselines3.common.noise import NormalActionNoise


def off_policy(training):
    """Return the SB3 class and serializable constructor inputs."""
    if training.total_timesteps < 18:
        raise ValueError("use at least 18 steps for warm-up and two gradient updates")
    common = {
        "buffer_size": 50_000,
        "learning_starts": 16,
        "batch_size": 16,
        "train_freq": 1,
        "gradient_steps": 1,
        "tau": 0.005,
        "gamma": 0.99,
        "policy_kwargs": {"net_arch": [64, 64]},
    }
    if training.algorithm == "sac":
        return SAC, {
            **common,
            "learning_rate": 0.0003,
            "ent_coef": "auto",
            "target_entropy": "auto",
        }
    if training.algorithm == "td3":
        return TD3, {
            **common,
            "learning_rate": 0.001,
            "policy_delay": 2,
            "target_policy_noise": 0.2,
            "target_noise_clip": 0.5,
            "action_noise": {"distribution": "normal", "mean": 0.0, "sigma": 0.1},
        }
    raise ValueError("expected SAC or TD3")


def model_kwargs(settings, action_space):
    """Materialize noise after recording its serializable parameters."""
    if "action_noise" not in settings:
        return settings
    noise = settings["action_noise"]
    return {
        **settings,
        "action_noise": NormalActionNoise(
            mean=np.full(action_space.shape, noise["mean"]),
            sigma=np.full(action_space.shape, noise["sigma"]),
        ),
    }
