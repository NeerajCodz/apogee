"""Neural Policy Interpretability X-Ray for APOGEE SB3 RL landing policies.

Captures real PyTorch hidden-layer activations via forward hooks and computes
the exact autograd input-output Jacobian J_{j,i} = d(a_j) / d(s_i) across all
22 normalized observations and 4 continuous control actions.

Supports PPO, SAC, and TD3 Stable-Baselines3 `MlpPolicy` checkpoints.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch
from stable_baselines3 import PPO, SAC, TD3
from torch import nn

from apogee_control.realistic_controller import ACTION_DIM, OBS_DIM
from apogee_control.realistic_train import RealisticPolicy

OBS_LABELS: tuple[str, ...] = (
    "pos_x",
    "pos_y",
    "pos_z",
    "vel_x",
    "vel_y",
    "vel_z",
    "quat_w",
    "quat_x",
    "quat_y",
    "quat_z",
    "ang_vel_x",
    "ang_vel_y",
    "ang_vel_z",
    "fuel_frac",
    "com_z",
    "wind_x",
    "wind_y",
    "wind_z",
    "gimbal_pitch",
    "gimbal_yaw",
    "dyn_press_kpa",
    "alt_agl",
)

ACTION_LABELS: tuple[str, ...] = (
    "throttle",
    "gimbal_pitch",
    "gimbal_yaw",
    "rcs_roll",
)

PHYSICAL_GROUPS: dict[str, tuple[int, ...]] = {
    "position": (0, 1, 2),
    "velocity": (3, 4, 5),
    "attitude": (6, 7, 8, 9),
    "ang_vel": (10, 11, 12),
    "fuel_com": (13, 14),
    "wind": (15, 16, 17),
    "gimbal_q_agl": (18, 19, 20, 21),
}

_ACTIVATION_TYPES = (
    nn.ReLU,
    nn.Tanh,
    nn.ELU,
    nn.GELU,
    nn.LeakyReLU,
    nn.SiLU,
    nn.Sigmoid,
)


def _find_hidden_activation_modules(
    model: PPO | SAC | TD3 | Any,
) -> tuple[list[nn.Module], str]:
    """Return ordered hidden activation modules and activation name for PPO/SAC/TD3."""
    policy = model.policy
    modules: list[nn.Module] = []
    act_name = "Unknown"

    if isinstance(model, PPO):
        seq = policy.mlp_extractor.policy_net
        for mod in seq:
            if isinstance(mod, _ACTIVATION_TYPES):
                modules.append(mod)
                act_name = type(mod).__name__
        if not modules:
            for mod in seq:
                if isinstance(mod, nn.Linear):
                    modules.append(mod)
    elif isinstance(model, SAC):
        seq = policy.actor.latent_pi
        for mod in seq:
            if isinstance(mod, _ACTIVATION_TYPES):
                modules.append(mod)
                act_name = type(mod).__name__
        if not modules:
            for mod in seq:
                if isinstance(mod, nn.Linear):
                    modules.append(mod)
    elif isinstance(model, TD3):
        seq = list(policy.actor.mu)
        # TD3 actor.mu ends with [Linear(h, 4), Tanh()]; exclude the final output layer & Tanh.
        linear_indices = [i for i, m in enumerate(seq) if isinstance(m, nn.Linear)]
        last_linear_idx = linear_indices[-1] if linear_indices else len(seq)
        for mod in seq[:last_linear_idx]:
            if isinstance(mod, _ACTIVATION_TYPES):
                modules.append(mod)
                act_name = type(mod).__name__
        if not modules:
            for mod in seq[:last_linear_idx]:
                if isinstance(mod, nn.Linear):
                    modules.append(mod)
    else:
        raise TypeError(f"unsupported SB3 model type for X-Ray: {type(model).__name__}")

    return modules, act_name


def _forward_actor_differentiable(
    model: PPO | SAC | TD3 | Any,
    obs_tensor: torch.Tensor,
) -> torch.Tensor:
    """Differentiable deterministic actor forward pass mapping (1, 22) -> (1, 4)."""
    policy = model.policy
    if isinstance(model, PPO):
        features = policy.extract_features(obs_tensor, policy.pi_features_extractor)
        latent_pi = policy.mlp_extractor.forward_actor(features)
        return policy.action_net(latent_pi)
    if isinstance(model, SAC):
        mean_actions, _, _ = policy.actor.get_action_dist_params(obs_tensor)
        return torch.tanh(mean_actions)
    if isinstance(model, TD3):
        return policy.actor(obs_tensor)
    raise TypeError(f"unsupported SB3 model type for X-Ray: {type(model).__name__}")


def _summarize_layer(vec: np.ndarray, *, top_k: int = 16) -> dict[str, Any]:
    """Build full + top-k downsampled representation and activation stats for a hidden layer."""
    arr = np.asarray(vec, dtype=np.float64).ravel()
    size = int(arr.size)
    k = max(1, min(int(top_k), size))
    # Preserve spatial neuron ordering while selecting the k highest-magnitude neurons
    # AND also provide uniform bucket-pooled values for smooth network visualization.
    top_idx = sorted(np.argsort(np.abs(arr))[-k:].tolist())
    top_values = [round(float(arr[i]), 5) for i in top_idx]

    if size >= k:
        chunks = np.array_split(arr, k)
        pooled = [
            round(float(c[int(np.argmax(np.abs(c)))]), 5) if c.size else 0.0
            for c in chunks
        ]
    else:
        pooled = [round(float(v), 5) for v in arr]

    l2 = float(np.linalg.norm(arr))
    active_frac = float(np.mean(np.abs(arr) > 1e-4)) if size else 0.0
    return {
        "size": size,
        "values": [round(float(v), 5) for v in arr],
        "top_k": k,
        "top_indices": top_idx,
        "top_values": top_values,
        "pooled_16": pooled,
        "mean": round(float(np.mean(arr)), 5) if size else 0.0,
        "std": round(float(np.std(arr)), 5) if size else 0.0,
        "min": round(float(np.min(arr)), 5) if size else 0.0,
        "max": round(float(np.max(arr)), 5) if size else 0.0,
        "l2_norm": round(l2, 5),
        "active_fraction": round(active_frac, 4),
        "sparsity_pct": round((1.0 - active_frac) * 100.0, 2),
    }


def _count_actor_params(model: PPO | SAC | TD3 | Any) -> int:
    policy = model.policy
    if isinstance(model, PPO):
        return sum(
            p.numel() for p in policy.mlp_extractor.policy_net.parameters()
        ) + sum(p.numel() for p in policy.action_net.parameters())
    if hasattr(policy, "actor"):
        return sum(p.numel() for p in policy.actor.parameters())
    return sum(p.numel() for p in policy.parameters())


def inspect_policy_step(
    policy: RealisticPolicy,
    obs: np.ndarray | list[float],
    *,
    top_k: int = 16,
) -> dict[str, Any]:
    """Inspect a single policy inference step with live hidden activations and autograd Jacobian.

    Parameters
    ----------
    policy:
        Loaded `RealisticPolicy` wrapping a PPO, SAC, or TD3 SB3 model.
    obs:
        Raw 22-element observation vector from `Apogee/RealisticRocketLanding-v1`.
    top_k:
        Number of representative neurons to include in `top_values` (default 16).

    Returns
    -------
    dict[str, Any]
        JSON-serializable interpretability telemetry including hidden-layer
        activations, exact 4x22 autograd Jacobian `d(action_j)/d(obs_norm_i)`,
        22-channel saliency scores, and 7-group physical feature attributions.
    """
    obs_raw = np.asarray(obs, dtype=np.float64).ravel()
    if obs_raw.shape != (OBS_DIM,):
        raise ValueError(f"obs must have length {OBS_DIM}, got shape {obs_raw.shape}")
    if not np.all(np.isfinite(obs_raw)):
        raise ValueError("obs must contain only finite numbers")

    obs_norm = policy.normalize_obs(obs_raw.astype(np.float32))
    model = policy.model
    sb3_policy = model.policy
    device = model.device
    algorithm = str(policy.manifest.get("algorithm", type(model).__name__)).lower()

    hook_modules, act_name = _find_hidden_activation_modules(model)
    captured: list[np.ndarray] = []
    handles: list[Any] = []

    def _make_hook(slot: int):
        def _hook(_mod: nn.Module, _inp: Any, out: torch.Tensor) -> None:
            tensor = out[0] if isinstance(out, tuple) else out
            arr = tensor.detach().cpu().numpy().reshape(-1)
            if slot < len(captured):
                captured[slot] = arr
            else:
                captured.append(arr)

        return _hook

    prev_training = sb3_policy.training
    try:
        sb3_policy.set_training_mode(False)
        for idx, mod in enumerate(hook_modules):
            handles.append(mod.register_forward_hook(_make_hook(idx)))

        with torch.enable_grad():
            s = (
                torch.as_tensor(obs_norm, dtype=torch.float32, device=device)
                .unsqueeze(0)
                .detach()
                .requires_grad_(True)
            )
            raw_action = _forward_actor_differentiable(model, s)
            if raw_action.shape != (1, ACTION_DIM):
                raise RuntimeError(
                    f"expected actor output shape (1, {ACTION_DIM}), got {tuple(raw_action.shape)}"
                )

            jacobian = np.zeros((ACTION_DIM, OBS_DIM), dtype=np.float64)
            for j in range(ACTION_DIM):
                grad_s = torch.autograd.grad(
                    raw_action[0, j],
                    s,
                    retain_graph=(j < ACTION_DIM - 1),
                    create_graph=False,
                    allow_unused=False,
                )[0]
                jacobian[j] = grad_s[0].detach().cpu().numpy().astype(np.float64)

            raw_action_np = raw_action[0].detach().cpu().numpy().astype(np.float64)
    finally:
        for h in handles:
            h.remove()
        sb3_policy.set_training_mode(prev_training)

    clipped_action = np.clip(raw_action_np, -1.0, 1.0)

    # Layer activations dictionary: layer_0, layer_1, ..., output
    layers: dict[str, Any] = {}
    arch: list[int] = [OBS_DIM]
    for idx, vec in enumerate(captured):
        summary = _summarize_layer(vec, top_k=top_k)
        layers[f"layer_{idx}"] = summary
        arch.append(summary["size"])
    arch.append(ACTION_DIM)

    layers["output"] = {
        "size": ACTION_DIM,
        "values": [round(float(v), 5) for v in clipped_action],
        "raw_values": [round(float(v), 5) for v in raw_action_np],
        "labels": list(ACTION_LABELS),
        "named": {
            label: round(float(clipped_action[i]), 5)
            for i, label in enumerate(ACTION_LABELS)
        },
    }

    # Exact saliency metrics derived from the 4x22 Jacobian
    abs_jac = np.abs(jacobian)
    # Channel saliency = L2 norm across the 4 actions for each normalized observation channel
    channel_saliency = np.sqrt(np.sum(jacobian * jacobian, axis=0))
    total_sal = float(np.sum(channel_saliency))
    if total_sal > 1e-12:
        channel_saliency_norm = channel_saliency / total_sal
    else:
        channel_saliency_norm = np.full(OBS_DIM, 1.0 / OBS_DIM, dtype=np.float64)

    top_order = np.argsort(channel_saliency)[::-1][:6]
    top_channels = [
        {
            "index": int(idx),
            "label": OBS_LABELS[int(idx)],
            "saliency": round(float(channel_saliency[int(idx)]), 5),
            "share_pct": round(float(channel_saliency_norm[int(idx)]) * 100.0, 2),
        }
        for idx in top_order
    ]

    # Grouped physical feature attribution
    group_raw: dict[str, float] = {}
    for g_name, indices in PHYSICAL_GROUPS.items():
        group_raw[g_name] = float(np.sum(channel_saliency[list(indices)]))
    group_total = sum(group_raw.values())

    group_attribution: dict[str, Any] = {}
    for g_name, indices in PHYSICAL_GROUPS.items():
        idx_list = list(indices)
        share = (
            group_raw[g_name] / group_total
            if group_total > 1e-12
            else 1.0 / len(PHYSICAL_GROUPS)
        )
        per_action: dict[str, float] = {}
        for j, a_label in enumerate(ACTION_LABELS):
            a_total = float(np.sum(abs_jac[j]))
            g_a = float(np.sum(abs_jac[j, idx_list]))
            per_action[a_label] = round(g_a / a_total if a_total > 1e-12 else 0.0, 4)
        group_attribution[g_name] = {
            "raw": round(group_raw[g_name], 5),
            "share": round(share, 5),
            "share_pct": round(share * 100.0, 2),
            "channels": [OBS_LABELS[i] for i in idx_list],
            "per_action": per_action,
        }

    # Per-action attribution breakdown
    action_attribution: dict[str, Any] = {}
    for j, a_label in enumerate(ACTION_LABELS):
        row = jacobian[j]
        abs_row = abs_jac[j]
        row_sum = float(np.sum(abs_row))
        top_idx = np.argsort(abs_row)[::-1][:4]
        action_attribution[a_label] = {
            "value": round(float(clipped_action[j]), 5),
            "sensitivity_l2": round(float(np.linalg.norm(row)), 5),
            "top_inputs": [
                {
                    "index": int(i),
                    "label": OBS_LABELS[int(i)],
                    "grad": round(float(row[int(i)]), 5),
                    "share_pct": round(
                        (float(abs_row[int(i)]) / row_sum * 100.0)
                        if row_sum > 1e-12
                        else 0.0,
                        2,
                    ),
                }
                for i in top_idx
            ],
        }

    # Sanity check: ensure finite outputs
    jac_list = [
        [round(float(v), 6) if math.isfinite(float(v)) else 0.0 for v in row]
        for row in jacobian
    ]

    # Frontend-friendly activations & saliency aliases (consumed by apps/policy-xray/)
    activations_summary: dict[str, Any] = {
        "input": [round(float(math.tanh(float(v) * 0.5)), 4) for v in obs_norm],
        "output": list(layers["output"]["values"]),
    }
    for idx in range(len(captured)):
        lk = f"layer_{idx}"
        activations_summary[lk] = list(layers[lk]["values"])
        activations_summary[f"{lk}_top16"] = list(layers[lk]["top_values"])

    saliency_summary = {
        "channel_importance": [round(float(v), 5) for v in channel_saliency],
        "group_attribution": {
            g_name: round(group_raw[g_name], 5) for g_name in PHYSICAL_GROUPS
        },
        "group_pct": {
            g_name: group_attribution[g_name]["share_pct"] for g_name in PHYSICAL_GROUPS
        },
    }

    return {
        "source": "pytorch_autograd",
        "algorithm": algorithm,
        "mode": policy.mode,
        "obs_labels": list(OBS_LABELS),
        "action_labels": list(ACTION_LABELS),
        "obs_raw": [round(float(v), 5) for v in obs_raw],
        "obs_normalized": [round(float(v), 5) for v in obs_norm],
        "action": [round(float(v), 5) for v in clipped_action],
        "action_named": dict(layers["output"]["named"]),
        "layers": layers,
        "activations": activations_summary,
        "jacobian": jac_list,
        "channel_saliency": [round(float(v), 5) for v in channel_saliency],
        "channel_saliency_norm": [round(float(v), 5) for v in channel_saliency_norm],
        "saliency": saliency_summary,
        "top_channels": top_channels,
        "group_attribution": group_attribution,
        "action_attribution": action_attribution,
        "network_summary": {
            "arch": arch,
            "activation": act_name,
            "actor_params": _count_actor_params(model),
            "pure_neural": policy.mode == "direct" and policy._autopilot is None,
        },
    }
