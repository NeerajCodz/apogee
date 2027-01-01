"""Unit and numerical-gradient verification tests for `apogee_control.policy_xray`."""

from __future__ import annotations

import gymnasium as gym
import numpy as np
import pytest
import torch
from apogee_control.policy_xray import (
    ACTION_LABELS,
    OBS_LABELS,
    PHYSICAL_GROUPS,
    _forward_actor_differentiable,
    inspect_policy_step,
)
from apogee_control.realistic_controller import ACTION_DIM, OBS_DIM
from apogee_control.realistic_train import (
    REALISTIC_ENV_ID,
    RealisticPolicy,
    find_bundled_checkpoint,
    load_realistic_policy,
)
from stable_baselines3 import SAC, TD3
from stable_baselines3.common.vec_env import DummyVecEnv

import apogee.envs  # noqa: F401 - register Apogee/RealisticRocketLanding-v1


def _sample_obs() -> np.ndarray:
    return np.array(
        [
            4.5,
            -3.2,
            38.0,
            -1.4,
            0.9,
            -6.2,
            0.998,
            0.03,
            -0.05,
            0.01,
            0.04,
            -0.06,
            0.01,
            0.78,
            -0.42,
            5.2,
            -2.1,
            0.0,
            0.02,
            -0.01,
            0.85,
            31.0,
        ],
        dtype=np.float32,
    )


def _finite_diff_jacobian(
    policy: RealisticPolicy, obs: np.ndarray, eps: float = 1e-3
) -> np.ndarray:
    """Central finite-difference Jacobian d(raw_action)/d(obs_norm) for exact verification."""
    obs_norm = policy.normalize_obs(obs).astype(np.float32)
    jac = np.zeros((ACTION_DIM, OBS_DIM), dtype=np.float64)
    policy.model.policy.set_training_mode(False)
    with torch.no_grad():
        for i in range(OBS_DIM):
            s_plus = obs_norm.copy()
            s_minus = obs_norm.copy()
            s_plus[i] += eps
            s_minus[i] -= eps
            t_p = torch.as_tensor(s_plus, dtype=torch.float32).unsqueeze(0)
            t_m = torch.as_tensor(s_minus, dtype=torch.float32).unsqueeze(0)
            a_p = _forward_actor_differentiable(policy.model, t_p)[0].cpu().numpy()
            a_m = _forward_actor_differentiable(policy.model, t_m)[0].cpu().numpy()
            jac[:, i] = (a_p - a_m) / (2.0 * eps)
    return jac


def test_inspect_bundled_ppo_activations_and_exact_jacobian():
    ckpt = find_bundled_checkpoint()
    assert ckpt is not None
    policy = load_realistic_policy(ckpt)
    obs = _sample_obs()

    result = inspect_policy_step(policy, obs)

    assert result["algorithm"] == "ppo"
    assert result["mode"] == "direct"
    assert result["obs_labels"] == list(OBS_LABELS)
    assert result["action_labels"] == list(ACTION_LABELS)
    assert len(result["obs_raw"]) == OBS_DIM
    assert len(result["obs_normalized"]) == OBS_DIM
    assert len(result["action"]) == ACTION_DIM

    # Action matches live policy.__call__ closely
    live_act = policy(obs)
    np.testing.assert_allclose(result["action"], live_act, atol=1e-4)

    # Hidden layer activations captured via PyTorch forward hooks
    layers = result["layers"]
    assert "layer_0" in layers and "layer_1" in layers and "output" in layers
    assert layers["layer_0"]["size"] == 64
    assert layers["layer_1"]["size"] == 64
    assert len(layers["layer_0"]["values"]) == 64
    assert len(layers["layer_0"]["top_values"]) == 16
    assert len(layers["layer_1"]["top_values"]) == 16
    assert layers["layer_0"]["l2_norm"] > 0.0
    assert layers["layer_1"]["l2_norm"] > 0.0
    assert result["network_summary"]["arch"] == [22, 64, 64, 4]
    assert result["network_summary"]["pure_neural"] is True

    # Exact autograd Jacobian matches central finite differences
    jac_auto = np.asarray(result["jacobian"], dtype=np.float64)
    assert jac_auto.shape == (ACTION_DIM, OBS_DIM)
    assert float(np.linalg.norm(jac_auto)) > 0.05
    jac_fd = _finite_diff_jacobian(policy, obs, eps=1e-3)
    np.testing.assert_allclose(jac_auto, jac_fd, atol=2e-3, rtol=2e-2)

    # Saliency & physical group attributions
    sal = np.asarray(result["channel_saliency"], dtype=np.float64)
    sal_norm = np.asarray(result["channel_saliency_norm"], dtype=np.float64)
    assert sal.shape == (OBS_DIM,)
    assert np.all(sal >= 0.0)
    assert pytest.approx(float(np.sum(sal_norm)), abs=1e-3) == 1.0

    groups = result["group_attribution"]
    assert set(groups.keys()) == set(PHYSICAL_GROUPS.keys())
    total_share = sum(float(g["share"]) for g in groups.values())
    assert pytest.approx(total_share, abs=1e-3) == 1.0


@pytest.mark.parametrize("alg_name,alg_cls", [("sac", SAC), ("td3", TD3)])
def test_inspect_sac_and_td3_activations_jacobian_and_no_hook_leak(
    tmp_path, alg_name, alg_cls
):
    vec = DummyVecEnv([lambda: gym.make(REALISTIC_ENV_ID, max_seconds=10.0)])
    try:
        model = alg_cls(
            "MlpPolicy",
            vec,
            buffer_size=256,
            policy_kwargs={"net_arch": [64, 64]},
            device="cpu",
            seed=17,
            verbose=0,
        )
    finally:
        vec.close()

    policy = RealisticPolicy(
        run_dir=tmp_path,
        model=model,
        manifest={"algorithm": alg_name, "mode": "direct", "residual_scale": 0.3},
        obs_mean=np.zeros(OBS_DIM, dtype=np.float64),
        obs_var=np.ones(OBS_DIM, dtype=np.float64),
    )
    obs = _sample_obs()

    r1 = inspect_policy_step(policy, obs)
    r2 = inspect_policy_step(policy, obs)
    assert r1["algorithm"] == alg_name
    assert r1["layers"]["layer_0"]["size"] == 64
    assert r1["layers"]["layer_1"]["size"] == 64
    assert r1["layers"]["layer_0"]["l2_norm"] > 0.0
    assert r1["layers"]["layer_1"]["l2_norm"] > 0.0
    assert r1["action"] == r2["action"]
    assert r1["jacobian"] == r2["jacobian"]

    # Confirm exact autograd Jacobian vs finite differences
    jac_auto = np.asarray(r1["jacobian"], dtype=np.float64)
    jac_fd = _finite_diff_jacobian(policy, obs, eps=1e-3)
    np.testing.assert_allclose(jac_auto, jac_fd, atol=3e-3, rtol=3e-2)

    # Confirm zero leftover PyTorch forward hooks on actor modules
    for mod in model.policy.actor.modules():
        assert len(mod._forward_hooks) == 0


def test_inspect_policy_step_validation():
    ckpt = find_bundled_checkpoint()
    assert ckpt is not None
    policy = load_realistic_policy(ckpt)

    with pytest.raises(ValueError, match="length 22"):
        inspect_policy_step(policy, np.zeros(10, dtype=np.float32))

    bad = _sample_obs()
    bad[3] = np.nan
    with pytest.raises(ValueError, match="finite"):
        inspect_policy_step(policy, bad)
