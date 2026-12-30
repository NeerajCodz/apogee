# `apogee-control`

Modular control, reinforcement learning, and live simulation server package for APOGEE.

## Modules

- `apogee_control.realistic_controller`: Physics-aware TVC/RCS vertical-landing autopilot accounting for live mass depletion, shifting CoM-to-nozzle lever arm, planetary gravity, 3D wind/drag feedforward, and gimbal saturation.
- `apogee_control.realistic_train`: Stable-Baselines3 (PPO/SAC/TD3) training pipeline for `Apogee/RealisticRocketLanding-v1` with `VecNormalize`, residual/direct policies, behavioral cloning warm-start, curriculum, domain randomization, and self-contained checkpoint loading.
- `apogee_control.server`: Thread-safe stdlib HTTP simulation & RL studio backend serving `apps/viewer/dist` and `/api/*` endpoints.
