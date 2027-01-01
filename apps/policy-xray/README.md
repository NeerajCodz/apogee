# APOGEE Neural RL Policy X-Ray & Multi-Algorithm Zoo Studio (`apps/policy-xray`)

Real-time neural interpretability observatory and multi-algorithm RL Zoo workbench for `PPO (rl_ppo)`, `SAC (rl_sac)`, and `TD3 (rl_td3)` rocket landing controllers:

- **Live 3D Flight Viewport**: Watch PPO, SAC, or TD3 steer a 6-DOF rocket under live crosswind gusts, initial tilt perturbations, and Earth/Mars/Moon gravity transfer.
- **Animated MLP Activation Graph (`22 → 64 → 64 → 4`)**: Real-time firing neuron & edge visualization powered by `/api/xray/inspect` (with analytical `@apogee/ui` fallback offline).
- **4 × 22 Jacobian Saliency Heatmap (`∂a_j / ∂s_i`)**: Exact channel attribution matrix and grouped physical feature share (`Position`, `Velocity`, `Attitude`, `AngVel`, `Fuel/CoM`, `Wind`, `Q/AGL`).
- **RL Zoo OOD Stress Frontier & Benchmark Matrix**: PPO vs SAC vs TD3 vs G-FOLD vs MPC landing-rate frontiers across Wind (`0..16 m/s`), Tilt (`0..30°`), and Earth/Mars/Moon transfer (`/api/zoo/benchmark`).

## Build

```bash
node apps/policy-xray/build.js
```
