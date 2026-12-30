# APOGEE RL & Mission Control Lab (`apps/rl-lab`)

Interactive Reinforcement Learning training, domain randomization, and multi-seed Autopilot vs RL benchmark studio built on `@apogee/ui` and the APOGEE control/training backend.

## Features
- **RL Training Studio**: Configure `PPO / SAC / TD3`, target planet (`Earth / Mars / Moon`), airframe material, wind/turbulence domain randomization, timestep budget, and seed. Connects to `POST /api/train/start` and polls `GET /api/train/status` (with live interactive fallback when opened statically).
- **Live Engineering Learning Curves**: Real-time SVG dual-axis curves for Mean Episode Reward and Landing Success Rate %.
- **Autopilot vs RL Benchmark Matrix**: Multi-seed evaluation via `POST /api/sim/evaluate` (with deterministic 6-DOF local fallback), comparing Landing Rate %, Pad Error, Touchdown $V_z$, and Fuel Remaining.
- **Interactive Touchdown Bullseye & 3D Episode Preview**: Top-down SVG pad dispersion scatter plot and clickable episode table wired directly to an embedded 3D WebGL2 episode preview!

## Build
```bash
node apps/rl-lab/build.js
```
Outputs static bundle to `apps/rl-lab/dist/`.
