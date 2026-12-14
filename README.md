# APOGEE

APOGEE is a planned native **3D** reinforcement-learning simulation framework, starting with powered rocket landing. The first milestone is a reproducible, CPU-friendly MuJoCo + Gymnasium environment and a measured PPO baseline.

This repository is an initial scaffold: the simulator, training pipeline and viewer are not implemented yet. See [architecture](docs/architecture.md), [development setup](docs/development.md), and the GitHub issues for implementation work.

## Structure

- `src/apogee/` — Python simulation, environment, control and research packages
- `assets/mujoco/` — future MuJoCo models
- `configs/` — future environment and experiment configurations
- `apps/viewer/` — future Three.js visualization application
- `tests/` — simulation and integration tests
- `docs/` — project and development documentation
- `scripts/` — development scripts

The first task is a 3D rocket landing environment; Gymnasium's 2D LunarLander is not the project environment.
