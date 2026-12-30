# APOGEE

APOGEE is a CPU-first **3D rocket landing physics, reinforcement learning, and interactive aerospace simulation** monorepo.
MuJoCo advances rigid-body contact and coupled mass-matrix dynamics, modular Python packages model real material densities, propellant burn, shifting Center of Mass / Moment of Inertia, inverse-square planetary gravity, ISA atmospheres, 3D wind/gusts, CoP-CoM aerodynamics, and TVC/RCS propulsion, and a shared WebGL2 UI package (`@apogee/ui`) powers four interactive web applications.

[Launch Studio](#launch-the-interactive-studio) · [Monorepo Architecture](#monorepo-architecture) · [Measured Results](#measured-results) · [RL Training](#train-and-evaluate-rl-policies) · [v0 Research Baseline](#v0-headless-research-baseline)

[![Flight replay showing the simulated PID controller at the start of a 3.5-second descent](docs/simulation-replay.png)](apps/viewer/README.md)

## Monorepo Architecture

APOGEE organizes core physics, control, and 3D UI primitives into reusable packages under `packages/` that power multiple applications under `apps/` while preserving 100% backward compatibility with the original v0 research environment (`Apogee/RocketLanding-v0` and Telemetry v1).

### Reusable Packages (`packages/`)

| Package | Import / Scope | Responsibilities |
| --- | --- | --- |
| [`packages/material`](packages/material/README.md) | `apogee_material` | Real SI material density database (`al_li_2195`, `steel_304l`, `carbon_composite`, `inconel_718`, `ti_6al_4v`, `lox`, `rp1`, `ch4`), selectable hull presets, APOGEE Mk-II 12 m booster structural geometry, and exact analytical inertia primitives. |
| [`packages/aerodynamics`](packages/aerodynamics/README.md) | `apogee_aerodynamics` | Earth, Mars, and Moon ISA atmospheres, boundary-layer 3D wind shear + deterministic seeded Ornstein-Uhlenbeck gusts, CoP-CoM aerodynamic drag/lift/pitching-moment forces, grid-fin stabilization, rotational damping, and ground-effect pressure recovery. |
| [`packages/physics`](packages/physics/README.md) | `apogee_physics` | Dynamic liquid-column mass/CoM/3D Parallel Axis Theorem inertia with live MuJoCo `mj_setConst` coupled mass-matrix sync, inverse-square gravity $g(h) = g_0 (R / (R + h))^2$, and throttle-lagged TVC/RCS/Tsiolkovsky propulsion ($\dot{m} = F / (I_{sp} g_0)$) with nozzle thermal modeling and zero-fuel flameout. |
| [`packages/control`](packages/control/README.md) | `apogee_control` | Physics-aware cascaded TVC/RCS landing autopilot (live mass/CoM lever-arm gain scheduling & wind feedforward), Stable-Baselines3 RL training pipeline (`PPO`/`SAC`/`TD3` with `VecNormalize`, domain randomization, residual/BC warm-start, SHA-256 checkpoints), and stdlib multi-app HTTP simulation/RL server. |
| [`packages/ui`](packages/ui/README.md) | `@apogee/ui` | Reusable Three.js WebGL2 PBR rocket mesh (Al-Li/304L/Carbon finishes, grid fins, RCS pods, X-Ray LOX/RP-1 cutaway tanks, incandescent gimbaled Inconel bell, articulated hydraulic landing legs), procedural PBR textures, GPU particle physics (exhaust plume, Mach shock diamonds, pad impingement dust/sparks, RCS puffs, 3D wind streaks, streamlines, crash fireball), landing complex, 3D CoM/CoP/force vectors, HUD sparklines, and standalone 6-DOF fallback physics. |

### Interactive Web Applications (`apps/`)

| Application | Route (`apogee.server`) | Description |
| --- | --- | --- |
| [`apps/apogee`](apps/apogee/README.md) | `/apogee/` (and `/`) | Flagship 3D RL Rocket Landing Simulator Studio — Autopilot, RL checkpoint, Manual Flight (`W/S/A/D/Q/E/Shift/Ctrl`), and Replay modes; Earth/Mars/Moon/custom gravity & wind; material presets; 4 hero-framed cameras; tank cutaway X-Ray; CoM/CoP & force vectors; full particle physics; live Telemetry HUD + sparklines; Telemetry v2 JSON export/import. |
| [`apps/wind-tunnel`](apps/wind-tunnel/README.md) | `/wind-tunnel/` | Interactive 3D Aerodynamics & Materials Lab — booster mounted on a 3D test rig with Material, Propellant Fill %, Angle of Attack, Airspeed, Altitude, and Grid-Fin sliders; live CoM vs CoP static stability margin; 3D wind streamlines & Lift/Drag/Wind force arrows; real-time SVG $C_D/C_L$ polar and stability envelope charts. |
| [`apps/rl-lab`](apps/rl-lab/README.md) | `/rl-lab/` | Interactive RL Training & Mission Control Lab — configure and launch PPO/SAC/TD3 training jobs against `Apogee/RealisticRocketLanding-v1`, watch live SVG reward and landing-rate curves, run multi-seed Autopilot vs RL benchmarks, inspect top-down touchdown dispersion bullseye plots, and preview episodes in 3D. |
| [`apps/viewer`](apps/viewer/README.md) | `/viewer/` | Standalone Mission Control & Flight Replay Viewer supporting both Telemetry v1 (`pid-debug-v1.json`) and Telemetry v2 (`realistic-demo-v2.json`), plus standalone live 6-DOF mode. |

## Launch the Interactive Studio

Requirements: Python 3.12 with `uv`, and Node 22+ with `pnpm 10.28.2`.

```sh
# 1. Install locked Python and Three.js dependencies
uv sync --locked --extra sim --extra train --extra dev
pnpm --dir apps/viewer install --frozen-lockfile

# 2. Build all four static web applications
pnpm --dir apps/viewer build
node apps/apogee/build.js
node apps/wind-tunnel/build.js
node apps/rl-lab/build.js

# 3. Start the live MuJoCo + RL multi-app studio server
uv run --locked python -m apogee.server --host 127.0.0.1 --port 8080
```

Open `http://127.0.0.1:8080/` to launch **APOGEE Simulator**, and use the top **App Switcher** bar to move between **APOGEE Simulator** (`/apogee/`), **Wind Tunnel Lab** (`/wind-tunnel/`), **RL Training Lab** (`/rl-lab/`), and **Flight Replay** (`/viewer/`).

> Every web app also runs completely standalone via `@apogee/ui`'s client-side 6-DOF physics and aerodynamic fallback if served statically without the Python backend.

### Bundled Demo Recordings

- `apps/viewer/realistic-demo-v2.json` — Telemetry v2 recording of `Apogee/RealisticRocketLanding-v1` (APOGEE Mk-II Al-Li 2195 booster, windy Earth descent, seed 42): 18.92 s controlled touchdown (`landed` at `[0.02, 0.17, 7.23] m`, mass conserving burn `3430.2 -> 3210.0 kg`, live CoM shift `-0.916 -> -0.955 m`).
- `apps/viewer/pid-debug-v1.json` — Original Telemetry v1 debug recording (kept intact for v0/v1 contract verification).

## Measured Results

### Realistic Physics Environment (`Apogee/RealisticRocketLanding-v1`)

Evaluated on live MuJoCo `Apogee/RealisticRocketLanding-v1` (4-DOF TVC/RCS action, 22-DOF observation, live per-step mass/CoM/inertia sync) with `RealisticAutopilot`:

| Scenario / Configuration | Landed | Mean Radial Error | Mean Touchdown \|vz\| | Mean Remaining Fuel |
| --- | ---: | ---: | ---: | ---: |
| `debug` (Earth, Al-Li 2195, seed 42) | 1 / 1 | 0.00 m | 0.00 m/s | 70.4% |
| `windy` (Earth + wind & gusts, 20 seeds `100..119`) | **20 / 20** | 0.78 m | 0.10 m/s | 67.4% |
| `hover_slam` (Earth high-speed descent, seed 42) | 1 / 1 | 0.67 m | 0.24 m/s | 66.5% |
| Mars (`planet="mars"`, seed 42) | 1 / 1 | 0.00 m | 0.00 m/s | 76.2% |
| Moon (`planet="moon"`, vacuum, seed 42) | 1 / 1 | 0.00 m | 0.00 m/s | 77.5% |
| Stainless 304L hull (`windy`, seed 42) | 1 / 1 | 0.29 m | 0.06 m/s | 59.8% |
| Carbon Composite hull (`windy`, seed 42) | 1 / 1 | 1.12 m | 0.16 m/s | 68.6% |

### Original v0 Fixed Grid (`Apogee/RocketLanding-v0`)

| Policy | Landed | Crashed | Out of bounds | Timed out |
| --- | ---: | ---: | ---: | ---: |
| [Uniform random](src/apogee/evaluation/benchmark.md) | 0 | 36 | 0 | 0 |
| [PID descent](src/apogee/evaluation/pid.md) | 20 | 16 | 0 | 0 |
| [PPO, 100,000 interactions, seed 42](src/apogee/training/offpolicy.md#longer-ppo-check) | 0 | 0 | 33 | 3 |

## Train and Evaluate RL Policies

Train a realistic RL policy (`PPO`, `SAC`, or `TD3` with `VecNormalize`, domain randomization, optional residual autopilot guidance or behavioral cloning warm-start, and SHA-256 checkpoint verification):

```sh
# Realistic v1 environment RL training (CPU-first)
uv run --locked python -m apogee.training.realistic_train \
  --algorithm ppo \
  --total-timesteps 10000 \
  --seed 42 \
  --residual \
  --eval-episodes 8
```

You can also launch, monitor, and benchmark RL runs directly from the **RL Training Lab** UI (`/rl-lab/`) via `apogee.server` (`/api/train/start`, `/api/train/status`, `/api/sim/evaluate`).

## v0 Headless Research Baseline

The original v0 headless comparison, trainer, and reward ablation reports remain fully intact:

```sh
uv sync --locked --extra sim --extra train --extra dev
uv run --locked python -m apogee.evaluation.benchmark --policy controller --output controller.json
uv run --locked python -m apogee.evaluation.benchmark --policy random --output random.json
```

See the [task contract](docs/task-contract.md), [architecture](docs/architecture.md), [scenario grid](src/apogee/evaluation/suite.md), [reward study](src/apogee/training/ablation-results.md), and [CPU off-policy comparison](src/apogee/training/offpolicy.md).

## Verification & CI

Run the full CI check suite locally before pushing:

```sh
uv run --locked ruff format --check .
uv run --locked ruff check .
uv run --locked pytest -q -rs
pnpm --dir apps/viewer test
pnpm --dir apps/viewer build
node apps/apogee/build.js && node apps/wind-tunnel/build.js && node apps/rl-lab/build.js
node --test tests/apps/apps.test.mjs
```

See [development checks](docs/development.md), [CI workflow](.github/workflows/ci.yml), and [telemetry contract](docs/telemetry/v1.md).
