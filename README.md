# APOGEE

APOGEE is a CPU-first **3D rocket landing physics, optimal powered-descent guidance, reinforcement learning, and interactive aerospace simulation** monorepo.
MuJoCo advances rigid-body contact and coupled mass-matrix dynamics across fixed pads and heaving/pitching offshore drone ships, seven modular Python and WebGL2 packages model real material strengths/densities, multi-engine clusters with mid-flight engine-out faults, 2-axis baffled propellant slosh, Sutton-Graves convective aero-heating, G-FOLD minimum-fuel trajectory optimization, Adaptive MPC, and a **bundled, trained direct-PPO RL landing policy** (`models/rl_landing_ppo/`), powering **six interactive 3D web applications** with custom GLSL shaders and procedural Web Audio.

[Launch Studio](#launch-the-interactive-studio) · [Monorepo Architecture](#monorepo-architecture) · [Measured Results](#measured-results) · [Bundled Trained RL & Training](#train-and-evaluate-rl-policies) · [v0 Research Baseline](#v0-headless-research-baseline)

[![Flight replay showing the simulated PID controller at the start of a 3.5-second descent](docs/simulation-replay.png)](apps/viewer/README.md)

## Monorepo Architecture

APOGEE organizes aerospace physics, propulsion, optimal guidance, RL control, and 3D UI primitives into **7 reusable packages** under `packages/` that power **6 interactive applications** under `apps/`, while preserving 100% backward compatibility with the original v0 research environment (`Apogee/RocketLanding-v0` and Telemetry v1).

### Reusable Packages (`packages/`)

| Package | Import / Scope | Responsibilities |
| --- | --- | --- |
| [`packages/material`](packages/material/README.md) | `apogee_material` | Real SI material database (`al_li_2195`, `steel_304l`, `carbon_composite`, `inconel_718`, `ti_6al_4v`, `lox`, `rp1`, `ch4`) with density, structural yield strength (`yield_strength_mpa`), thermal conductivity/specific heat/emissivity, APOGEE Mk-II 12 m booster geometry, multi-engine cluster presets (`1_engine`, `3_engine`, `9_engine_octaweb`), and exact analytical inertia primitives. |
| [`packages/aerodynamics`](packages/aerodynamics/README.md) | `apogee_aerodynamics` | Earth, Mars, and Moon ISA atmospheres, transonic/supersonic Mach-dependent drag rise, Sutton-Graves convective aero-heating ($\dot{q} = k \sqrt{\rho / R_n} v^3$), boundary-layer 3D wind shear + seeded Ornstein-Uhlenbeck gusts + live `inject_gust()` impulses, CoP-CoM drag/lift/pitching-moment forces, grid-fin stabilization, and ground-effect pressure recovery. |
| [`packages/propulsion`](packages/propulsion/README.md) | `apogee_propulsion` | Multi-engine liquid cluster (`EngineClusterModel` for 1/3/9 Octaweb with per-engine ignition spool-up/tail-off, `kill_engine(idx)` off-center asymmetric torque $\sum (\vec{r}_i - \vec{r}_{\mathrm{CoM}}) \times \vec{F}_i$, isentropic $P_c$/$P_e$/`pressure_ratio` expansion), NASA SP-106 2-axis baffled LOX/RP-1 `PropellantSloshModel` (lateral CoM shift & reaction forces/torques), and `ThermalAndLoadModel` (hull skin & radiative Inconel nozzle temperatures, axial/lateral G-loads, von Mises stress vs yield strength, leg hydraulic damper stroke). |
| [`packages/physics`](packages/physics/README.md) | `apogee_physics` | Dynamic 3D liquid-column + slosh CoM/Parallel Axis Theorem inertia with live MuJoCo `mj_setConst` coupled mass-matrix sync, inverse-square gravity $g(h) = g_0 (R / (R + h))^2$, cluster propulsion facade, and `DroneshipMotionModel` multi-harmonic ocean swell kinematics (heave ±0.8 m, pitch ±3.5°, roll ±4.5°) synced directly to the MuJoCo mocap landing deck. |
| [`packages/guidance`](packages/guidance/README.md) | `apogee_guidance` | Reusable optimal powered-descent guidance: `GFOLDGuidance` minimum-fuel free-final-time 3D trajectory optimizer (`plan_trajectory`) and closed-loop tracker respecting thrust bounds, tilt cone, glide-slope corridor, wind feedforward, and moving pads; plus `AdaptiveMPCController` (finite-horizon discrete LQR with moving-pad preview, slosh CoM torque cancellation, and engine-out thrust/torque observer). |
| [`packages/control`](packages/control/README.md) | `apogee_control` | Physics-aware cascaded TVC/RCS `RealisticAutopilot` (moving pad, slosh, and engine-out aware), Stable-Baselines3 RL training pipeline (`PPO`/`SAC`/`TD3` with BC+DAgger warm-start, `VecNormalize`, domain randomization, SHA-256 checkpoints, bundled `models/rl_landing_ppo/` auto-discovery), and stdlib 6-app HTTP simulation/guidance/arena/RL server. |
| [`packages/ui`](packages/ui/README.md) | `@apogee/ui` | Shared Three.js WebGL2 aerospace graphics & audio library: custom GLSL shaders (`shaders.js`: volumetric pressure-dependent Mach-diamond exhaust plume, reentry ionized plasma sheath, Gerstner ocean waves, stadium floodlight cones), procedural Web Audio rocket sound synthesizer (`audio.js`), PBR multi-engine (1/3/9) rocket with animated 3D tank slosh cutaway & ghost liveries, multi-planet/ASDS droneship/time-of-day (`day`/`golden`/`night`) environments, G-FOLD trajectory & glide-slope corridor vectors, 6-app switcher HUD, and standalone offline 6-DOF fallback physics. |

### Interactive Web Applications (`apps/`)

| Application | Route (`apogee.server`) | Description |
| --- | --- | --- |
| [`apps/apogee`](apps/apogee/README.md) | `/apogee/` (and `/`) | Flagship 3D Aerospace Simulation Studio — Earth Pad, Offshore ASDS Drone Ship, Mid-Flight Engine-Out, High-Altitude Reentry Burn, Mars, and Lunar presets; Trained RL (PPO), G-FOLD Optimal, Adaptive MPC, Autopilot, Manual (`WASDQE+Shift/Ctrl`), and Replay policies; Day/Golden Hour/Night floodlights; 1/3/9 engine clusters; live **Kill Engine** & **Crosswind Gust** fault injection; procedural Web Audio toggle; Auto-Director + 4 cameras; predicted G-FOLD path & glide-slope cone; G-load/stress, thermal, slosh crosshair, and Octaweb LED telemetry. |
| [`apps/fleet-arena`](apps/fleet-arena/README.md) | `/fleet-arena/` | Head-to-Head Multi-Policy 3D Comparison Arena — races **Trained RL (Cyan)** vs **G-FOLD Optimal (Amber)** vs **Autopilot (Emerald)** simultaneously on the exact same scenario, wind, and seed (`windy`, `droneship`, `engine_out`, `mars`, `moon`) with ghost/solid 3D liveries, synchronized trails & scrubber, touchdown bullseye, and comparative scorecard + winner badge. |
| [`apps/mission-planner`](apps/mission-planner/README.md) | `/mission-planner/` | 3D G-FOLD Powered-Descent Trajectory Optimizer & Mission Designer — tune initial state, planet, fixed/droneship pad, engine cluster, hull material, propellant load, and glide-slope angle; scrub the 3D booster along the fuel-optimal corridor with live SVG flight profiles (Alt vs Downrange, Velocity, Thrust & G-Load, Max-Q) and launch directly into `/apogee/` via URL handoff. |
| [`apps/wind-tunnel`](apps/wind-tunnel/README.md) | `/wind-tunnel/` | Interactive 3D Aerodynamics, Thermal & Materials Lab — booster mounted on a 3D test rig with Material, Propellant Fill %, Engine Cluster, AoA, Airspeed, Altitude, and Grid-Fin sliders; live CoM/CoP static stability margin, Sutton-Graves aero-heating, von Mises bending stress ratio, 3D streamlines, and real-time SVG $C_D/C_L$ polar charts. |
| [`apps/rl-lab`](apps/rl-lab/README.md) | `/rl-lab/` | Interactive RL Training & Evaluation Lab — configure and launch PPO/SAC/TD3 jobs against `Apogee/RealisticRocketLanding-v1` (including Phase 2 scenarios), monitor live SVG reward & landing-rate curves, benchmark RL vs Autopilot/G-FOLD/MPC, inspect touchdown dispersion bullseyes, and jump straight into Fleet Arena. |
| [`apps/viewer`](apps/viewer/README.md) | `/viewer/` | Standalone Mission Control & Flight Replay Viewer supporting both Telemetry v1 (`pid-debug-v1.json`) and Phase 2 Telemetry v2 (`realistic-demo-v2.json`, including moving `pad` poses and multi-engine/thermal/slosh channels), plus standalone live 6-DOF mode. |

## Launch the Interactive Studio

Requirements: Python 3.12 with `uv`, and Node 22+ with `pnpm 10.28.2`.

```sh
# 1. Install locked Python and Three.js dependencies
uv sync --locked --extra sim --extra train --extra dev
pnpm --dir apps/viewer install --frozen-lockfile

# 2. Build all six static web applications
pnpm --dir apps/viewer build
node apps/apogee/build.js
node apps/fleet-arena/build.js
node apps/mission-planner/build.js
node apps/wind-tunnel/build.js
node apps/rl-lab/build.js

# 3. Start the live MuJoCo + RL + G-FOLD multi-app studio server
uv run --locked python -m apogee.server --host 127.0.0.1 --port 8080
```

Open `http://127.0.0.1:8080/` to launch **APOGEE Sim**, and use the unified top **App Switcher** bar to move seamlessly between **APOGEE Sim** (`/apogee/`), **Fleet Arena** (`/fleet-arena/`), **Mission Planner** (`/mission-planner/`), **Wind Tunnel** (`/wind-tunnel/`), **RL Lab** (`/rl-lab/`), and **Replay** (`/viewer/`).

> Every web app also runs completely standalone via `@apogee/ui`'s client-side 6-DOF physics, G-FOLD planner, droneship waves, and arena fallback if served statically without the Python backend.

### Server API Endpoints (`apogee.server`)

- Static apps: `/` (redirects to `/apogee/`), `/apogee/`, `/fleet-arena/`, `/mission-planner/`, `/wind-tunnel/`, `/rl-lab/`, `/viewer/`
- Live simulation & faults: `GET /api/scenarios`, `POST /api/sim/start`, `POST /api/sim/step`, `POST /api/sim/fault` (`engine_out` / `gust_impulse`), `POST /api/sim/evaluate`, `GET /api/sim/telemetry`
- Guidance & multi-policy arena: `POST /api/guidance/trajectory` (`GFOLDGuidance.plan_trajectory`), `POST /api/arena/compare` (synchronized multi-policy Telemetry v2 trajectories + scorecard)
- Training & aerodynamics: `POST /api/train/start`, `GET /api/train/status`, `GET /api/aerodynamics/analyze`, `GET /api/materials`

### Bundled Demo Recordings & Trained RL Checkpoint

- `models/rl_landing_ppo/` — Self-contained, SHA-256-verified, **pure direct-PPO neural landing policy** (`193.3 KB` total: `[64, 64]` MLP `model.zip`, `vecnormalize.pkl`, `manifest.json`, `benchmark.json`) trained on CPU on Phase 2 `Apogee/RealisticRocketLanding-v1` (with propellant slosh and gusts) and auto-discovered by `apogee.server` for `policy="rl"`.
- `apps/viewer/realistic-demo-v2.json` — Telemetry v2 recording of `Apogee/RealisticRocketLanding-v1` (APOGEE Mk-II Al-Li 2195 booster, windy Earth descent, seed 42): 18.92 s controlled touchdown (`landed` at `[0.02, 0.17, 7.23] m`, mass-conserving burn `3430.2 -> 3210.0 kg`, live CoM shift `-0.916 -> -0.955 m`).
- `apps/viewer/pid-debug-v1.json` — Original Telemetry v1 debug recording (kept intact for v0/v1 contract verification).

## Measured Results

### Phase 2 Multi-Policy Benchmark (`Apogee/RealisticRocketLanding-v1`)

Measured on live MuJoCo `Apogee/RealisticRocketLanding-v1` with Phase 2 propellant slosh, dynamic mass/CoM/inertia sync, and 3D wind gusts (`wind_speed_mps=5.0`, `turbulence=0.30`, Al-Li 2195, Earth) across **20 held-out windy seeds (`5000..5019`)** recorded in [`models/rl_landing_ppo/benchmark.json`](models/rl_landing_ppo/benchmark.json):

| Policy | Mode | Landed | Mean Radial Error | Mean Touchdown \|vz\| | Mean Touchdown Tilt | Mean Fuel Remaining | Mean Reward |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Bundled RL (`models/rl_landing_ppo`)** | Direct PPO `[64, 64]` (no autopilot fallback) | **20 / 20 (100%)** | 1.09 m | 0.17 m/s | 1.53° | **72.1%** | 222.3 |
| **G-FOLD (`GFOLDGuidance`)** | Minimum-fuel optimal descent | **20 / 20 (100%)** | 0.70 m | 0.20 m/s | 1.05° | 71.2% | 225.3 |
| **Adaptive MPC (`AdaptiveMPCController`)** | Finite-horizon discrete LQR + observer | **20 / 20 (100%)** | 0.57 m | 0.14 m/s | 0.91° | 69.1% | 228.1 |
| **Autopilot (`RealisticAutopilot`)** | Cascaded gain-scheduled TVC/RCS | **20 / 20 (100%)** | 0.45 m | 0.11 m/s | 0.76° | 68.6% | 229.9 |

> Independent unseen generalization audit of the bundled direct-PPO policy on 20 additional hard windy seeds (`6000..6019`) achieved **17 / 20 (85.0%)** landed (`1.49 m` mean error, `0.18 m/s` mean touchdown `|vz|`, `71.6%` fuel remaining).

### Phase 2 Advanced Scenarios (`GFOLDGuidance`, `AdaptiveMPCController`, `RealisticAutopilot`)

All three analytical/optimal controllers are verified in live MuJoCo CI across:
- `debug`, `windy`, `hover_slam` (Earth high-speed descent)
- `droneship` (moving offshore ASDS barge with multi-harmonic heave/pitch/roll contact forces)
- `engine_out` (3-engine / 9-engine Octaweb cluster with mid-flight outer-engine failure & asymmetric torque compensation)
- `reentry_burn` (high-altitude transonic/supersonic descent with Sutton-Graves aero-heating & structural G-load monitoring)
- `sensor_noisy` (IMU/radar noise & latency), `mars`, and `moon` (low-gravity vacuum pulsed descent)

### Original v0 Fixed Grid (`Apogee/RocketLanding-v0`)

| Policy | Landed | Crashed | Out of bounds | Timed out |
| --- | ---: | ---: | ---: | ---: |
| [Uniform random](src/apogee/evaluation/benchmark.md) | 0 | 36 | 0 | 0 |
| [PID descent](src/apogee/evaluation/pid.md) | 20 | 16 | 0 | 0 |
| [PPO, 100,000 interactions, seed 42](src/apogee/training/offpolicy.md#longer-ppo-check) | 0 | 0 | 33 | 3 |

## Train and Evaluate RL Policies

Load and run the bundled trained PPO policy directly in Python:

```python
import gymnasium as gym
import apogee.envs  # noqa: F401
from apogee_control import load_realistic_policy

policy = load_realistic_policy("models/rl_landing_ppo")
with gym.make("Apogee/RealisticRocketLanding-v1") as env:
    obs, info = env.reset(seed=5000, options={"scenario": "windy"})
    done = False
    while not done:
        action = policy(obs, info)
        obs, reward, term, trunc, info = env.step(action)
        done = term or trunc
    print(info["outcome"])
```

Train a new realistic RL policy (`PPO`, `SAC`, or `TD3` with `VecNormalize`, domain randomization, BC+DAgger warm-start, optional residual mode, and SHA-256 checkpoint verification):

```sh
# Train a direct-PPO landing policy on CPU
uv run --locked python -m apogee.training.realistic_train \
  --algorithm ppo \
  --total-timesteps 30000 \
  --bc-episodes 12 \
  --seed 42 \
  --eval-episodes 10
```

You can also launch, monitor, and benchmark RL runs directly from **RL Lab** (`/rl-lab/`) or race policies head-to-head in **Fleet Arena** (`/fleet-arena/`).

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
node apps/apogee/build.js
node apps/fleet-arena/build.js
node apps/mission-planner/build.js
node apps/wind-tunnel/build.js
node apps/rl-lab/build.js
node --test tests/apps/apps.test.mjs
```

See [development checks](docs/development.md), [CI workflow](.github/workflows/ci.yml), and [telemetry contract](docs/telemetry/v1.md).
