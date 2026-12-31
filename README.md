# APOGEE

APOGEE is a CPU-first **3D rocket landing physics, closed-loop ES-EKF navigation, optimal powered-descent guidance, parametric vehicle CAD, flight forensics, reinforcement learning, and interactive aerospace simulation** monorepo.
MuJoCo advances rigid-body contact and coupled mass-matrix dynamics across fixed pads and heaving/pitching offshore drone ships, **ten modular Python and WebGL2 packages** model real material strengths/densities, multi-engine Kerolox/Methalox clusters with mid-flight engine-out faults, 2-axis baffled propellant slosh, Sutton-Graves convective aero-heating, a **15-state Error-State Extended Kalman Filter (ES-EKF)** with Mahalanobis fault gating, **Rocket Equation Delta-V loss & mass conservation forensics**, **parametric vehicle CAD & Monte Carlo CEP dispersion analysis**, G-FOLD minimum-fuel trajectory optimization, Adaptive MPC, and an upgraded **bundled universal direct-PPO RL landing policy** (`models/rl_landing_ppo/`), powering **eight interactive 3D web applications** with custom GLSL shaders and procedural Web Audio.

[Launch Studio](#launch-the-interactive-studio) · [Monorepo Architecture](#monorepo-architecture) · [Measured Results](#measured-results) · [Bundled Trained RL & Training](#train-and-evaluate-rl-policies) · [v0 Research Baseline](#v0-headless-research-baseline)

[![Flight replay showing the simulated PID controller at the start of a 3.5-second descent](docs/simulation-replay.png)](apps/viewer/README.md)

## Monorepo Architecture

APOGEE organizes aerospace physics, propulsion, sensor fusion, forensics, vehicle design, optimal guidance, RL control, and 3D UI primitives into **10 reusable packages** under `packages/` that power **8 interactive applications** under `apps/`, while preserving 100% backward compatibility with the original v0 research environment (`Apogee/RocketLanding-v0` and Telemetry v1).

### Reusable Packages (`packages/`)

| Package | Import / Scope | Responsibilities |
| --- | --- | --- |
| [`packages/material`](packages/material/README.md) | `apogee_material` | Real SI material database (`al_li_2195`, `steel_304l`, `carbon_composite`, `inconel_718`, `ti_6al_4v`, `lox`, `rp1`, `ch4`) with density, structural yield strength (`yield_strength_mpa`), thermal conductivity/specific heat/emissivity, APOGEE Mk-II 12 m booster geometry, multi-engine cluster presets (`1_engine`, `3_engine`, `9_engine_octaweb`), and exact analytical inertia primitives. |
| [`packages/aerodynamics`](packages/aerodynamics/README.md) | `apogee_aerodynamics` | Earth, Mars, and Moon ISA atmospheres, transonic/supersonic Mach-dependent drag rise, Sutton-Graves convective aero-heating ($\dot{q} = k \sqrt{\rho / R_n} v^3$), boundary-layer 3D wind shear + seeded Ornstein-Uhlenbeck gusts + live `inject_gust()` impulses, CoP-CoM drag/lift/pitching-moment forces, grid-fin stabilization, and ground-effect pressure recovery. |
| [`packages/propulsion`](packages/propulsion/README.md) | `apogee_propulsion` | Multi-engine liquid cluster (`EngineClusterModel` for 1/3/9 Octaweb with per-engine ignition spool-up/tail-off, `kill_engine(idx)` off-center asymmetric torque $\sum (\vec{r}_i - \vec{r}_{\mathrm{CoM}}) \times \vec{F}_i$, isentropic $P_c$/$P_e$/`pressure_ratio` expansion), NASA SP-106 2-axis baffled LOX/RP-1 & LOX/CH4 `PropellantSloshModel` (lateral CoM shift & reaction forces/torques), and `ThermalAndLoadModel` (hull skin & radiative Inconel nozzle temperatures, axial/lateral G-loads, von Mises stress vs yield strength, leg hydraulic damper stroke). |
| [`packages/physics`](packages/physics/README.md) | `apogee_physics` | Dynamic 3D liquid-column + slosh CoM/Parallel Axis Theorem inertia with live MuJoCo `mj_setConst` coupled mass-matrix sync, inverse-square gravity $g(h) = g_0 (R / (R + h))^2$, cluster propulsion facade, and `DroneshipMotionModel` multi-harmonic ocean swell kinematics (heave ±0.8 m, pitch ±3.5°, roll ±4.5°) synced directly to the MuJoCo mocap landing deck. |
| [`packages/navigation`](packages/navigation/README.md) | `apogee_navigation` | Flight-grade 6-DOF `SensorSuite` (seeded IMU accelerometer/gyroscope with random-walk bias drift + `imu_spike` fault, tilt-dependent radar altimeter with extreme-tilt dropout, latency-buffered GPS/optical pad beacon with `gps_blackout` fault, barometric altimeter) and 15-state Error-State Extended Kalman Filter (`NavigationEKF`: pos/vel/att-err/accel-bias/gyro-bias + 3D wind observer, Joseph-form symmetric PSD covariance update, Mahalanobis $\chi^2$ innovation gating, and closed-loop 22-dim `to_observation()`). |
| [`packages/telemetry`](packages/telemetry/README.md) | `apogee_telemetry` | Post-flight Physics Conservation & Forensics engine (`analyze_flight`, `export_csv`): exact Rocket Equation $\Delta v$ loss decomposition (`gravity_loss_mps`, `drag_loss_mps`, `steering_loss_mps`, `net_velocity_change_mps`, `conservation_residual_mps`), mass conservation audit, envelope & EKF RMSE extremes, timestamped anomaly & root-cause detector (`propellant_exhaustion`, `tvc_saturation`, `structural_overstress`, `thermal_limit`, `hard_touchdown`, `excessive_tilt`, `gps_blackout`, `ekf_divergence`), and composite A+..F mission grading. |
| [`packages/vehicle_lab`](packages/vehicle_lab/README.md) | `apogee_vehicle_lab` | Parametric rocket CAD & structural architect (`CustomVehicleParams`, `design_vehicle`, `build_custom_vehicle_spec`) with real LOX/RP-1 Kerolox vs LOX/CH4 Methalox propellant densities & $I_{sp}$, exact component mass breakdown, CoM/CoP static stability margin, Tsiolkovsky $\Delta v$, and structural bending safety factor; plus seeded `run_monte_carlo` dispersion engine computing **CEP50**, **CEP90**, rotated **95% confidence landing error ellipse**, fuel/touchdown percentiles, and failure taxonomy. |
| [`packages/guidance`](packages/guidance/README.md) | `apogee_guidance` | Reusable optimal powered-descent guidance: `GFOLDGuidance` minimum-fuel free-final-time 3D trajectory optimizer (`plan_trajectory`) and closed-loop tracker respecting thrust bounds, tilt cone, glide-slope corridor, wind feedforward, and moving pads; plus `AdaptiveMPCController` (finite-horizon discrete LQR with moving-pad preview, slosh CoM torque cancellation, and engine-out thrust/torque observer). |
| [`packages/control`](packages/control/README.md) | `apogee_control` | Physics-aware cascaded TVC/RCS `RealisticAutopilot` (moving pad, slosh, and engine-out aware), Stable-Baselines3 RL training pipeline (`PPO`/`SAC`/`TD3` with BC+DAgger warm-start, `VecNormalize`, multi-condition domain randomization, SHA-256 checkpoints, bundled `models/rl_landing_ppo/` auto-discovery), and stdlib 8-app HTTP simulation/CAD/forensics/Monte Carlo/guidance/arena/RL server. |
| [`packages/ui`](packages/ui/README.md) | `@apogee/ui` | Shared Three.js WebGL2 aerospace graphics & audio library: custom GLSL shaders (`shaders.js`: **Kerolox amber-gold vs Methalox Raptor blue-violet Mach-diamond** exhaust plumes, reentry ionized plasma sheath, Gerstner ocean waves, stadium floodlight cones), procedural Web Audio synthesizer (`audio.js`), live **parametric CAD morphing PBR rocket** (`setVehicleGeometry`) with animated 3D tank slosh cutaway & ghost liveries, **EKF 3σ uncertainty ellipsoid**, G-FOLD trajectory & glide-slope vectors, shared engineering SVG charts (donut, $\Delta v$ waterfall, Monte Carlo CEP ellipse, FDR strip charts), unified 8-app switcher HUD, and standalone offline 6-DOF/CAD/forensics/Monte Carlo solvers. |

### Interactive Web Applications (`apps/`)

| Application | Route (`apogee.server`) | Description |
| --- | --- | --- |
| [`apps/apogee`](apps/apogee/README.md) | `/apogee/` (and `/`) | Flagship 3D Aerospace Simulation Studio — Earth Pad, Offshore ASDS Drone Ship, Mid-Flight Engine-Out, High-Altitude Reentry Burn, Mars, and Lunar presets; **Kerolox / Methalox** plume chemistry; **Closed-Loop EKF Navigation mode** with live **3σ Uncertainty Ellipsoid** & **GPS Blackout** fault injection; custom Vehicle Lab query import; Trained RL (PPO), G-FOLD Optimal, Adaptive MPC, Autopilot, Manual (`WASDQE+Shift/Ctrl`), and Replay policies; Day/Golden Hour/Night floodlights; 1/3/9 engine clusters; live **Kill Engine** & **Crosswind Gust** faults; Web Audio & 4 cameras. |
| [`apps/vehicle-lab`](apps/vehicle-lab/README.md) | `/vehicle-lab/` | Parametric 3D Rocket CAD & Structural Architect — live morphing 3D PBR booster controlled by Hull Length (6–24 m), Radius (0.3–1.4 m), Wall Thickness (2–12 mm), Leg Span, Grid Fin Area, Expansion Ratio, Propellant Fill, Material (`Al-Li 2195`/`304L`/`Carbon`), Propellant (`Kerolox`/`Methalox`), Engine Cluster (`1`/`3`/`9`), Planet, and Preset Templates (`APOGEE Mk-II`, `Heavy Octaweb`, `Starship Methalox`, `Lunar Hopper`); **Static Fire Plume Test** (Kerolox vs Methalox blue-violet Mach diamonds), X-Ray cutaway, CoM/CoP overlay, Mass Breakdown Donut SVG, TWR/Tsiolkovsky $\Delta v$/Static Margin/Safety Factor/Inertia sheet, and **"Test Fly in APOGEE Simulator →"** handoff. |
| [`apps/flight-forensics`](apps/flight-forensics/README.md) | `/flight-forensics/` | Post-Flight Forensics, Black-Box FDR & Monte Carlo CEP Analyzer — dual-tab engineering workstation: **Flight Forensics & FDR** (Mission Grade `A+..F`, Rocket Equation $\Delta v$ Loss Waterfall SVG, Mass Conservation/Thermal/Stress/Slosh/EKF RMSE audit cards, timestamped Anomaly Timeline, synchronized 4-channel FDR strip charts + 3D replay, CSV/JSON export) and **Monte Carlo Dispersion Lab** (CEP50/CEP90 + rotated 95% Error Ellipse pad bullseye, fuel/touchdown histograms, failure root-cause table, click-trial 3D preview). |
| [`apps/fleet-arena`](apps/fleet-arena/README.md) | `/fleet-arena/` | Head-to-Head Multi-Policy 3D Comparison Arena — races **Trained RL (Cyan)** vs **G-FOLD Optimal (Amber)** vs **Autopilot (Emerald)** simultaneously on the exact same scenario, wind, and seed (`windy`, `droneship`, `engine_out`, `mars`, `moon`) with ghost/solid 3D liveries, synchronized trails & scrubber, touchdown bullseye, and comparative scorecard + winner badge. |
| [`apps/mission-planner`](apps/mission-planner/README.md) | `/mission-planner/` | 3D G-FOLD Powered-Descent Trajectory Optimizer & Mission Designer — tune initial state, planet, fixed/droneship pad, engine cluster, hull material, propellant load, and glide-slope angle; scrub the 3D booster along the fuel-optimal corridor with live SVG flight profiles (Alt vs Downrange, Velocity, Thrust & G-Load, Max-Q) and launch directly into `/apogee/` via URL handoff. |
| [`apps/wind-tunnel`](apps/wind-tunnel/README.md) | `/wind-tunnel/` | Interactive 3D Aerodynamics, Thermal & Materials Lab — booster mounted on a 3D test rig with Material, Propellant Fill %, Engine Cluster, AoA, Airspeed, Altitude, and Grid-Fin sliders; live CoM/CoP static stability margin, Sutton-Graves aero-heating, von Mises bending stress ratio, 3D streamlines, and real-time SVG $C_D/C_L$ polar charts. |
| [`apps/rl-lab`](apps/rl-lab/README.md) | `/rl-lab/` | Interactive RL Training & Evaluation Lab — configure and launch PPO/SAC/TD3 jobs against `Apogee/RealisticRocketLanding-v1`, monitor live SVG reward & landing-rate curves, benchmark RL vs Autopilot/G-FOLD/MPC, inspect touchdown dispersion bullseyes, and jump straight into Fleet Arena. |
| [`apps/viewer`](apps/viewer/README.md) | `/viewer/` | Standalone Mission Control & Flight Replay Viewer supporting both Telemetry v1 (`pid-debug-v1.json`) and Telemetry v2 (`realistic-demo-v2.json`, including moving `pad` poses, EKF navigation channels, and multi-engine/thermal/slosh telemetry), plus standalone live 6-DOF mode. |

## Launch the Interactive Studio

Requirements: Python 3.12 with `uv`, and Node 22+ with `pnpm 10.28.2`.

```sh
# 1. Install locked Python and Three.js dependencies
uv sync --locked --extra sim --extra train --extra dev
pnpm --dir apps/viewer install --frozen-lockfile

# 2. Build all eight static web applications
pnpm --dir apps/viewer build
node apps/apogee/build.js
node apps/vehicle-lab/build.js
node apps/flight-forensics/build.js
node apps/fleet-arena/build.js
node apps/mission-planner/build.js
node apps/wind-tunnel/build.js
node apps/rl-lab/build.js

# 3. Start the live MuJoCo + EKF + RL + G-FOLD 8-app studio server
uv run --locked python -m apogee.server --host 127.0.0.1 --port 8080
```

Open `http://127.0.0.1:8080/` to launch **APOGEE Sim**, and use the unified top **App Switcher** bar to move seamlessly between **APOGEE Sim** (`/apogee/`), **Vehicle Lab** (`/vehicle-lab/`), **Forensics** (`/flight-forensics/`), **Fleet Arena** (`/fleet-arena/`), **Mission Planner** (`/mission-planner/`), **Wind Tunnel** (`/wind-tunnel/`), **RL Lab** (`/rl-lab/`), and **Replay** (`/viewer/`).

> Every web app also runs completely standalone via `@apogee/ui`'s client-side 6-DOF physics, EKF estimator, Vehicle Architect, Flight Forensics, Monte Carlo CEP, G-FOLD planner, droneship waves, and arena fallback if served statically without the Python backend.

### Server API Endpoints (`apogee.server`)

- Static apps: `/` (redirects to `/apogee/`), `/apogee/`, `/vehicle-lab/`, `/flight-forensics/`, `/fleet-arena/`, `/mission-planner/`, `/wind-tunnel/`, `/rl-lab/`, `/viewer/`
- Live simulation, EKF & faults: `GET /api/scenarios`, `POST /api/sim/start` & `POST /api/sim/reset` (supports `use_ekf` and `propellant_type`), `POST /api/sim/step`, `POST /api/sim/rollout`, `POST /api/sim/fault` (`engine_out` / `gust_impulse`), `POST /api/sim/sensor_fault` (`gps_blackout` / `imu_spike` / `restore`), `POST /api/sim/evaluate`, `GET /api/sim/telemetry`
- Vehicle CAD, Forensics & Monte Carlo: `POST /api/vehicle/design`, `POST /api/forensics/analyze` (Telemetry v2 JSON, `{recording}`, or active `{session_id}`), `POST /api/montecarlo/run`
- Guidance & multi-policy arena: `POST /api/guidance/trajectory` (`GFOLDGuidance.plan_trajectory`), `POST /api/arena/compare` (synchronized multi-policy Telemetry v2 trajectories + scorecard)
- Training & aerodynamics: `POST /api/train/start`, `GET /api/train/status`, `GET /api/aerodynamics/analyze`, `GET /api/materials`

### Bundled Demo Recordings & Trained RL Checkpoint

- `models/rl_landing_ppo/` — Self-contained, SHA-256-verified, **universal pure direct-PPO neural landing policy** (`175.6 KB` checkpoint; `242.6 KB` directory total: `[64, 64]` MLP `model.zip`, `vecnormalize.pkl`, `manifest.json`, `benchmark.json`) trained on CPU with broadened multi-condition domain randomization (wind `0..8 m/s`, turbulence `0..0.45`, EKF-scale observation jitter, and moving droneship decks) and auto-discovered by `apogee.server` for `policy="rl"`.
- `apps/viewer/realistic-demo-v2.json` — Telemetry v2 recording of `Apogee/RealisticRocketLanding-v1` (APOGEE Mk-II Al-Li 2195 booster, windy Earth descent, seed 42): 18.92 s controlled touchdown (`landed` at `[0.02, 0.17, 7.23] m`, mass-conserving burn `3430.2 -> 3210.0 kg`, live CoM shift `-0.916 -> -0.955 m`, Forensics Grade **A+ / 98.5**, total $\Delta v = 189.21$ m/s).
- `apps/viewer/pid-debug-v1.json` — Original Telemetry v1 debug recording (kept intact for v0/v1 contract verification).

## Measured Results

### Phase 3 Universal Direct-RL & Multi-Policy Benchmark (`Apogee/RealisticRocketLanding-v1`)

Measured on live MuJoCo `Apogee/RealisticRocketLanding-v1` with propellant slosh, dynamic mass/CoM/inertia sync, and 3D wind gusts (Al-Li 2195, Earth) and recorded in [`models/rl_landing_ppo/benchmark.json`](models/rl_landing_ppo/benchmark.json) (schema v3):

#### 1. Standard Windy Held-Out Suite (`5000..5019`, 5.0 m/s wind, 0.30 turbulence)

| Policy | Mode | Landed | Mean Radial Error | Mean Touchdown \|vz\| | Mean Touchdown Tilt | Mean Fuel Remaining | Mean Reward |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Bundled RL (`models/rl_landing_ppo`)** | Direct PPO `[64, 64]` (no autopilot fallback) | **20 / 20 (100%)** | **0.49 m** | **0.11 m/s** | 1.47° | 70.4% | **229.0** |
| **G-FOLD (`GFOLDGuidance`)** | Minimum-fuel optimal descent | **20 / 20 (100%)** | 0.70 m | 0.20 m/s | 1.05° | **71.2%** | 225.3 |
| **Adaptive MPC (`AdaptiveMPCController`)** | Finite-horizon discrete LQR + observer | **20 / 20 (100%)** | 0.57 m | 0.14 m/s | 0.91° | 69.1% | 228.1 |
| **Autopilot (`RealisticAutopilot`)** | Cascaded gain-scheduled TVC/RCS | **20 / 20 (100%)** | 0.45 m | 0.11 m/s | 0.76° | 68.6% | 229.9 |

#### 2. Universal Generalization Suites (Unseen Seeds `6000..6019`)

| Benchmark Suite | Policy | Landed | Mean Radial Error | Mean Touchdown \|vz\| | Mean Fuel Remaining |
| --- | --- | ---: | ---: | ---: | ---: |
| **Hard Windy (`6000..6019`)** | **Bundled Direct-RL PPO** | **19 / 20 (95%)** | 1.48 m | 0.61 m/s | **70.3%** |
| **Hard Windy (`6000..6019`)** | G-FOLD / MPC / Autopilot | 95% / 100% / 100% | 0.57 / 0.55 / 0.41 m | 0.16 / 0.11 / 0.06 m/s | 72.4% / 70.0% / 69.4% |
| **Noisy Sensors (`6000..6009`)** | **Bundled Direct-RL PPO** | **10 / 10 (100%)** | **0.55 m** | **0.13 m/s** | **73.1%** |
| **Offshore Droneship (`6000..6009`, 5.5 m/s wind)** | **Bundled Direct-RL PPO** | **10 / 10 (100%)** | **0.75 m** | **0.31 m/s** | **72.4%** |
| **Closed-Loop ES-EKF (`use_ekf=True`, `6000..6004`, verifier audit)** | **Bundled Direct-RL PPO** | **5 / 5 (100%)** | **1.14 m** | — | **70.6%** |

### Closed-Loop ES-EKF Navigation, Forensics & Advanced Scenarios

Verified in live MuJoCo CI across all flight regimes:
- **Closed-loop 15-state ES-EKF (`use_ekf=True`)**: lands cleanly through mid-flight `gps_blackout` + `imu_spike` faults (`0.089 m` mean position error on seed 777 windy descent, strictly symmetric PD Joseph-form covariance `max_asym=0.0`, `min_eig > 0`, 6/6 injected IMU spikes rejected by Mahalanobis $\chi^2$ gating).
- **Flight Forensics (`apogee_telemetry.analyze_flight`)**: audits `apps/viewer/realistic-demo-v2.json` with exact Rocket Equation $\Delta v = 189.21$ m/s (`gravity=179.64`, `drag=4.20`, `steering=3.22`, `residual=0.32` m/s), `mass_audit.conserved=True`, and Mission Grade `A+` (98.5/100).
- **Monte Carlo Dispersion (`apogee_vehicle_lab.run_monte_carlo`)**: verified on live MuJoCo `droneship` + `gfold` (`100%` landed, `CEP50=0.665 m`, `CEP90=0.883 m`) and parametric Kerolox vs Methalox custom vehicles.
- **Multi-Regime Scenarios**: `debug`, `windy`, `hover_slam`, `droneship` (moving ASDS barge), `engine_out` (1/3/9 Octaweb asymmetric torque), `reentry_burn` (Sutton-Graves aero-heating), `sensor_noisy`, `mars`, and `moon`.

### Original v0 Fixed Grid (`Apogee/RocketLanding-v0`)

| Policy | Landed | Crashed | Out of bounds | Timed out |
| --- | ---: | ---: | ---: | ---: |
| [Uniform random](src/apogee/evaluation/benchmark.md) | 0 | 36 | 0 | 0 |
| [PID descent](src/apogee/evaluation/pid.md) | 20 | 16 | 0 | 0 |
| [PPO, 100,000 interactions, seed 42](src/apogee/training/offpolicy.md#longer-ppo-check) | 0 | 0 | 33 | 3 |

## Train and Evaluate RL Policies

Load and run the bundled trained PPO policy directly in Python (including closed-loop ES-EKF navigation):

```python
import gymnasium as gym
import apogee.envs  # noqa: F401
from apogee_control import load_realistic_policy

policy = load_realistic_policy("models/rl_landing_ppo")
with gym.make("Apogee/RealisticRocketLanding-v1") as env:
    obs, info = env.reset(seed=5000, options={"scenario": "windy", "use_ekf": True})
    done = False
    while not done:
        action = policy(obs, info)
        obs, reward, term, trunc, info = env.step(action)
        done = term or trunc
    print(info["outcome"], info["physics"]["ekf_pos_error_m"])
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

You can also launch, monitor, and benchmark RL runs directly from **RL Lab** (`/rl-lab/`), design custom boosters in **Vehicle Lab** (`/vehicle-lab/`), audit post-flight $\Delta v$ & Monte Carlo dispersions in **Forensics** (`/flight-forensics/`), or race policies head-to-head in **Fleet Arena** (`/fleet-arena/`).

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
node apps/vehicle-lab/build.js
node apps/flight-forensics/build.js
node apps/fleet-arena/build.js
node apps/mission-planner/build.js
node apps/wind-tunnel/build.js
node apps/rl-lab/build.js
node --test tests/apps/apps.test.mjs
```

See [development checks](docs/development.md), [CI workflow](.github/workflows/ci.yml), and [telemetry contract](docs/telemetry/v1.md).
