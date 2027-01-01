# APOGEE

APOGEE is a CPU-first **3D rocket landing physics, full 6-phase orbital staging, Mechazilla catch-tower arrest, Falcon-Heavy dual-booster landing, closed-loop ES-EKF navigation, optimal powered-descent guidance, parametric vehicle CAD, flight forensics, multi-algorithm RL Zoo (PPO + SAC + TD3) with neural policy X-Ray interpretability, and interactive aerospace simulation** monorepo.
MuJoCo advances rigid-body contact and coupled mass-matrix dynamics across fixed pads, heaving/pitching offshore drone ships, articulated steel catch towers, and dual landing zones (`LZ-1` / `LZ-2`). **Twelve modular Python and WebGL2 packages** model real material strengths/densities, multi-engine Kerolox/Methalox clusters with mid-flight engine-out faults, 2-axis baffled propellant slosh, Sutton-Graves convective aero-heating, exact momentum-conserving Stage 2 separation, a **15-state Error-State Extended Kalman Filter (ES-EKF)** with Mahalanobis fault gating, **Rocket Equation $\Delta v$ loss & mass conservation forensics**, **parametric vehicle CAD & Monte Carlo CEP dispersion analysis**, G-FOLD minimum-fuel trajectory optimization, Adaptive MPC, **Neural Policy X-Ray** (PyTorch hidden activations & exact autograd Jacobian saliency), and a bundled **pure-neural RL Zoo** (`models/rl_landing_ppo/`, `models/rl_landing_sac/`, `models/rl_landing_td3/`), powering **ten interactive 3D web applications** with custom GLSL shaders, procedural Web Audio, and zero-polling **Server-Sent Events (SSE)** live telemetry streaming.

[Launch Studio](#launch-the-interactive-studio) · [Monorepo Architecture](#monorepo-architecture) · [Measured Results](#measured-results) · [Bundled RL Zoo & Training](#train-and-evaluate-rl-policies) · [v0 Research Baseline](#v0-headless-research-baseline)

[![Flight replay showing the simulated PID controller at the start of a 3.5-second descent](docs/simulation-replay.png)](apps/viewer/README.md)

## Monorepo Architecture

APOGEE organizes aerospace physics, orbital staging, catch-tower/dual-booster missions, propulsion, sensor fusion, forensics, vehicle design, optimal guidance, multi-algorithm RL control & interpretability, and 3D UI primitives into **12 reusable packages** under `packages/` that power **10 interactive applications** under `apps/`, while preserving 100% backward compatibility with the original v0 research environment (`Apogee/RocketLanding-v0` and Telemetry v1).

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
| [`packages/staging`](packages/staging/README.md) | `apogee_staging` | Full 6-phase orbital booster mission engine (`FullMissionConfig`, `apply_stage_separation_impulse`, `run_full_mission`): pad liftoff, gravity turn & Max-Q, MECO & momentum-conserving Stage 2 pneumatic separation ($m_1 \Delta v_1 + m_2 \Delta v_2 = 0$) with Stage 2 vacuum ignition & orbital apogee climb, 180° cold-gas RCS flip, boostback burn, ballistic coast, supersonic Sutton-Graves entry burn, and powered RTLS/droneship/tower landing. |
| [`packages/catch_tower`](packages/catch_tower/README.md) | `apogee_catch_tower` | Articulated **Mechazilla Catch-Tower** environment (`CatchTowerEnv` registered as `Apogee/CatchTowerLanding-v1`, `CatchTowerAutopilot`, `run_catch_tower_mission`) catching a legless booster mid-air at `z = 16 m` with hydraulic pin-load arrest limits; plus **Falcon-Heavy Dual-Booster Synchronized Landing** (`DualBoosterEnv` registered as `Apogee/DualBoosterLanding-v1`, `DualBoosterCoordinator`, `run_dual_booster_mission`) landing twin 6-DOF boosters onto `LZ-1` (`-14 m`) and `LZ-2` (`+14 m`) with inverse-square exhaust plume cross-wash coupling and separation safety monitoring. |
| [`packages/control`](packages/control/README.md) | `apogee_control` | Physics-aware cascaded TVC/RCS `RealisticAutopilot`, **Multi-Algorithm RL Zoo** (`rl_zoo.py`: `load_zoo_policy` for `rl_ppo`/`rl_sac`/`rl_td3`, pure direct neural training & OOD benchmark runner), **Neural Policy X-Ray** (`policy_xray.py`: `inspect_policy_step` PyTorch forward hooks capturing 64-neuron hidden activations + exact autograd $4 \times 22$ Jacobian saliency $\partial a_j / \partial s_i$), and stdlib **10-app HTTP + SSE streaming server** (`server.py`). |
| [`packages/ui`](packages/ui/README.md) | `@apogee/ui` | Shared Three.js WebGL2 aerospace graphics & audio library: custom GLSL shaders (`shaders.js`: Kerolox amber-gold vs Methalox blue-violet Mach-diamond plumes, reentry plasma sheath, Gerstner ocean waves, floodlights), procedural Web Audio (`audio.js`), **32 m PBR steel-lattice Mechazilla Catch Tower** (`tower_mesh.js`) with articulating hydraulic chopsticks, **separable Stage 2 + fairing + vacuum plume** (`stage2_mesh.js`), live parametric CAD morphing PBR rocket (`rocket_mesh.js`), EKF 3σ ellipsoid, **Neural Policy X-Ray SVG charts** (MLP network graph, $4 \times 22$ Jacobian saliency heatmap, OOD stress frontier), unified single-row 10-app switcher HUD, and standalone offline solvers for all 10 apps. |

### Interactive Web Applications (`apps/`)

| Application | Route (`apogee.server`) | Description |
| --- | --- | --- |
| [`apps/apogee`](apps/apogee/README.md) | `/apogee/` (and `/`) | Flagship 3D Aerospace Simulation Studio — Earth Pad, Offshore ASDS Drone Ship, Mid-Flight Engine-Out, High-Altitude Reentry Burn, Mars, and Lunar presets; **Live SSE Telemetry Streaming** (`EventSource` to `/api/sim/stream` with live Hz badge & fallback); **RL Zoo selector** (**RL PPO**, **RL SAC**, **RL TD3**), G-FOLD Optimal, Adaptive MPC, Autopilot, Manual (`WASDQE+Shift/Ctrl`), and Replay; Kerolox/Methalox plumes; closed-loop ES-EKF with 3σ ellipsoid & GPS Blackout / Engine-Out / Gust faults; Day/Golden Hour/Night & Web Audio. |
| [`apps/launch-tower`](apps/launch-tower/README.md) | `/launch-tower/` | Orbital Staging, Mechazilla Catch & Dual-Booster 3D Mission Center — 3-mode aerospace showcase: **Full Orbital Mission** (6-phase stepper `ASCENT → SEP → FLIP → COAST → ENTRY → LAND`, Stage 2 vacuum separation & climb, reentry plasma glow), **Mechazilla Catch** (32 m steel lattice tower + articulating chopsticks clamping a legless booster at `z = 16 m` with live Pin Load kN & Arm Gap HUD), and **Dual-Booster Sync** (twin PBR boosters descending simultaneously onto `LZ-1` & `LZ-2` with dual plumes, cross-wash coupling & separation readout). |
| [`apps/policy-xray`](apps/policy-xray/README.md) | `/policy-xray/` | Neural RL Policy X-Ray & Multi-Algorithm Zoo Studio — live 3D flight viewport running pure-neural **PPO**, **SAC**, or **TD3** alongside real-time animated **MLP Activation Graph** (`22 → 64 → 64 → 4` firing neurons), **$4 \times 22$ Jacobian Input Saliency Heatmap** & grouped physical attribution (Position, Velocity, Attitude, AngVel, Fuel/CoM, Wind, Dynamic Pressure/AGL), plus measured **RL Zoo Benchmark & OOD Stress Frontier** curves (Wind 0–16 m/s, Tilt 0–30°, Earth/Mars/Moon). |
| [`apps/vehicle-lab`](apps/vehicle-lab/README.md) | `/vehicle-lab/` | Parametric 3D Rocket CAD & Structural Architect — live morphing 3D PBR booster (Hull Length, Radius, Wall Thickness, Leg Span, Grid Fins, Expansion Ratio, Propellant Fill, Material, Kerolox/Methalox, 1/3/9 Engines, Planet, Preset Templates); Static Fire Plume Test, X-Ray cutaway, CoM/CoP overlay, Mass Breakdown Donut SVG, Tsiolkovsky $\Delta v$/Static Margin/Safety Factor sheet, and **"Test Fly in APOGEE Simulator →"** handoff. |
| [`apps/flight-forensics`](apps/flight-forensics/README.md) | `/flight-forensics/` | Post-Flight Forensics, Black-Box FDR & Monte Carlo CEP Analyzer — **Flight Forensics & FDR** (Mission Grade `A+..F`, Rocket Equation $\Delta v$ Loss Waterfall SVG, Mass Conservation/Thermal/Stress/Slosh/EKF RMSE audits, Anomaly Timeline, 4-channel FDR strip charts + 3D replay, CSV/JSON export) and **Monte Carlo Dispersion Lab** (CEP50/CEP90 + rotated 95% Error Ellipse bullseye, histograms, failure taxonomy). |
| [`apps/fleet-arena`](apps/fleet-arena/README.md) | `/fleet-arena/` | Head-to-Head Multi-Policy 3D Comparison Arena — races selectable RL Zoo & classical policies (**RL PPO**, **RL SAC**, **RL TD3**, **G-FOLD**, **MPC**, **Autopilot**) simultaneously on the exact same scenario, wind, and seed (`windy`, `droneship`, `engine_out`, `mars`, `moon`) with ghost/solid liveries, synchronized scrubber, touchdown bullseye, and winner scorecard. |
| [`apps/mission-planner`](apps/mission-planner/README.md) | `/mission-planner/` | 3D G-FOLD Powered-Descent Trajectory Optimizer & Mission Designer — tune initial state, planet, fixed/droneship pad, engine cluster, material, propellant load, and glide-slope angle; scrub the 3D booster along the fuel-optimal corridor with live SVG flight profiles and launch directly into `/apogee/`. |
| [`apps/wind-tunnel`](apps/wind-tunnel/README.md) | `/wind-tunnel/` | Interactive 3D Aerodynamics, Thermal & Materials Lab — booster mounted on a 3D test rig with Material, Propellant Fill %, Engine Cluster, AoA, Airspeed, Altitude, and Grid-Fin sliders; live CoM/CoP static stability margin, Sutton-Graves aero-heating, von Mises bending stress ratio, 3D streamlines, and real-time SVG $C_D/C_L$ polar charts. |
| [`apps/rl-lab`](apps/rl-lab/README.md) | `/rl-lab/` | Interactive RL Training & Evaluation Lab — configure and launch PPO/SAC/TD3 jobs against `Apogee/RealisticRocketLanding-v1`, monitor live SVG reward & landing-rate curves, benchmark RL vs Autopilot/G-FOLD/MPC, inspect touchdown dispersion bullseyes, and jump straight into Fleet Arena. |
| [`apps/viewer`](apps/viewer/README.md) | `/viewer/` | Standalone Mission Control & Flight Replay Viewer supporting both Telemetry v1 (`pid-debug-v1.json`) and Telemetry v2 (`realistic-demo-v2.json`, including moving `pad` poses, EKF navigation channels, and multi-engine/thermal/slosh telemetry), plus standalone live 6-DOF mode. |

## Launch the Interactive Studio

Requirements: Python 3.12 with `uv`, and Node 22+ with `pnpm 10.28.2`.

```sh
# 1. Install locked Python and Three.js dependencies
uv sync --locked --reinstall-package apogee-rl --extra sim --extra train --extra dev
pnpm --dir apps/viewer install --frozen-lockfile

# 2. Build all ten static web applications
pnpm --dir apps/viewer build
node apps/apogee/build.js
node apps/launch-tower/build.js
node apps/policy-xray/build.js
node apps/vehicle-lab/build.js
node apps/flight-forensics/build.js
node apps/fleet-arena/build.js
node apps/mission-planner/build.js
node apps/wind-tunnel/build.js
node apps/rl-lab/build.js

# 3. Start the live MuJoCo + SSE + RL Zoo + Orbital/Catch 10-app studio server
uv run --locked python -m apogee.server --host 127.0.0.1 --port 8080
```

Open `http://127.0.0.1:8080/` to launch **APOGEE**, and use the responsive single-row top **App Switcher** bar to move seamlessly across all 10 apps: **APOGEE** (`/apogee/`), **Tower & Launch** (`/launch-tower/`), **Policy X-Ray** (`/policy-xray/`), **Vehicle Lab** (`/vehicle-lab/`), **Forensics** (`/flight-forensics/`), **Fleet Arena** (`/fleet-arena/`), **Planner** (`/mission-planner/`), **Wind Tunnel** (`/wind-tunnel/`), **RL Lab** (`/rl-lab/`), and **Replay** (`/viewer/`).

> Every web app also runs completely standalone via `@apogee/ui`'s client-side 6-DOF physics, Orbital Staging, Mechazilla Catch, Dual-Booster, Policy X-Ray, EKF estimator, Vehicle Architect, Flight Forensics, Monte Carlo CEP, and G-FOLD fallbacks if served statically without the Python backend.

### Server API Endpoints (`apogee.server`)

- Static apps (10 routes): `/` (redirects to `/apogee/`), `/apogee/`, `/launch-tower/`, `/policy-xray/`, `/vehicle-lab/`, `/flight-forensics/`, `/fleet-arena/`, `/mission-planner/`, `/wind-tunnel/`, `/rl-lab/`, `/viewer/`
- Live simulation, SSE streaming, EKF & faults: `GET /api/scenarios`, `POST /api/sim/start` & `POST /api/sim/reset` (supports `rl_ppo`/`rl_sac`/`rl_td3`, `use_ekf`, `propellant_type`), `POST /api/sim/step`, `GET /api/sim/stream?session_id=...&hz=20&max_frames=600` (**zero-polling `text/event-stream` SSE**), `POST /api/sim/rollout`, `POST /api/sim/fault`, `POST /api/sim/sensor_fault`, `POST /api/sim/evaluate`, `GET /api/sim/telemetry`
- Orbital staging, Mechazilla catch & dual-booster: `POST /api/staging/run`, `POST /api/tower/catch`, `POST /api/dual/run`
- Neural Policy X-Ray & RL Zoo: `POST /api/xray/inspect` (PyTorch forward-hook activations + exact $4 \times 22$ autograd Jacobian), `GET /api/zoo/benchmark`
- Vehicle CAD, Forensics, Monte Carlo, Guidance, Arena & Aero: `POST /api/vehicle/design`, `POST /api/forensics/analyze`, `POST /api/montecarlo/run`, `POST /api/guidance/trajectory`, `POST /api/arena/compare`, `POST /api/train/start`, `GET /api/train/status`, `GET /api/aerodynamics/analyze`, `GET /api/materials`

### Bundled RL Zoo Checkpoints & Demo Recordings

- `models/rl_landing_ppo/` (`175.6 KB` checkpoint, pure direct `[64, 64]` PPO, `_autopilot=None`, SHA-256 verified)
- `models/rl_landing_sac/` (`267.4 KB` checkpoint, pure direct `[64, 64]` SAC, `_autopilot=None`, SHA-256 verified)
- `models/rl_landing_td3/` (`282.2 KB` checkpoint, pure direct `[64, 64]` TD3, `_autopilot=None`, SHA-256 verified)
- `models/rl_zoo_benchmark.json` — Measured 6-controller (`rl_ppo`, `rl_sac`, `rl_td3`, `gfold`, `mpc`, `autopilot`) evaluation + Wind/Tilt/Gravity OOD stress frontier curves.
- `apps/viewer/realistic-demo-v2.json` — Telemetry v2 recording (`Apogee/RealisticRocketLanding-v1`, Al-Li 2195, seed 42, 18.92 s touchdown, Forensics Grade **A+ / 98.5**).
- `apps/viewer/pid-debug-v1.json` — Original Telemetry v1 debug recording (kept intact for v0/v1 contract verification).

## Measured Results

### Phase 4 Multi-Algorithm RL Zoo & Classical Controller Benchmark (`Apogee/RealisticRocketLanding-v1`)

Measured on live MuJoCo `Apogee/RealisticRocketLanding-v1` with propellant slosh, dynamic mass/CoM/inertia sync, and 3D wind gusts, recorded in [`models/rl_zoo_benchmark.json`](models/rl_zoo_benchmark.json):

#### 1. Multi-Scenario Landing Rate & Radial Precision

| Policy | Architecture / Type | Windy (`5000..5019`) | Hard Windy (`6000..6019`) | EKF Noisy (`6000..6009`) | Offshore Droneship (`6000..6009`) |
| --- | --- | ---: | ---: | ---: | ---: |
| **RL PPO (`rl_ppo`)** | Direct `[64, 64]` PPO (`175.6 KB`, pure neural) | **100%** (0.49 m) | **100%** (0.95 m) | **90%** (0.78 m) | **90%** (0.94 m) |
| **RL SAC (`rl_sac`)** | Direct `[64, 64]` SAC (`267.4 KB`, pure neural) | **90%** (0.57 m) | **100%** (0.75 m) | **100%** (0.71 m) | 70% (0.85 m) |
| **RL TD3 (`rl_td3`)** | Direct `[64, 64]` TD3 (`282.2 KB`, pure neural) | **85%** (0.86 m) | 80% (0.96 m) | 80% (2.93 m) | **100%** (1.14 m) |
| **G-FOLD (`gfold`)** | Minimum-fuel optimal descent | **100%** (0.67 m) | **100%** (0.57 m) | 90% (0.62 m) | **100%** (0.66 m) |
| **Adaptive MPC (`mpc`)** | Finite-horizon discrete LQR + observer | **100%** (0.58 m) | **100%** (0.53 m) | 90% (0.57 m) | **100%** (0.55 m) |
| **Autopilot (`autopilot`)** | Cascaded gain-scheduled TVC/RCS | **100%** (0.45 m) | **100%** (0.40 m) | **100%** (0.47 m) | **100%** (0.65 m) |

#### 2. Out-of-Distribution (OOD) Stress Frontier Landing Rates

| Policy | Wind Sweep (`0 / 4 / 8 / 12 / 16 m/s`) | Initial Tilt Sweep (`0° / 10° / 20° / 30°`) | Gravity Transfer (`Earth / Mars / Moon`) |
| --- | --- | --- | --- |
| **RL PPO (`rl_ppo`)** | `100% / 80% / 100% / 80% / 60%` | `100% / 100% / 60% / 60%` | `100% / 0% / 20%` |
| **RL SAC (`rl_sac`)** | `100% / 80% / 100% / 100% / 100%` | `100% / 100% / 100% / 60%` | `100% / 0% / 0%` |
| **RL TD3 (`rl_td3`)** | `100% / 60% / 80% / 80% / 0%` | `80% / 100% / 80% / 80%` | `100% / 0% / 0%` |
| **G-FOLD / MPC / Autopilot** | G-FOLD & MPC `100%` across `0..16 m/s`; Autopilot `40%` at `16 m/s` | All three `100%` across `0..30°` | G-FOLD `100%` Earth/Mars; Autopilot `100%` Earth/Mars, `40%` Moon |

### Orbital Staging, Mechazilla Catch, Dual-Booster & X-Ray Audits

Verified in CI and independent verifier audits:
- **6-Phase Orbital Staging (`apogee_staging.run_full_mission`)**: exact pneumatic separation momentum conservation ($|m_1 \Delta v_1 + m_2 \Delta v_2| < 10^{-8}$ N·s at `4.0 m/s` relative impulse), `113 km` booster apogee, `56–61 kPa` Max-Q, `83–134 kW/m²` Sutton-Graves aero-heating, Stage 2 vacuum climb to `304.5 km` LEO apogee, and `< 0.01 m` RTLS/droneship/tower landing error.
- **Mechazilla Catch Tower (`Apogee/CatchTowerLanding-v1`)**: unseen windy audit (`5.5 m/s`, seed 101) caught legless booster cleanly at `z = 16.07 m` (`outcome="caught"`, `0.075 m` error, peak pin load `61.62 kN <= 186.21 kN` limit, chopsticks closing `0.65 -> 0.08 rad`).
- **Dual-Booster Synchronized Landing (`Apogee/DualBoosterLanding-v1`)**: unseen windy audit (`5.0 m/s`, seed 88, inverse-square exhaust plume cross-wash `215.83 N` peak) landed both boosters simultaneously onto `LZ-1` (`-14 m`, `0.29 m` error) & `LZ-2` (`+14 m`, `0.17 m` error) with `0.955 s` sync delta and `25.34 m` minimum separation (`> 6.0 m` safety floor).
- **Neural Policy X-Ray (`apogee_control.inspect_policy_step`)**: exact $4 \times 22$ PyTorch autograd Jacobian verified against central finite differences across PPO, SAC, and TD3 (`max_err <= 6.54e-4`) alongside live 64-dim MLP hidden activations.
- **Closed-loop ES-EKF (`use_ekf=True`), Flight Forensics & Monte Carlo**: ES-EKF lands through `gps_blackout` + `imu_spike` faults (`0.089 m` mean error, Joseph-form symmetric PD covariance, 6/6 IMU spikes gated); Forensics audits `realistic-demo-v2.json` with exact $\Delta v = 189.21$ m/s (`residual=0.32 m/s`, Grade `A+ / 98.5`); Monte Carlo computes `CEP50`/`CEP90` and rotated 95% confidence ellipses.

### Original v0 Fixed Grid (`Apogee/RocketLanding-v0`)

| Policy | Landed | Crashed | Out of bounds | Timed out |
| --- | ---: | ---: | ---: | ---: |
| [Uniform random](src/apogee/evaluation/benchmark.md) | 0 | 36 | 0 | 0 |
| [PID descent](src/apogee/evaluation/pid.md) | 20 | 16 | 0 | 0 |
| [PPO, 100,000 interactions, seed 42](src/apogee/training/offpolicy.md#longer-ppo-check) | 0 | 0 | 33 | 3 |

## Train and Evaluate RL Policies

Load and inspect any bundled RL Zoo policy (`rl_ppo`, `rl_sac`, `rl_td3`) directly in Python:

```python
import gymnasium as gym
import apogee.envs  # noqa: F401
from apogee_control import inspect_policy_step, load_zoo_policy

policy = load_zoo_policy("rl_sac")  # or "rl_ppo" / "rl_td3"
with gym.make("Apogee/RealisticRocketLanding-v1") as env:
    obs, info = env.reset(seed=5000, options={"scenario": "windy", "use_ekf": True})
    xray = inspect_policy_step(policy, obs)
    print("Group attribution:", xray["group_attribution"], "action:", xray["action"])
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

You can also launch, monitor, and inspect RL policies directly in **Policy X-Ray** (`/policy-xray/`), **RL Lab** (`/rl-lab/`), **Tower & Launch** (`/launch-tower/`), **Vehicle Lab** (`/vehicle-lab/`), **Forensics** (`/flight-forensics/`), and **Fleet Arena** (`/fleet-arena/`).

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
uv sync --locked --reinstall-package apogee-rl --extra sim --extra train --extra dev
uv run --locked ruff format --check .
uv run --locked ruff check .
uv run --locked pytest -q -rs
pnpm --dir apps/viewer test
pnpm --dir apps/viewer build
node apps/apogee/build.js
node apps/launch-tower/build.js
node apps/policy-xray/build.js
node apps/vehicle-lab/build.js
node apps/flight-forensics/build.js
node apps/fleet-arena/build.js
node apps/mission-planner/build.js
node apps/wind-tunnel/build.js
node apps/rl-lab/build.js
node --test tests/apps/apps.test.mjs
```

See [development checks](docs/development.md), [CI workflow](.github/workflows/ci.yml), and [telemetry contract](docs/telemetry/v1.md).
