# `@apogee/ui`

Reusable 3D aerospace visualization, custom GLSL shaders, procedural Web Audio, steel-lattice Mechazilla Catch Tower, separable Stage 2 + payload fairing, multi-planet & offshore drone ship environments, real-time GPU particle physics, EKF uncertainty & vector overlays, standalone 6-DOF/orbital/catch/dual-booster/X-Ray simulators, and engineering SVG HUD package shared across all 10 APOGEE web applications:

- `apps/apogee/` — Flagship 3D RL Rocket Landing Simulator Studio (with SSE 20Hz live streaming & RL Zoo)
- `apps/launch-tower/` — 3D Orbital Staging, Mechazilla Catch Tower & Dual-Booster Mission Center
- `apps/policy-xray/` — Neural RL Policy X-Ray Observatory & PPO/SAC/TD3 Zoo Workbench
- `apps/vehicle-lab/` — Parametric 3D Rocket CAD & Structural Architect
- `apps/flight-forensics/` — Post-Flight Forensics, Black-Box FDR & Monte Carlo CEP Analyzer
- `apps/fleet-arena/` — Head-to-Head Multi-Policy 3D Comparison Arena (PPO/SAC/TD3/G-FOLD/MPC)
- `apps/mission-planner/` — G-FOLD Powered-Descent Trajectory & Mission Designer
- `apps/wind-tunnel/` — 3D Aerodynamics & Material Wind-Tunnel Lab
- `apps/rl-lab/` — RL Training, Domain Randomization & Benchmark Studio
- `apps/viewer/` — Standalone Flight Telemetry Replay Viewer

## Modules (`src/`)

- `tower_mesh.js` — Photorealistic PBR 32 m steel-lattice Mechazilla Launch & Catch Tower (`createCatchTower`) with Orbital Launch Mount (OLM) ring, sliding rail carriage, 2 articulated hydraulic chopstick arms with cushion rails, warning beacons, and `.setArmState({ heightM, openAngleRad, clamping, pinLoadKn })`.
- `stage2_mesh.js` — Separable Upper Stage fuselage, two-half ogive payload fairing, wide radiative-cooled vacuum engine bell, and glowing custom GLSL vacuum plume (`createStage2Mesh`).
- `shaders.js` — Custom GLSL WebGL2 shaders: `createVolumetricPlumeMaterial` (Kerolox LOX/RP-1 & Methalox LOX/CH4 + vacuum expansion bell), `createReentryPlasmaMaterial`, `createGerstnerOceanMaterial`, and `createFloodlightConeMaterial`.
- `audio.js` — Pure Web Audio API procedural sound engine (`createRocketAudio`).
- `textures.js` — Procedural PBR canvas textures (`al_li_2195`, `steel_304l`, `carbon_composite` hulls, pads, ASDS-01 droneship deck, Mars/Lunar terrain, PMREM sky environment probe).
- `rocket_mesh.js` — Photorealistic multi-part procedural booster (`createRealisticRocket` / `createRocketMesh`) with live parametric CAD morphing, Methalox/Kerolox tank chemistry, 1/3/9 Octaweb multi-engine clusters, reentry plasma sheath, animated 3D propellant slosh cutaway, structural stress ring, and ghost/team livery styling.
- `environment.js` — Multi-planet & Offshore Drone Ship landing complex (`createLandingComplex` / `createEnvironment`) supporting Day / Golden Hour / Night floodlights, animated ASDS-01 barge + Gerstner ocean, Mars cratered terrain, and Lunar starfield.
- `particles.js` — GPU particle physics engine (`createParticleSystem` / `createParticleEngine`) with Methalox & Kerolox plume chemistry, Mach shock diamonds, pad impingement dust/sparks, engine-out smoke wisps, RCS nitrogen puffs, 3D wind streaks, and wind-tunnel streamlines.
- `vectors.js` — 3D physics overlay (`createPhysicsVectors` / `createPhysicsOverlay`) with CoM/CoP markers, force arrows, speed-colored trajectory ribbon, dashed G-FOLD predicted trajectory, landing approach corridor, and glowing cyan EKF 3σ covariance ellipsoid.
- `live_physics.js` — Standalone 6-DOF physics (`createLiveSimulation`) supporting `rl_ppo`/`rl_sac`/`rl_td3`, plus `simulateFullOrbitalMission`, `simulateCatchTower`, `simulateDualBooster`, `simulatePolicyXRay`, `getZooBenchmarkFallback`, `designCustomVehicle`, `analyzeFlightRecording`, `exportRecordingCsv`, `runMonteCarloClient`, `planTrajectory`, and `runArenaComparison`.
- `hud.js` — Reusable SVG sparkline, aerodynamic polar chart, landing pad bullseye, mass breakdown donut, Rocket Equation Delta-V loss waterfall, Monte Carlo CEP50/CEP90/95% ellipse, synchronized Black-Box FDR strip chart, animated MLP Neural Network Graph (`renderNeuralNetworkGraph`), 4×22 Jacobian Saliency Heatmap (`renderSaliencyHeatmap`), RL Zoo OOD Stress Frontier Chart (`renderStressFrontierChart`), and compact responsive 10-App Switcher (`APP_CATALOG`, `createAppSwitcher`).
- `styles/tokens.css` — Shared dark obsidian aerospace design tokens and compact 10-app navigation styling.
