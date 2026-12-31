# `@apogee/ui`

Reusable 3D aerospace visualization, custom GLSL shaders, procedural Web Audio, multi-planet & offshore drone ship environments, real-time GPU particle physics, EKF uncertainty & vector overlays, standalone 6-DOF physics/G-FOLD/Vehicle Lab/Forensics/Monte Carlo solvers, and engineering SVG HUD package shared across all 8 APOGEE web applications:

- `apps/apogee/` — Flagship 3D RL Rocket Landing Simulator Studio
- `apps/vehicle-lab/` — Parametric 3D Rocket CAD & Structural Architect
- `apps/flight-forensics/` — Post-Flight Forensics, Black-Box FDR & Monte Carlo CEP Analyzer
- `apps/fleet-arena/` — Head-to-Head Multi-Policy 3D Comparison Arena
- `apps/mission-planner/` — G-FOLD Powered-Descent Trajectory & Mission Designer
- `apps/wind-tunnel/` — 3D Aerodynamics & Material Wind-Tunnel Lab
- `apps/rl-lab/` — RL Training, Domain Randomization & Benchmark Studio
- `apps/viewer/` — Standalone Flight Telemetry Replay Viewer

## Modules (`src/`)

- `shaders.js` — Custom GLSL WebGL2 shaders: `createVolumetricPlumeMaterial` (Kerolox LOX/RP-1 amber-white blackbody plume + Methalox LOX/CH4 Raptor-style electric blue-violet Mach shock diamonds + vacuum expansion bell), `createReentryPlasmaMaterial`, `createGerstnerOceanMaterial`, and `createFloodlightConeMaterial`.
- `audio.js` — Pure Web Audio API procedural sound engine (`createRocketAudio`).
- `textures.js` — Procedural PBR canvas textures (`al_li_2195`, `steel_304l`, `carbon_composite` hulls, pads, ASDS-01 droneship deck, Mars/Lunar terrain, PMREM sky environment probe).
- `rocket_mesh.js` — Photorealistic multi-part procedural booster (`createRealisticRocket` / `createRocketMesh`) with live parametric CAD morphing (`setVehicleGeometry`), Methalox/Kerolox tank chemistry (`setPropellantType`), 1/3/9 Octaweb multi-engine clusters (`setEngineCluster`, `setEngineHealth`), reentry plasma sheath, animated 3D propellant slosh cutaway, structural stress ring, and ghost/team livery styling.
- `environment.js` — Multi-planet & Offshore Drone Ship landing complex (`createLandingComplex` / `createEnvironment`) supporting Day / Golden Hour / Night floodlights, animated ASDS-01 barge + Gerstner ocean, Mars cratered terrain, and Lunar starfield.
- `particles.js` — GPU particle physics engine (`createParticleSystem` / `createParticleEngine`) with Methalox & Kerolox plume chemistry (`setPropellantType`), pressure-dependent Mach shock diamonds, pad impingement dust/sparks, engine-out smoke wisps, RCS nitrogen puffs, 3D wind streaks, and wind-tunnel streamlines.
- `vectors.js` — 3D physics overlay (`createPhysicsVectors` / `createPhysicsOverlay`) with CoM/CoP markers, force arrows, speed-colored trajectory ribbon, dashed G-FOLD predicted trajectory, landing approach corridor, and glowing cyan EKF 3σ covariance ellipsoid + estimate crosshair (`setEkfEstimate`).
- `live_physics.js` — Standalone client-side 6-DOF physics (`createLiveSimulation`) with Methalox/Kerolox propulsion, simulated EKF sensor fusion & GPS blackout fault injection, plus `designCustomVehicle`, `analyzeFlightRecording`, `exportRecordingCsv`, `runMonteCarloClient`, `planTrajectory`, and `runArenaComparison`.
- `hud.js` — Reusable SVG sparkline, aerodynamic polar chart, landing pad bullseye, mass breakdown donut (`renderDonutChart`), Rocket Equation Delta-V loss waterfall (`renderDeltaVWaterfall`), Monte Carlo CEP50/CEP90/95% ellipse (`renderMonteCarloEllipse`), synchronized Black-Box FDR strip chart (`renderStripChart`), and unified 8-App Switcher (`APP_CATALOG`, `createAppSwitcher`).
- `styles/tokens.css` — Shared dark obsidian aerospace design tokens and UI primitives.
