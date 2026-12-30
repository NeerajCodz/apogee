# `@apogee/ui`

Reusable 3D aerospace visualization, custom GLSL shaders, procedural Web Audio, multi-planet & offshore drone ship environments, real-time GPU particle physics, vector & corridor overlays, standalone 6-DOF physics/G-FOLD planner, and telemetry HUD package shared across all 6 APOGEE web applications:

- `apps/apogee/` — Flagship 3D RL Rocket Landing Simulator Studio
- `apps/fleet-arena/` — Head-to-Head Multi-Policy 3D Comparison Arena
- `apps/mission-planner/` — G-FOLD Powered-Descent Trajectory & Mission Designer
- `apps/wind-tunnel/` — 3D Aerodynamics & Material Wind-Tunnel Lab
- `apps/rl-lab/` — RL Training, Domain Randomization & Benchmark Studio
- `apps/viewer/` — Standalone Flight Telemetry Replay Viewer

## Modules (`src/`)

- `shaders.js` — Custom GLSL WebGL2 shaders: `createVolumetricPlumeMaterial` (supersonic Mach shock diamonds + vacuum expansion bell + blackbody ramp + Fresnel soft edges), `createReentryPlasmaMaterial` (ionized orange-magenta aero-heating bow-shock sheath), `createGerstnerOceanMaterial` (animated 4-wave Gerstner ocean with Fresnel sky reflections, specular sun glints, whitecaps & barge wake), and `createFloodlightConeMaterial`.
- `audio.js` — Pure Web Audio API procedural sound engine (`createRocketAudio`) synthesizing filtered rocket roar + supersonic crackle, nitrogen RCS hiss, aerodynamic wind rush, hydraulic leg deployment clunk, engine-out fault pop, touchdown thud, and crash explosion (zero external audio files).
- `textures.js` — Procedural PBR canvas textures (`al_li_2195`, `steel_304l`, `carbon_composite` hulls, scorched concrete pads, `APOGEE ASDS-01` naval steel drone ship deck, cratered Mars/Lunar terrain, Lunar Earth globe, soft particle sprites, time-of-day PMREM sky environment probe).
- `rocket_mesh.js` — Photorealistic multi-part procedural booster (`createRealisticRocket` / `createRocketMesh`) with 1/3/9 Octaweb multi-engine clusters (`setEngineCluster`, `setEngineHealth`), reentry plasma sheath (`setAeroHeating`), animated 3D propellant slosh tilt in X-Ray cutaway (`setSlosh`), structural stress indicator (`setStructuralStress`), and ghost/team livery styling (`setGhostStyle`, `setAccentColor`).
- `environment.js` — Multi-planet & Offshore Drone Ship landing complex (`createLandingComplex` / `createEnvironment`) supporting `setEnvironmentMode({ planet, padMode, timeOfDay })` with Day / Golden Hour / Night stadium floodlights, animated ASDS-01 barge + Gerstner ocean, Mars cratered terrain, and Lunar starfield with glowing blue Earth in the sky.
- `particles.js` — GPU particle physics engine (`createParticleSystem` / `createParticleEngine`) with layered volumetric GLSL exhaust plume, pressure-dependent Mach shock diamonds, pad/ocean impingement dust/spray & sparks, engine-out dark smoke wisps, RCS nitrogen puffs, 3D wind streaks, and wind-tunnel streamlines.
- `vectors.js` — 3D physics overlay (`createPhysicsVectors` / `createPhysicsOverlay`) with live CoM/CoP markers, Thrust/Gravity/Drag/Lift/Wind force arrows, speed-colored trajectory ribbon, glowing dashed G-FOLD predicted trajectory (`setPredictedTrajectory`), and translucent landing approach corridor (`setGlideSlopeCone`).
- `live_physics.js` — Standalone client-side 6-DOF realistic physics simulation (`createLiveSimulation`) supporting offshore droneship heave/pitch contact, engine-out fault injection, slosh/aero-heating/stress telemetry, G-FOLD/MPC/RL/Autopilot guidance, offline trajectory planning (`planTrajectory`), and multi-policy head-to-head comparison (`runArenaComparison`).
- `hud.js` — Reusable SVG sparkline, aerodynamic polar chart, top-down landing pad bullseye scatter chart, and unified 6-App Switcher bar (`APP_CATALOG`, `createAppSwitcher`).
- `styles/tokens.css` — Shared dark obsidian aerospace design tokens and UI primitives.
