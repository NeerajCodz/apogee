# `@apogee/ui`

Reusable 3D aerospace visualization, real-time GPU particle physics, landing complex, vector overlays, standalone 6-DOF physics/wind-tunnel engine, and telemetry HUD package shared across APOGEE web applications:

- `apps/apogee/` — Flagship 3D RL Rocket Landing Simulator Studio
- `apps/wind-tunnel/` — 3D Aerodynamics & Material Wind-Tunnel Lab
- `apps/rl-lab/` — RL Training, Domain Randomization & Benchmark Studio
- `apps/viewer/` — Standalone Flight Telemetry Replay Viewer

## Modules (`src/`)

- `textures.js` — Procedural PBR canvas textures (`al_li_2195`, `steel_304l`, `carbon_composite` hulls, scorched concrete pads, planetary terrain, soft particle sprites, PMREM sky environment probe).
- `rocket_mesh.js` — Photorealistic multi-part procedural booster (`createRealisticRocket` / `createRocketMesh`) with waffle grid fins, top RCS pods, cutaway LOX/RP-1 propellant tanks, gimbaled incandescent Inconel engine bell, and 4 articulated hydraulic landing legs.
- `environment.js` — Landing complex (`createLandingComplex` / `createEnvironment`) with Rayleigh sky dome, planetary themes (Earth/Mars/Moon), PCFSoftShadowMap sun, dynamic exhaust PointLight, concrete apron, beacon masts, and wind-reactive windsock.
- `particles.js` — GPU particle physics engine (`createParticleSystem` / `createParticleEngine`) with exhaust plume, Mach shock diamonds, pad impingement dust/steam & bouncing sparks, RCS nitrogen puffs, 3D wind streaks, wind-tunnel aerodynamic streamlines, and crash fireball/debris.
- `vectors.js` — 3D physics overlay (`createPhysicsVectors` / `createPhysicsOverlay`) with live CoM/CoP markers, static margin connector, Thrust/Gravity/Drag/Lift/Wind force arrows, and speed-colored trajectory ribbon.
- `live_physics.js` — Standalone client-side 6-DOF realistic physics simulation (`createLiveSimulation`), material/mass/CoM/inertia solver (`computeMassProperties`), ISA atmosphere (`computeAtmosphere`), and aerodynamic wind-tunnel analyzer (`computeWindTunnelAnalysis`).
- `hud.js` — Reusable SVG sparkline, aerodynamic polar chart, top-down landing pad bullseye scatter chart, and unified App Switcher bar.
- `styles/tokens.css` — Shared dark obsidian aerospace design tokens and UI primitives.
