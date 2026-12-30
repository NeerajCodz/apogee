# APOGEE Simulator Studio (`apps/apogee`)

Flagship 3D Reinforcement Learning Rocket Landing Simulator Studio built on the reusable `@apogee/ui` package and APOGEE physics/control backend.

## Features
- **Live Flight Modes**: Physics-aware Autopilot, RL Policy, Full Manual Keyboard Flight (`W/S/A/D/Q/E/Shift/Ctrl`), and Replay/Rollout scrubbing.
- **Camera Presets**: `Orbit`, `Chase`, `Pad Ground`, and `Engine / Leg` close-up.
- **Material & Environment Physics**: Live switching across `Earth / Mars / Moon / Custom` gravity & atmosphere, `Al-Li 2195 / 304L Stainless / Carbon-Epoxy` airframe densities, propellant fill, wind azimuth/turbulence.
- **Inspection Overlays**: Propellant Tank X-Ray Cutaway, live CoM vs CoP & Force Vectors, Exhaust/Pad-Blast/Wind particle physics, and real-time SVG telemetry sparklines.
- **Telemetry JSON I/O**: Instant export to Telemetry v2 JSON and import of Telemetry v1/v2 recordings.
- **Zero-Backend Fallback**: Automatically connects to `python -m apogee.server` (`/api/sim/*`) when available, and seamlessly runs a realistic 6-DOF client-side physics engine when opened statically.

## Build
```bash
node apps/apogee/build.js
```
Outputs static bundle to `apps/apogee/dist/`.
