# APOGEE Simulator Studio (`apps/apogee`)

Flagship 3D Reinforcement Learning & Optimal Control Rocket Landing Simulator Studio built on `@apogee/ui`, `apogee_physics`, `apogee_propulsion`, `apogee_guidance`, and `apogee_control`.

## Features
- **6 Aerospace Mission Scenarios**: Earth Land Pad, Offshore Drone Ship (ASDS ocean swell), Mid-Flight Engine-Out Recovery, High-Altitude Reentry Burn, Mars Thin-Atmosphere Landing, and Lunar Vacuum Powered Descent — plus direct URL parameter launch from **Mission Planner**.
- **Multi-Policy Flight Control**: Trained RL Policy (`PPO`), G-FOLD Minimum-Fuel Optimal, Adaptive MPC, Physics-Aware Autopilot, Manual Keyboard Flight (`W/S/A/D/Q/E/Shift/Ctrl`), and Replay/Rollout scrubbing.
- **Live Environment, Propulsion & Fault Injection**: Time-of-Day lighting (`Day / Golden Hour / Night Lights`), Engine Cluster (`1 / 3 / 9 Octaweb`), live `Kill Engine` & `Crosswind Gust` fault injection, Procedural Web Audio Toggle, and Cinematic Auto-Director camera.
- **Advanced Engineering Telemetry HUD**: Structural G-Load & Stress Safety bar (`σ / σ_y`), Nozzle & Hull Skin Thermal readouts, Live 3D CoM Slosh crosshair, Octaweb Engine Cluster health LEDs, Predicted G-FOLD Trajectory & Glide-Slope Cone overlays, and real-time SVG sparklines.
- **Telemetry JSON I/O & Zero-Backend Fallback**: Exports/imports Telemetry v2 JSON and runs seamlessly both against `python -m apogee.server` and statically offline.

## Build
```bash
node apps/apogee/build.js
```
Outputs static bundle to `apps/apogee/dist/`.
