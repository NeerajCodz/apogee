# APOGEE Fleet Arena — Multi-Policy 3D Comparison (`apps/fleet-arena`)

Head-to-head 3D powered-descent comparison arena racing **Trained RL Policy (PPO · Cyan)** vs **G-FOLD Optimal (Amber)** vs **Autopilot (PD-TVC · Emerald)** simultaneously under identical physics conditions, seeds, wind profiles, and scenarios.

## Features
- **5 Challenging Aerospace Scenarios**: Windy Earth Pad, Offshore Drone Ship (ASDS), Mid-Flight Engine-Out, Mars Entry Descent, and Lunar Vacuum Descent.
- **Synchronized 3D Multi-Rocket Playback**: All 3 PBR rockets fly side-by-side with color-coded ghost/solid liveries, glowing interstage rings, and 3D trajectory trails on a shared synchronized timeline scrubber.
- **Live Comparative Scorecard**: Side-by-side comparison of Outcome, Touchdown Error (`m`), Propellant Burned (`kg`), Touchdown Speed (`m/s`), Peak G-Load (`g`), Max Tilt (`°`), and Mission Score (`0–100`) with automatic Winner Banner.
- **Real-Time SVG Analytics**: Top-down 15m Pad Touchdown Dispersion Bullseye plus synchronized Altitude & Propellant Remaining overlay curves.
- **Backend + Standalone Fallback**: Connects to `POST /api/arena/compare` when `python -m apogee.server` is online, with a deterministic multi-policy `@apogee/ui` 6-DOF comparison fallback offline.

## Build
```bash
node apps/fleet-arena/build.js
```
Outputs static bundle to `apps/fleet-arena/dist/`.
