# APOGEE Mission Planner & G-FOLD Optimizer (`apps/mission-planner`)

Interactive 3D Powered-Descent Trajectory Optimizer and Mission Designer powered by `@apogee/ui` and `apogee_guidance` (`GFOLDGuidance`).

## Features
- **Interactive Mission Design Panel**: Configure Initial Downrange X, Crossrange Y, Altitude Z, Entry Speed, Glide-Slope Angle, Planet (`Earth / Mars / Moon`), Pad Mode (`Fixed / Offshore ASDS`), Engine Cluster (`1 / 3 / 9`), Hull Material (`Al-Li 2195 / 304L / Carbon`), Crosswind, and Propellant Load %.
- **Live 3D G-FOLD Trajectory & Corridor**: Animated PBR booster scrubbing along the computed minimum-fuel 3D powered-descent curve inside a translucent glide-slope approach cone.
- **Real-Time SVG Engineering Profiles**: Synchronized Altitude vs Downrange (with glide-slope boundary), Velocity vs Time, Thrust & G-Load vs Time, and Dynamic Pressure (Max-Q) charts + Mission Feasibility / Delta-V / Propellant Margin verdict card.
- **One-Click Simulator Handoff**: **"Launch in APOGEE Simulator →"** passes all designed mission parameters directly to `/apogee/` via URL query string!
- **Backend + Standalone Fallback**: Connects to `POST /api/guidance/trajectory` when `python -m apogee.server` is running, with a full client-side minimum-fuel polynomial G-FOLD optimizer fallback when opened statically.

## Build
```bash
node apps/mission-planner/build.js
```
Outputs static bundle to `apps/mission-planner/dist/`.
