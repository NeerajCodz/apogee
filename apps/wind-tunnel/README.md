# APOGEE Wind Tunnel & Materials Lab (`apps/wind-tunnel`)

Interactive 3D aerodynamics, material density, and static stability margin test rig powered by `@apogee/ui` and the APOGEE aerodynamics/material packages.

## Features
- **3D Wind Tunnel Test Section**: Articulated pitch sting rig mounting the PBR booster with live Angle of Attack (`-30°..+30°`), titanium grid fin deflection (`-20°..+20°`), and X-ray tank cutaway.
- **Material & Mass Shift Analysis**: Switch between `Al-Li 2195`, `304L Stainless Steel`, and `Carbon-Epoxy Composite`, and scrub propellant fill (`0%..100%`) to watch live **CoM vs CoP** movement and static stability margin (meters & calibers).
- **Live 3D Streamlines & Force Vectors**: Real-time airflow particles curving around the fuselage alongside Drag, Lift, and Pitching-Moment 3D vectors.
- **Real-Time SVG Engineering Polars**: Live $C_D / C_L$ polar curve (`-30°..+30°`) and CoM vs CoP stability envelope across fuel burn.
- **Backend + Static Fallback**: Uses `POST /api/wind-tunnel/analyze` when connected to `python -m apogee.server`, with a full analytical ISA/aerodynamics/inertia fallback when opened statically.

## Build
```bash
node apps/wind-tunnel/build.js
```
Outputs static bundle to `apps/wind-tunnel/dist/`.
