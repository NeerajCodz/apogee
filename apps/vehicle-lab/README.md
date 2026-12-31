# APOGEE Vehicle Lab (`apps/vehicle-lab/`)

Parametric 3D Rocket CAD & Structural Architect application for designing custom vertical-landing boosters in real time.

## Features

- **Parametric 3D Booster Morphing**: Live sliders for hull length (6–24 m), hull radius (0.3–1.4 m), wall thickness (2–12 mm), landing leg span (1.5–5.0 m), grid fin area (0.3–2.0 m²), nozzle expansion ratio (8–40), and propellant fill (10–100%).
- **Materials & Propellant Chemistry**: Switch between `Al-Li 2195`, `Stainless 304L`, and `Carbon Composite` alloys, `1 / 3 / 9` engine clusters, and `LOX/RP-1 Kerolox` vs `LOX/CH4 Methalox`.
- **Static Fire Plume Test Rig**: Toggle live static-fire hot tests in the 3D viewport to compare Kerolox incandescent amber Mach diamonds vs Raptor-style Methalox electric blue-violet shock diamonds, plus X-Ray tank cutaway and CoM/CoP stability markers.
- **Engineering Specification Sheet**: Live component mass breakdown donut chart, TWR Wet/Dry envelope, Tsiolkovsky $\Delta v$ capability, static stability margins, bending safety factor, inertia tensor, JSON export, and one-click **Test Fly in APOGEE Simulator →**.

## Build

```bash
node apps/vehicle-lab/build.js
```
