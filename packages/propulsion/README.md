# `apogee-propulsion`

Research-grade multi-engine rocket propulsion, propellant slosh dynamics, and aero-thermal/structural load models for APOGEE.

## Modules

- `apogee_propulsion.cluster`: `EngineClusterModel` supporting 1, 3, and 9-engine Octaweb clusters, ignition spool-up & shutdown tail-off, mid-flight `kill_engine(idx)` asymmetric thrust torque ($\sum (\vec{r}_i - \vec{r}_{\mathrm{CoM}}) \times \vec{F}_i$), chamber pressure $P_c$, nozzle expansion ratio $\epsilon$, exit pressure $P_e$, and `pressure_ratio = P_e / max(P_amb, 1.0)`.
- `apogee_propulsion.slosh`: `PropellantSloshModel` modeling 2-axis mechanical spring-mass-damper oscillators for LOX and RP-1 tanks with anti-slosh baffle damping, lateral CoM shift, and slosh reaction forces/torques.
- `apogee_propulsion.thermal`: `ThermalAndLoadModel` modeling Sutton-Graves convective aero-heating, hull skin temperature evolution, Stefan-Boltzmann nozzle radiative cooling, axial/lateral G-loads, structural von Mises stress vs material yield strength, and landing-leg hydraulic damper stroke telemetry.
