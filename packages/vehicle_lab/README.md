# `apogee-vehicle-lab`

Parametric custom rocket CAD architect and Monte Carlo landing dispersion engine for APOGEE.

## Modules

- `apogee_vehicle_lab.architect`: `CustomVehicleParams`, `build_custom_vehicle_spec`, `design_vehicle`, `design_vehicle_with_spec`, `list_vehicle_presets`, `PROPELLANT_SPECS` — analytical component mass breakdown, Kerolox (LOX/RP-1) vs Methalox (LOX/CH4) propellant sizing, exact 3D CoM/inertia, retrograde CoP & static stability margin, Tsiolkovsky delta-v, TWR, and structural bending safety factor.
- `apogee_vehicle_lab.monte_carlo`: `MonteCarloConfig`, `compute_error_ellipse_95`, `run_monte_carlo` — seeded multi-trial dispersed landing simulations across wind, gusts, initial pose, propellant load, sensor noise/EKF, and fault probabilities with CEP50, CEP90, rotated 95% confidence error ellipse, fuel percentiles, touchdown speed stats, and failure taxonomy.
