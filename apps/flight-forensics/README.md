# APOGEE Flight Forensics & Monte Carlo CEP Analyzer (`apps/flight-forensics/`)

Dual-tab aerospace post-flight forensics, Black-Box Flight Data Recorder (FDR), and Monte Carlo dispersion analysis workstation.

## Features

- **Tab 1 — Flight Forensics & Black-Box FDR**:
  - Load any Telemetry v2 JSON file or run a fresh EKF / faulted flight directly in-app.
  - Mission Grade Badge (`A+`..`F`) + composite score, Rocket Equation Delta-V Loss Waterfall SVG (Gravity, Aero Drag, Steering, Net $\Delta v$), Mass Conservation & Thermal/Stress/Slosh/EKF RMSE audit cards, and Automated Anomaly Timeline with click-to-jump.
  - Synchronized **4-Channel Black-Box FDR Strip Charts** (Altitude & Vz, Tilt & Gimbal, Thrust & Fuel, EKF Error & G-Load) synced to a live 3D replay viewport with EKF 3σ covariance ellipsoid overlay, plus CSV & JSON report export.
- **Tab 2 — Monte Carlo Dispersion Lab**:
  - Run dispersed sweeps (12 / 20 / 40 trials) across policies (`RL`, `G-FOLD`, `MPC`, `Autopilot`) and scenarios (`Windy Earth`, `Droneship`, `Engine-Out`, `EKF Noisy`).
  - Interactive Pad Bullseye SVG with **CEP50**, **CEP90**, and rotated **95% Error Ellipse**, Fuel & Touchdown Velocity histograms, Failure Root-Cause Taxonomy table, and click-any-trial 3D trajectory preview.

## Build

```bash
node apps/flight-forensics/build.js
```
