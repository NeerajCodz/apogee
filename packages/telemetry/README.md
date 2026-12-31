# `apogee-telemetry`

Post-flight Physics Conservation, Rocket Equation Delta-V Loss Accounting, and Automated Flight Forensics engine for APOGEE Telemetry v2 recordings.

## Modules

- `apogee_telemetry.forensics`:
  - `analyze_flight(recording: dict) -> dict`: computes exact Rocket Equation Delta-V loss decomposition (`gravity_loss_mps`, `drag_loss_mps`, `steering_loss_mps`, `net_velocity_change_mps`), mass conservation audit, envelope & safety extremes (peak G-load, Max-Q, thermal/stress/slosh/tilt/touchdown/EKF RMSE), automated timestamped anomaly & root-cause detection, and composite mission score (0–100) + grade (`A+`..`F`).
  - `export_csv(recording: dict) -> str`: exports any Telemetry v2 recording into an RFC-4180 black-box FDR CSV table.
