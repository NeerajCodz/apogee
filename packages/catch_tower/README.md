# `apogee-catch-tower`

Articulated **Mechazilla Catch-Tower Landing** (`Apogee/CatchTowerLanding-v1`) and **Falcon-Heavy Synchronized Dual-Booster Landing** (`Apogee/DualBoosterLanding-v1`) Gymnasium environments & GNC autopilots for **APOGEE**.

## Environments

- **`Apogee/CatchTowerLanding-v1`** (`CatchTowerEnv` + `CatchTowerAutopilot` + `run_catch_tower_mission`):
  - Legless booster descending into the `32 m` launch/catch tower at `x = -3.8 m` with hydraulic steel chopsticks pivoted at `z = 16.0 m`.
  - Arms track booster altitude, close from `0.65 rad -> 0.08 rad` around lifting pins, apply critically-damped hydraulic arrest forces in MuJoCo, and enforce real structural pin-load limits (`outcome == "caught"`).
- **`Apogee/DualBoosterLanding-v1`** (`DualBoosterEnv` + `DualBoosterCoordinator` + `run_dual_booster_mission`):
  - Twin independent 6-DOF boosters descending simultaneously onto `LZ-1 (-14, 0, 0)` and `LZ-2 (+14, 0, 0)` under a shared 3D wind field, inverse-square inter-booster exhaust plume cross-wash coupling, and separation safety monitoring.
