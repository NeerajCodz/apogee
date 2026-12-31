# `apogee-navigation`

Flight-grade sensor simulation and closed-loop 15-state Error-State Extended Kalman Filter (ES-EKF) navigation for APOGEE.

## Modules

- `apogee_navigation.sensors`: `SensorConfig`, `SensorSuite`, `SensorReading` — seeded deterministic 6-DOF IMU (specific-force accelerometer & gyroscope with random-walk bias drift, white noise, and injectable `imu_spike` fault), radar altimeter with tilt-dependent noise and extreme-tilt dropout, GPS / optical pad vision beacon with configurable latency and `gps_blackout` fault, and barometric altimeter.
- `apogee_navigation.ekf`: `NavigationEKF`, `EKFState` — 15-state ES-EKF (`pos`, `vel`, `att_err`, `accel_bias`, `gyro_bias`) with IMU mechanization, Joseph-form covariance updates guaranteeing symmetry and positive semi-definiteness, Mahalanobis ($\chi^2$) innovation gating for IMU spikes and measurement outliers, online 3D aerodynamic wind estimation, and `to_observation()` for closed-loop policy guidance.
