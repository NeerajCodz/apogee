# `apogee-guidance`

Optimal powered-descent guidance and adaptive flight control for APOGEE.

## Modules

- `apogee_guidance.gfold`: `GFOLDGuidance` — minimum-fuel free-final-time powered-descent trajectory optimizer and closed-loop TVC/RCS guidance law enforcing thrust min/max bounds, maximum tilt cone, glide-slope corridor, planetary gravity, wind/drag feedforward, and moving pad targets.
- `apogee_guidance.adaptive_mpc`: `AdaptiveMPCController` — finite-horizon discrete-time LQR/MPC controller with moving offshore drone ship deck preview tracking, lateral propellant slosh CoM torque cancellation, engine-out thrust & asymmetric torque observer compensation, and terminal deck-relative flare.
