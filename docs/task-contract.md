# APOGEE 3D landing task contract (v1)

This document specifies the intended first task; it is not a claim that the
simulator, controllers, or success criteria have been implemented or validated.
The numerical values are **initial research defaults**, subject to validation,
not claims about any real vehicle. Keep changes to this contract versioned and
record the contract version and resolved parameters in every experiment.

## Frames and physical units

All coordinate frames are right-handed. The world origin is the centre of the
landing pad's top surface. World **+Z points up**, +X and +Y span the horizontal
plane, and gravity is `(0, 0, -9.81)` m/s². The initial horizontal axes are
arbitrary but fixed for an episode; there is no north/east geographic frame.
The rocket body frame has +Z pointing from its centre of mass toward its nose,
and +X and +Y perpendicular to it, forming a right-handed triad. A nominal
upright rocket aligns the body and world axes. Its main engine's force on the
rocket is along body +Z; exhaust points in the opposite direction.

Use SI units: position and length in m, time in s, velocity in m/s, mass in kg,
force in N, torque in N·m, angle in rad, angular velocity in rad/s and inertia in
kg·m². The landing pad is fixed in the world frame. Rocket position means
centre-of-mass position, not the bottom of the rocket or its visual origin.
The model must specify the body origin/COM offset if they differ.

## Orientation, transforms and vectors

Orientation is the unit quaternion `q_WB = (w, x, y, z)`, scalar first as in
MuJoCo, representing the rotation **from body to world**. The equivalent
quaternions `q` and `-q` represent the same rotation; comparison must account
for this. Positive angular rotation follows the right-hand rule. Given an
ordinary vector `v_B`, convert it to world as `v_W = R(q_WB) v_B` and back as
`v_B = R(q_WB)^T v_W`. A position transforms as `p_W = p_WB + R(q_WB) p_B`;
the inverse subtracts the origin before applying the transpose. In particular,
the main-engine force in world coordinates is `R(q_WB) (0, 0, F)`.

Contract velocities are centre-of-mass linear velocity and angular velocity,
both expressed in world axes. MuJoCo API fields need explicit conversion before
being exposed: do not assume a field's frame, ordering or point of application
matches this contract. Quaternion inputs must be finite and nonzero before
normalizing. Fail clearly on invalid quaternions; never silently return NaNs.

Examples (rounded to 6 decimal places):

| Input | World-frame result |
| --- | --- |
| `q = (1, 0, 0, 0)`, `v_B = (0, 0, 1)` | `(0, 0, 1)` |
| +90° about +Y: `q = (sqrt(1/2), 0, sqrt(1/2), 0)`, `v_B = (0, 0, 1)` | `(1, 0, 0)` |
| +90° about +Z: `q = (sqrt(1/2), 0, 0, sqrt(1/2))`, `v_B = (1, 0, 0)` | `(0, 1, 0)` |

Rotating a vector and applying the inverse recovers the input within floating
point tolerance. Rendering layers must explicitly convert this frame rather
than change the authoritative physics state.

## Timing and control

Default physics timestep `dt_physics = 0.01 s`; default control interval
`dt_control = 0.05 s`, so each action is held constant over exactly five physics
steps. Both may be configured; require positive finite values and a positive
integer substep count, with `dt_control = substeps × dt_physics`. Episode time
advances by this exact number of steps; do not use wall-clock time for physics.
Document solver and integration settings as part of the run. On each control
step, validate and apply the action, step physics, then compute observations,
reward and terminal flags from the resulting state. If termination occurs during
a substep, the implementation must consistently stop at that substep and report
the actual elapsed simulation time rather than claim a full interval.

The initial action is a continuous `float32` vector `[throttle, roll, pitch, yaw]`
in `[-1, 1]^4`. Actual throttle is `(throttle + 1) / 2`; -1 means engine off,
+1 means maximum thrust. The remaining entries command signed body-axis torque
about +X, +Y and +Z respectively (right-hand rule), scaled by model-specific
positive limits. This simple ideal-torque actuator is a research approximation,
not a claim of a particular engine or gimbal implementation. Document actuator
limits with the model and reject wrong shapes and non-finite values. The
environment should specify whether finite out-of-range actions are rejected or
clipped, and test the chosen policy; clipping must never hide NaN/Inf.

## Initial task state and observations

The full physical state comprises COM position and velocity, `q_WB`, world
angular velocity, pad pose, contact state, and episode time. The initial
observation proposal concatenates `[p_W - p_pad, v_W, q_WB, omega_W]` (13
elements), with all components and order as defined above. This is a proposed
initial public interface, not a promise of normalization or a claim about an
existing environment. Sign-canonicalize the quaternion consistently, with a
documented tie-break at zero scalar component, if raw quaternion observations
are used. Additional fuel or sensor state must be declared explicitly when
implemented; omit it rather than fabricating a propellant model. The physical
state and policy observation must not be confused with task-success metrics.

For initial debug scenarios, use an upright rocket, zero angular velocity, and
a COM above the pad without any ground intersection. Seeded distributions,
model-specific centre-of-mass height and actuator magnitudes remain separately
configured. Verify resets are physically valid; fixed seeds must reproduce the
same starting state on the same software/platform.

## Episode outcomes and success

The first implementation should classify exactly one of `landed`, `crashed`,
`out_of_bounds`, or `timeout`, exposing the reason in `info`. Proposed initial
thresholds, to validate and adjust with the rocket geometry, are: horizontal COM
offset ≤ 1 m from pad centre, horizontal speed ≤ 0.5 m/s, absolute vertical
speed ≤ 0.5 m/s, body tilt ≤ 10° from world +Z, and angular speed ≤ 0.2 rad/s.
Do not classify an instantaneous pad contact as a landing: require the safe
conditions and supporting leg contact continuously for 0.25 s. Do not accept
body contact as a safe landing. Measure tilt by `acos(clamp(dot(R(q)e_z, e_z),
-1, 1))`; angular speed is the norm of world angular velocity. Geometry must
also establish that the supporting contacts are on the pad itself, not merely
that the COM is over it. A contact outside the pad, body contact, or unsafe
touchdown is a crash; document any additional thresholds and contact semantics.

Out-of-bounds uses configured finite 3D world limits; `timeout` is reaching a
configured maximum simulation time without another outcome. Landing, crash and
out-of-bounds set Gymnasium `terminated=True`; timeout alone sets
`truncated=True`. If conditions coincide, use precedence `crashed`, `landed`,
`out_of_bounds`, `timeout` and document the transition. A test suite must
exercise safe touchdown, hard/tipped/body/off-pad contact, boundary crossing,
timeout, and this tie-breaking precedence. These are task definitions; neither
reward magnitude nor an increasing training return proves landing success.

## Assumptions and deferred work

The initial task assumes rigid-body physics, idealized direct control and a
static flat pad. Aerodynamics, wind, fuel mass changes, engine lag, actuator
faults, sensor noise, terrain variation and real-world flight fidelity are not
implied. Add any of these only as explicit, versioned extensions with tests.
Numerical cross-platform equivalence is tolerance-based, not guaranteed
bitwise-identical. No validation data, training result, real vehicle
capability, GPU support or rendered output is asserted by this document.
