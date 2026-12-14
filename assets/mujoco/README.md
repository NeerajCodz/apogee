# MuJoCo assets

`rocket_landing.xml` is the initial headless 3D scene, in SI units. It is a
simplified research model with no real-world flight validation.

## Frames and time

The right-handed world frame has +Z up, with the pad centered at (0, 0, 0).
The rocket body frame has +Z toward its nose. Positive thrust acts along body
+Z. MuJoCo free-joint quaternions are `(w, x, y, z)` and map body to world.
Gravity is `(0, 0, -9.81)` m/s². The XML uses the implicitfast integrator and a
0.01 s physics step. The [Gymnasium environment](../../src/apogee/envs/README.md)
holds each action for five steps (0.05 s) by default. It checks outcomes
after every substep and stops at the first terminal event. Step info reports
actual elapsed simulation time. The [configuration](../../docs/configuration.md)
can override both the physics step and the integer substep count.

## Geometry and inertia

- The static landing pad is a 10 m × 10 m box with surface at z=0. Its X and Y
  bounds are both [-5, 5] m. The surrounding plane is at z=-0.05 m. No slopes,
  atmosphere or terrain generation are modeled.
- The rocket is a free body initially centered at `(0, 0, 3)` m. Its cylindrical
  collision body is 2 m long with radius 0.25 m. Four spherical feet, radius
  0.10 m, are centered 0.45 m from its axis and 1.10 m below its origin.
- The rigid body has a 10 kg mass, center of mass at its origin, and principal
  inertia `(3.4895833333, 3.4895833333, 0.3125)` kg·m², approximated as a
  uniform solid cylinder. The legs' mass is not modeled separately.
- Feet and cylinder have distinct collision geom names. They collide with
  `pad` and `ground` using MuJoCo's default collision filtering (all enabled),
  with contact friction `(1, 0.005, 0.0001)` and `condim=3`. These are starter
  simulation parameters. Their real-world accuracy is unknown.

## Actuators

The model exposes four site motors at the body's center of mass. Their inputs
are **physical commands** in newtons and newton-metres.

| MuJoCo actuator | Direction | Control range |
| --- | --- | --- |
| `main_thrust` | body +Z force | 0–180 N |
| `roll_torque` | body X torque | −10 to 10 N·m |
| `pitch_torque` | body Y torque | −10 to 10 N·m |
| `yaw_torque` | body Z torque | −10 to 10 N·m |

The environment validates each normalized action before stepping. It
rejects nonfinite values, the wrong shape and commands outside [−1, 1].
For a valid command, throttle maps linearly to 0–180 N and each attitude
command maps to ±10 N·m. A normalized throttle of 0 requests 90 N.
MuJoCo also limits each actuator independently. These controls omit engine
dynamics, propellant depletion, gimbaling and exhaust.

The environment classifies contact independently of the policy and reward.
A safe landing requires continuous support by the pad top. The 10 m pad
width describes collision geometry. The default 1 m horizontal success
radius is a separate task constraint.

## Headless verification

From the repository root with the simulation and development extras installed,
run the physics and environment checks.

```sh
.venv/bin/python -m pytest -q tests/simulation/test_rocket_model.py tests/simulation/test_physics_contract.py tests/envs
```

These checks cover the packaged scene, analytic free fall, ideal hover,
angular impulses, normalized commands, contact outcomes and early stops.
No display or renderer is required.
