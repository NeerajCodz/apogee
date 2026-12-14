# MuJoCo assets

`rocket_landing.xml` is the initial headless 3D scene, in SI units. It is a
simplified research model, not a validated rocket or flight controller.

## Frames and time

The right-handed world frame has +Z up, with the pad centered at (0, 0, 0).
The rocket body frame has +Z toward its nose; positive thrust acts along body
+Z. MuJoCo free-joint quaternions are `(w, x, y, z)` and map body to world.
Gravity is `(0, 0, -9.81)` m/s². The simulation step is 0.01 s; a future
control loop may hold each action over five physics steps (0.05 s).

## Geometry and inertia

- The static landing pad is a 10 m × 10 m box with surface at z=0; its X and Y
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
  simulation parameters, not validated material properties.

## Actuators

The model exposes four site motors at the body's center of mass. Their inputs
are **physical commands**, not the normalized Gymnasium action:

| MuJoCo actuator | Direction | Control range |
| --- | --- | --- |
| `main_thrust` | body +Z force | 0–180 N |
| `roll_torque` | body X torque | −10 to 10 N·m |
| `pitch_torque` | body Y torque | −10 to 10 N·m |
| `yaw_torque` | body Z torque | −10 to 10 N·m |

A future environment maps normalized throttle `[-1, 1]` to `[0, 180]` N, and
normalized roll/pitch/yaw to the respective signed torque range. The motors are
idealized controls, without propellant depletion, engine dynamics, gimbaling,
exhaust or real thrusters. A landing classifier and agent are not implemented.
MuJoCo limits the physical controls to their declared ranges; input validation
is the responsibility of the calling environment.

## Headless verification

With the simulation and development dependencies installed:

```sh
python -m pytest tests/simulation/test_rocket_model.py -q
```

The tests load and step without a display, check free motion, analytic free fall
and ideal hover, and inspect pad, ground, tipped and body-contact fixtures.
They verify the model implementation, not real-world flight fidelity.
