"""Contact-free checks of the SI constants in assets/mujoco/README.md.

For constant acceleration a, implicitfast updates velocity before position.
After t seconds the resulting displacement differs from a*t²/2 by a*t*dt/2.
We check this signed error at two step sizes. The residual tolerance allows
floating-point roundoff over at most 40 steps, not integration error.
"""

from pathlib import Path

import mujoco
import numpy as np
import pytest

MODEL = Path(__file__).resolve().parents[2] / "assets/mujoco/rocket_landing.xml"
G, MASS = 9.81, 10.0
INERTIA = (3.4895833333, 3.4895833333, 0.3125)
HORIZON, PULSE = 0.20, 0.05  # seconds
ATOL = 1e-9


@pytest.fixture(params=(1, 2), ids=("10ms", "5ms"))
def flight(request):
    model = mujoco.MjModel.from_xml_path(str(MODEL))
    assert model.opt.timestep == pytest.approx(0.01)
    model.opt.timestep /= request.param
    return model, mujoco.MjData(model)


def advance(model, data, until):
    for _ in range(round((until - data.time) / model.opt.timestep)):
        mujoco.mj_step(model, data)
        assert data.ncon == 0
    assert data.time == pytest.approx(until, abs=ATOL)


def test_free_fall(flight):
    model, data = flight
    ballistic_z = data.qpos[2] - G * HORIZON**2 / 2
    advance(model, data, HORIZON)
    error = data.qpos[2] - ballistic_z
    assert error == pytest.approx(-G * HORIZON * model.opt.timestep / 2, abs=ATOL)
    np.testing.assert_allclose(
        data.qvel, [0, 0, -G * HORIZON, 0, 0, 0], atol=ATOL, rtol=0
    )


def test_balanced_thrust(flight):
    model, data = flight
    initial = data.qpos.copy()
    data.actuator("main_thrust").ctrl[0] = MASS * G
    advance(model, data, HORIZON)
    np.testing.assert_allclose(data.qpos, initial, atol=ATOL, rtol=0)
    np.testing.assert_allclose(data.qvel, 0, atol=ATOL)


@pytest.mark.parametrize(("axis", "motor"), [(0, "roll"), (1, "pitch"), (2, "yaw")])
@pytest.mark.parametrize("torque", (-1.0, 1.0))
def test_principal_axis_impulse(flight, axis, motor, torque):
    model, data = flight
    control = data.actuator(f"{motor}_torque").ctrl
    control[0] = torque
    advance(model, data, PULSE)
    control[0] = 0
    advance(model, data, HORIZON)

    # An isolated principal-axis pulse changes angular momentum by torque*time.
    # The angle accumulates integration error during the pulse, then coasts.
    direction = np.eye(3)[axis]
    omega = torque * PULSE / INERTIA[axis]
    angle = omega * (HORIZON - PULSE / 2 + model.opt.timestep / 2)
    expected = np.r_[np.cos(angle / 2), direction * np.sin(angle / 2)]
    quat = data.qpos[3:]
    np.testing.assert_allclose(np.sign(quat[0]) * quat, expected, atol=ATOL, rtol=0)
    velocity = np.r_[0, 0, -G * HORIZON, direction * omega]
    np.testing.assert_allclose(data.qvel, velocity, atol=ATOL, rtol=0)
