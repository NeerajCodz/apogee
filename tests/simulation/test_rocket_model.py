"""Headless tests of the baseline MuJoCo rocket model and contacts."""

from pathlib import Path

import mujoco
import numpy as np
import pytest

MODEL_PATH = Path(__file__).resolve().parents[2] / "assets/mujoco/rocket_landing.xml"


@pytest.fixture
def model():
    return mujoco.MjModel.from_xml_path(str(MODEL_PATH))


def contacts(model, data):
    """Return unordered geom-name pairs present after forward dynamics."""
    return {
        frozenset(
            (
                mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, contact.geom1),
                mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, contact.geom2),
            )
        )
        for contact in data.contact[: data.ncon]
    }


def test_free_body_and_named_actuators(model):
    assert (model.nq, model.nv, model.nu) == (7, 6, 4)
    rocket = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "rocket")
    assert model.body_mass[rocket] == pytest.approx(10.0)
    inertia = model.body_inertia[rocket]
    assert np.all(inertia > 0)
    assert all(
        inertia[i] <= inertia[(i + 1) % 3] + inertia[(i + 2) % 3] for i in range(3)
    )
    for name in ("main_thrust", "roll_torque", "pitch_torque", "yaw_torque"):
        assert mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, name) >= 0
    data = mujoco.MjData(model)
    data.qvel[:] = [0.1, -0.2, 0.3, 0.1, 0.2, -0.1]
    initial = data.qpos.copy()
    for _ in range(10):
        mujoco.mj_step(model, data)
    assert np.isfinite(data.qpos).all()
    assert np.all(np.abs(data.qpos[:3] - initial[:3]) > 0)
    assert not np.allclose(data.qpos[3:], initial[3:])


def test_initial_state_is_above_pad(model):
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    assert data.ncon == 0


def test_free_fall_and_hover(model):
    free = mujoco.MjData(model)
    hover = mujoco.MjData(model)
    initial_z = free.qpos[2]
    hover.ctrl[0] = 10 * 9.81
    for _ in range(50):
        mujoco.mj_step(model, free)
        mujoco.mj_step(model, hover)
    # For semi-implicit integration the 0.5 s displacement is ~1.25 m.
    assert free.qpos[2] == pytest.approx(initial_z - 1.250775, abs=0.02)
    assert hover.qpos[2] == pytest.approx(initial_z, abs=1e-7)
    assert np.isfinite(hover.qvel).all()


@pytest.mark.parametrize(
    ("position", "quaternion", "expected"),
    [
        ((0, 0, 1.19), (1, 0, 0, 0), ("foot_x_pos", "pad")),
        ((8, 0, 1.14), (1, 0, 0, 0), ("foot_x_pos", "ground")),
        ((0, 0, 0.24), (2**-0.5, 0, 2**-0.5, 0), ("rocket_body", "pad")),
        ((0, 0, 0.99), (1, 0, 0, 0), ("rocket_body", "pad")),
    ],
)
def test_contact_fixtures(model, position, quaternion, expected):
    data = mujoco.MjData(model)
    data.qpos[:3] = position
    data.qpos[3:7] = quaternion
    mujoco.mj_forward(model, data)
    assert frozenset(expected) in contacts(model, data)
