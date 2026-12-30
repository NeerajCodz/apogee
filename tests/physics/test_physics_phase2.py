"""Tests for Phase 2 physics integration: DroneshipMotionModel, 3D slosh CoM, and PropulsionModel cluster."""

from __future__ import annotations

import math

import mujoco
import numpy as np
import pytest

from apogee.physics import (
    DroneshipMotionModel,
    EngineClusterModel,
    PropellantSloshModel,
    PropulsionModel,
    ThermalAndLoadModel,
    build_vehicle_spec,
    compute_mass_properties,
    default_vehicle_spec,
    validate_inertia_physical,
)


def test_droneship_swell_bounds_determinism_and_analytical_velocities() -> None:
    ds1 = DroneshipMotionModel(seed=42)
    ds2 = DroneshipMotionModel(seed=42)
    ds3 = DroneshipMotionModel(seed=99)

    max_heave = 0.0
    max_pitch_deg = 0.0
    max_roll_deg = 0.0
    for i in range(400):
        t = i * 0.1
        p1 = ds1.pose_at(t)
        p2 = ds2.pose_at(t)
        np.testing.assert_allclose(p1.position_m, p2.position_m, atol=1e-15)
        np.testing.assert_allclose(p1.orientation_wxyz, p2.orientation_wxyz, atol=1e-15)
        assert math.hypot(*p1.orientation_wxyz) == pytest.approx(1.0, abs=1e-12)
        max_heave = max(max_heave, abs(p1.heave_m))
        max_pitch_deg = max(max_pitch_deg, math.degrees(abs(p1.pitch_rad)))
        max_roll_deg = max(max_roll_deg, math.degrees(abs(p1.roll_rad)))

    # Realistic open-ocean swell amplitudes within configured limits
    assert 0.35 < max_heave <= 0.80 + 1e-9
    assert 1.5 < max_pitch_deg <= 3.5 + 1e-9
    assert 2.0 < max_roll_deg <= 4.5 + 1e-9
    assert not np.allclose(ds1.pose_at(3.7).position_m, ds3.pose_at(3.7).position_m)

    # Analytical linear & world angular velocities match central finite differences
    t0 = 4.321
    eps = 1e-5
    p_mid = ds1.pose_at(t0)
    p_plus = ds1.pose_at(t0 + eps)
    p_minus = ds1.pose_at(t0 - eps)

    v_fd = (p_plus.position_m - p_minus.position_m) / (2.0 * eps)
    np.testing.assert_allclose(p_mid.linear_vel_mps, v_fd, rtol=1e-6, atol=1e-8)

    r_dot = (p_plus.rot_pad_to_world - p_minus.rot_pad_to_world) / (2.0 * eps)
    skew = r_dot @ p_mid.rot_pad_to_world.T
    omega_fd = np.array([skew[2, 1], skew[0, 2], skew[1, 0]], dtype=np.float64)
    np.testing.assert_allclose(
        p_mid.angular_vel_world_radps, omega_fd, rtol=1e-6, atol=1e-8
    )

    # Deck surface velocity includes rotational lever arm omega x (p - p_pad)
    pt = p_mid.position_m + np.array([5.0, -3.0, 0.0])
    v_surf = ds1.surface_velocity_at(pt, t0)
    expected_v_surf = p_mid.linear_vel_mps + np.cross(
        p_mid.angular_vel_world_radps, pt - p_mid.position_m
    )
    np.testing.assert_allclose(v_surf, expected_v_surf, atol=1e-12)


def test_droneship_mujoco_mocap_sync_transmits_deck_motion() -> None:
    xml = """
    <mujoco model="droneship_contact_test">
      <option timestep="0.005" gravity="0 0 -9.80665" integrator="implicitfast"/>
      <worldbody>
        <body name="pad_body" mocap="true" pos="0 0 0">
          <geom name="pad" type="cylinder" pos="0 0 -0.05" size="15 0.05"/>
        </body>
        <body name="probe" pos="0 0 0.25">
          <freejoint/>
          <inertial pos="0 0 -0.01" mass="100" diaginertia="10 10 10"/>
          <geom name="foot" type="sphere" size="0.15"/>
        </body>
      </worldbody>
    </mujoco>
    """
    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)
    pad_id = model.body("pad_body").id
    ds = DroneshipMotionModel(seed=17)

    # Place probe just above deck at t=0 and let it ride the moving barge for 1.5 s
    p0 = ds.pose_at(0.0)
    DroneshipMotionModel.sync_mujoco_mocap(model, data, pad_id, p0)
    data.qpos[0:3] = p0.position_m + np.array([0.0, 0.0, 0.16])
    mujoco.mj_forward(model, data)

    z_samples = []
    for step_idx in range(300):
        t = (step_idx + 1) * 0.005
        pose = ds.pose_at(t)
        DroneshipMotionModel.sync_mujoco_mocap(model, data, pad_id, pose)
        mujoco.mj_step(model, data)
        z_samples.append(float(data.qpos[2]))

    # Probe moves vertically with the heaving barge rather than staying at static z=0.15
    assert max(z_samples) - min(z_samples) > 0.25


def test_mass_properties_3d_slosh_lateral_com_and_propulsion_cluster_facade() -> None:
    spec = build_vehicle_spec("al_li_2195", engine_cluster="3_engine")
    lox = spec.lox_tank.max_propellant_kg * 0.8
    rp1 = spec.rp1_tank.max_propellant_kg * 0.8

    mp_nom = compute_mass_properties(spec, lox, rp1)
    mp_slosh = compute_mass_properties(
        spec,
        lox,
        rp1,
        lox_com_xy_m=(0.08, -0.04),
        rp1_com_xy_m=(0.05, -0.02),
    )

    assert mp_slosh.total_mass_kg == pytest.approx(mp_nom.total_mass_kg)
    expected_x = (lox * 0.08 + rp1 * 0.05) / mp_nom.total_mass_kg
    expected_y = (lox * -0.04 + rp1 * -0.02) / mp_nom.total_mass_kg
    assert mp_slosh.com_body_m[0] == pytest.approx(expected_x, rel=1e-12)
    assert mp_slosh.com_body_m[1] == pytest.approx(expected_y, rel=1e-12)
    assert mp_slosh.com_body_m[2] == pytest.approx(mp_nom.com_body_m[2], rel=1e-12)
    assert validate_inertia_physical(mp_slosh.inertia_diag_kgm2)

    # PropulsionModel integrates multi-engine cluster and engine-out seamlessly
    prop = PropulsionModel(spec)
    assert prop.num_engines == 3
    prop.reset(propellant_fraction=0.7, initial_throttle=0.8)
    prop.kill_engine(0)
    assert prop.engine_health == [False, True, True]
    for _ in range(30):
        out = prop.step(
            dt_s=0.01,
            action=np.array([1.0, 0.0, 0.0, 0.0]),
            ambient_pressure_pa=101_325.0,
            ambient_temp_k=288.15,
            com_body_m=mp_nom.com_body_m,
            altitude_agl_m=80.0,
            rot_body_to_world=np.eye(3),
        )
    assert out.pressure_ratio > 0.0
    assert out.asymmetric_torque_body_nm is not None
    assert float(np.linalg.norm(out.asymmetric_torque_body_nm)) > 1_000.0

    # Verify unified apogee.physics facade exports all Phase 2 classes
    s0 = default_vehicle_spec()
    assert isinstance(EngineClusterModel(s0), EngineClusterModel)
    assert isinstance(PropellantSloshModel(s0), PropellantSloshModel)
    assert isinstance(ThermalAndLoadModel(s0), ThermalAndLoadModel)
