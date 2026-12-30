"""Unit and conservation-law tests for the realistic rocket physics core."""

from __future__ import annotations

import math

import mujoco
import numpy as np
import pytest

from apogee.physics import (
    HULL_MATERIAL_PRESETS,
    MATERIALS,
    PLANETS,
    STANDARD_GRAVITY_MPS2,
    AerodynamicsModel,
    AtmosphereModel,
    PropulsionModel,
    WindModel,
    build_vehicle_spec,
    compute_mass_properties,
    default_vehicle_spec,
    frustum_shell_inertia,
    get_material,
    get_planet,
    hollow_cylinder_inertia,
    solid_cylinder_inertia,
    sync_mujoco_mass_properties,
    validate_inertia_physical,
)


def test_material_database_exact_si_densities() -> None:
    expected = {
        "al_li_2195": 2710.0,
        "steel_304l": 8000.0,
        "carbon_composite": 1600.0,
        "inconel_718": 8190.0,
        "ti_6al_4v": 4430.0,
        "lox": 1141.0,
        "rp1": 810.0,
        "ch4": 422.0,
    }
    for key, density in expected.items():
        assert key in MATERIALS
        assert get_material(key).density_kg_m3 == pytest.approx(density)
    with pytest.raises(ValueError, match="unknown material"):
        get_material("unobtainium")


def test_hull_material_presets_change_mass_com_and_inertia() -> None:
    specs = {key: build_vehicle_spec(key) for key in HULL_MATERIAL_PRESETS}
    # Default Al-Li dry mass must be realistic (~1,500–2,200 kg)
    assert 1500.0 <= specs["al_li_2195"].dry_mass_kg <= 2200.0
    assert specs["carbon_composite"].dry_mass_kg < specs["al_li_2195"].dry_mass_kg
    assert specs["al_li_2195"].dry_mass_kg < specs["steel_304l"].dry_mass_kg

    props = {
        key: compute_mass_properties(
            spec,
            spec.lox_tank.max_propellant_kg,
            spec.rp1_tank.max_propellant_kg,
        )
        for key, spec in specs.items()
    }
    # Heavier steel hull shifts dry/wet CoM closer to hull geometric center (z=0)
    assert props["steel_304l"].com_body_m[2] > props["al_li_2195"].com_body_m[2]
    assert props["al_li_2195"].com_body_m[2] > props["carbon_composite"].com_body_m[2]
    # Inertia strictly increases with hull density
    assert (
        props["carbon_composite"].inertia_diag_kgm2[0]
        < props["al_li_2195"].inertia_diag_kgm2[0]
        < props["steel_304l"].inertia_diag_kgm2[0]
    )
    for p in props.values():
        assert validate_inertia_physical(p.inertia_diag_kgm2)


def test_geometry_inertia_primitives_exact_limits() -> None:
    # Thin cylindrical shell limit of frustum (r_bottom == r_top == R)
    m, r, h = 100.0, 0.5, 2.0
    (ix, iy, iz), zc = frustum_shell_inertia(m, r, r, h)
    assert zc == pytest.approx(0.5 * h)
    assert iz == pytest.approx(m * r * r)
    assert ix == pytest.approx(m * (0.5 * r * r + h * h / 12.0))
    assert iy == pytest.approx(ix)

    # Hollow cone limit (r_top == 0)
    (ix_c, _, iz_c), zc_c = frustum_shell_inertia(m, r, 0.0, h)
    assert zc_c == pytest.approx(h / 3.0)
    assert iz_c == pytest.approx(0.5 * m * r * r)
    assert ix_c == pytest.approx(m * (0.25 * r * r + h * h / 18.0))

    # Solid vs hollow cylinder check
    assert solid_cylinder_inertia(10.0, 0.25, 2.0) == pytest.approx(
        hollow_cylinder_inertia(10.0, 0.0, 0.25, 2.0)
    )


def test_mass_com_and_parallel_axis_inertia_exact_conservation() -> None:
    spec = default_vehicle_spec()
    for frac in (1.0, 0.6, 0.25, 0.0):
        lox = spec.lox_tank.max_propellant_kg * frac
        rp1 = spec.rp1_tank.max_propellant_kg * frac
        props = compute_mass_properties(spec, lox, rp1)

        assert props.total_mass_kg == pytest.approx(spec.dry_mass_kg + lox + rp1)
        assert props.propellant_fraction == pytest.approx(frac)

        # Verify liquid column heights from real densities & tank cross-sections
        expected_lox_h = (lox / 1141.0) / (math.pi * spec.lox_tank.radius_m**2)
        expected_rp1_h = (rp1 / 810.0) / (math.pi * spec.rp1_tank.radius_m**2)
        assert props.lox_fill_height_m == pytest.approx(expected_lox_h)
        assert props.rp1_fill_height_m == pytest.approx(expected_rp1_h)
        assert props.lox_fill_height_m <= spec.lox_tank.height_m
        assert props.rp1_fill_height_m <= spec.rp1_tank.height_m

        # Independently re-compute CoM & Parallel Axis Theorem inertia tensor
        items: list[tuple[float, np.ndarray, np.ndarray]] = [
            (
                c.mass_kg,
                np.asarray(c.com_body_m, dtype=np.float64),
                np.diag(c.inertia_diag_kgm2),
            )
            for c in spec.components
        ]
        if lox > 0.0:
            items.append(
                (
                    lox,
                    np.array(
                        [0.0, 0.0, spec.lox_tank.z_bottom_m + 0.5 * expected_lox_h]
                    ),
                    np.diag(
                        solid_cylinder_inertia(
                            lox, spec.lox_tank.radius_m, expected_lox_h
                        )
                    ),
                )
            )
        if rp1 > 0.0:
            items.append(
                (
                    rp1,
                    np.array(
                        [0.0, 0.0, spec.rp1_tank.z_bottom_m + 0.5 * expected_rp1_h]
                    ),
                    np.diag(
                        solid_cylinder_inertia(
                            rp1, spec.rp1_tank.radius_m, expected_rp1_h
                        )
                    ),
                )
            )
        total_m = sum(m for m, _, _ in items)
        com_ref = sum(m * r for m, r, _ in items) / total_m
        inertia_ref = np.zeros((3, 3))
        for m, r, i_loc in items:
            d = r - com_ref
            inertia_ref += i_loc + m * (
                float(np.dot(d, d)) * np.eye(3) - np.outer(d, d)
            )

        np.testing.assert_allclose(props.com_body_m, com_ref, atol=1e-12)
        np.testing.assert_allclose(props.inertia_tensor_kgm2, inertia_ref, rtol=1e-12)
        np.testing.assert_allclose(
            props.inertia_diag_kgm2, np.diag(inertia_ref), rtol=1e-12
        )
        assert validate_inertia_physical(props.inertia_diag_kgm2)

    # Burning propellant from full -> empty shifts CoM noticeably downward
    full = compute_mass_properties(
        spec, spec.lox_tank.max_propellant_kg, spec.rp1_tank.max_propellant_kg
    )
    empty = compute_mass_properties(spec, 0.0, 0.0)
    assert full.com_body_m[2] > empty.com_body_m[2] + 0.20
    assert full.inertia_diag_kgm2[0] > empty.inertia_diag_kgm2[0]


def test_mujoco_dynamic_mass_com_inertia_update_affects_dynamics() -> None:
    xml = """
    <mujoco model="mass_sync_test">
      <option timestep="0.005" gravity="0 0 0" integrator="RK4"/>
      <worldbody>
        <body name="rocket" pos="0 0 10">
          <freejoint name="root"/>
          <inertial pos="0 0 -1.0" mass="1000" diaginertia="1000 1000 200"/>
          <geom type="cylinder" size="0.6 6.0" contype="0" conaffinity="0"/>
        </body>
      </worldbody>
    </mujoco>
    """
    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)
    body_id = model.body("rocket").id
    spec = default_vehicle_spec()

    full = compute_mass_properties(
        spec, spec.lox_tank.max_propellant_kg, spec.rp1_tank.max_propellant_kg
    )
    empty = compute_mass_properties(spec, 0.0, 0.0)

    def measure_response(props):
        mujoco.mj_resetData(model, data)
        sync_mujoco_mass_properties(model, data, body_id, props)
        mujoco.mj_forward(model, data)
        # Apply a known horizontal force at the body geometric origin (0, 0, 10)
        # via mj_applyFT so shifted body_ipos directly changes the lever arm!
        force_world = np.array([10_000.0, 0.0, 0.0], dtype=np.float64)
        torque_world = np.zeros(3, dtype=np.float64)
        point_world = data.xpos[body_id].copy()
        data.qfrc_applied[:] = 0.0
        mujoco.mj_applyFT(
            model,
            data,
            force_world,
            torque_world,
            point_world,
            body_id,
            data.qfrc_applied,
        )
        mujoco.mj_forward(model, data)
        # qacc[0:3] is body-origin linear accel; subtract alpha x (r_origin - r_CoM)
        # to recover CoM acceleration a_CoM = F / m!
        ang_acc_y = float(data.qacc[4])
        origin_acc_x = float(data.qacc[0])
        z_com = float(props.com_body_m[2])
        com_acc_x = origin_acc_x - ang_acc_y * (-z_com)
        return com_acc_x, ang_acc_y

    ax_full, wy_full = measure_response(full)
    ax_empty, wy_empty = measure_response(empty)

    # Exact F = m*a verification
    assert ax_full == pytest.approx(10_000.0 / full.total_mass_kg, rel=1e-6)
    assert ax_empty == pytest.approx(10_000.0 / empty.total_mass_kg, rel=1e-6)
    assert ax_empty > ax_full * 1.5

    # Exact tau = (r_origin - r_CoM) x F -> tau_y = (-z_com) * Fx, alpha_y = tau_y / Iyy
    expected_wy_full = (-float(full.com_body_m[2]) * 10_000.0) / float(
        full.inertia_diag_kgm2[1]
    )
    expected_wy_empty = (-float(empty.com_body_m[2]) * 10_000.0) / float(
        empty.inertia_diag_kgm2[1]
    )
    assert wy_full == pytest.approx(expected_wy_full, rel=1e-6)
    assert wy_empty == pytest.approx(expected_wy_empty, rel=1e-6)
    assert abs(wy_empty - wy_full) > 0.05

    # Verify sync_mujoco_mass_properties never clobbers live qpos/qvel/time
    data.qpos[:3] = [3.5, -2.1, 27.4]
    data.qvel[:3] = [1.2, -0.8, -9.5]
    data.time = 4.25
    sync_mujoco_mass_properties(model, data, body_id, empty)
    np.testing.assert_allclose(data.qpos[:3], [3.5, -2.1, 27.4])
    np.testing.assert_allclose(data.qvel[:3], [1.2, -0.8, -9.5])
    assert data.time == pytest.approx(4.25)


def test_planetary_gravity_atmosphere_and_seeded_wind() -> None:
    assert set(PLANETS) == {"earth", "mars", "moon"}
    earth = AtmosphereModel("earth")
    s0 = earth.sample(0.0)
    s8500 = earth.sample(8500.0)
    assert s0.gravity_mps2 == pytest.approx(9.80665)
    assert s0.density_kgm3 == pytest.approx(1.225)
    assert s8500.density_kgm3 == pytest.approx(1.225 / math.e, rel=1e-6)
    expected_g_100k = 9.80665 * (6_371_000.0 / (6_371_000.0 + 100_000.0)) ** 2
    assert earth.gravity_at(100_000.0) == pytest.approx(expected_g_100k, rel=1e-12)
    assert earth.gravity_at(100_000.0) < s0.gravity_mps2

    moon = AtmosphereModel("moon")
    sm = moon.sample(50.0)
    assert sm.density_kgm3 == 0.0
    assert sm.pressure_pa == 0.0
    assert sm.gravity_mps2 == pytest.approx(
        1.625 * (1_737_400.0 / 1_737_450.0) ** 2, rel=1e-12
    )

    mars = AtmosphereModel("mars")
    assert mars.sample(0.0).gravity_mps2 == pytest.approx(3.72076)
    assert mars.sample(0.0).density_kgm3 == pytest.approx(0.020)

    custom = AtmosphereModel("earth", gravity_override_mps2=5.0)
    assert custom.gravity_at(0.0) == pytest.approx(5.0)

    with pytest.raises(ValueError, match="unknown planet"):
        get_planet("jupiter")

    # Seeded wind determinism + boundary layer shear
    w1 = WindModel((10.0, 0.0, 0.0), turbulence_intensity=2.0, seed=42)
    w2 = WindModel((10.0, 0.0, 0.0), turbulence_intensity=2.0, seed=42)
    w3 = WindModel((10.0, 0.0, 0.0), turbulence_intensity=2.0, seed=99)
    for _ in range(50):
        g1 = w1.step(0.02)
        g2 = w2.step(0.02)
        g3 = w3.step(0.02)
    np.testing.assert_allclose(g1, g2, atol=1e-15)
    assert not np.allclose(g1, g3)

    steady = WindModel((10.0, 0.0, 0.0), turbulence_intensity=0.0, seed=1)
    assert steady.wind_at(60.0)[0] > steady.wind_at(5.0)[0] > 0.0


def test_aerodynamics_cop_com_moment_stabilization_and_vacuum() -> None:
    spec = default_vehicle_spec()
    aero = AerodynamicsModel(spec)
    earth_atmo = AtmosphereModel("earth").sample(100.0)
    moon_atmo = AtmosphereModel("moon").sample(100.0)
    props = compute_mass_properties(
        spec, spec.lox_tank.max_propellant_kg, spec.rp1_tank.max_propellant_kg
    )

    # Tilted nose +10 deg toward +X (rotation around +Y) while falling straight down
    theta = math.radians(10.0)
    c, s = math.cos(theta), math.sin(theta)
    rot_y = np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=np.float64)

    out = aero.compute(
        vel_world_mps=np.array([0.0, 0.0, -30.0]),
        ang_vel_body_radps=np.zeros(3),
        rot_body_to_world=rot_y,
        wind_world_mps=np.zeros(3),
        atmo=earth_atmo,
        com_body_m=props.com_body_m,
    )
    assert out.dynamic_pressure_pa == pytest.approx(
        0.5 * earth_atmo.density_kgm3 * 900.0
    )
    assert out.force_world_n[2] > 0.0  # Upward drag opposing downward fall
    assert out.cop_body_m[2] > props.com_body_m[2]
    # Because CoP is above CoM, lateral airflow during tail-first descent produces a
    # negative Y restoring torque opposing the +10 deg Y tilt!
    assert out.torque_body_nm[1] < 0.0

    # Shifting CoM lower increases the CoP-CoM lever arm and restores torque even harder
    lower_com = props.com_body_m + np.array([0.0, 0.0, -1.0])
    out_lower = aero.compute(
        vel_world_mps=np.array([0.0, 0.0, -30.0]),
        ang_vel_body_radps=np.zeros(3),
        rot_body_to_world=rot_y,
        wind_world_mps=np.zeros(3),
        atmo=earth_atmo,
        com_body_m=lower_com,
    )
    assert abs(out_lower.torque_body_nm[1]) > abs(out.torque_body_nm[1])

    # Rotational damping opposes angular rate
    out_spin = aero.compute(
        vel_world_mps=np.array([0.0, 0.0, -10.0]),
        ang_vel_body_radps=np.array([0.5, -0.4, 0.3]),
        rot_body_to_world=np.eye(3),
        wind_world_mps=np.zeros(3),
        atmo=earth_atmo,
        com_body_m=props.com_body_m,
    )
    assert out_spin.torque_body_nm[0] < 0.0
    assert out_spin.torque_body_nm[1] > 0.0
    assert out_spin.torque_body_nm[2] < 0.0

    # Vacuum (Moon) produces identically zero aerodynamic forces and torques
    out_vac = aero.compute(
        vel_world_mps=np.array([20.0, -15.0, -40.0]),
        ang_vel_body_radps=np.array([1.0, 1.0, 1.0]),
        rot_body_to_world=rot_y,
        wind_world_mps=np.array([5.0, 0.0, 0.0]),
        atmo=moon_atmo,
        com_body_m=props.com_body_m,
    )
    np.testing.assert_array_equal(out_vac.force_world_n, np.zeros(3))
    np.testing.assert_array_equal(out_vac.torque_body_nm, np.zeros(3))


def test_propulsion_tsiolkovsky_conservation_tvc_gimbal_and_flameout() -> None:
    spec = default_vehicle_spec()
    prop = PropulsionModel(spec)
    prop.reset(propellant_fraction=0.5, initial_throttle=0.0)
    initial_prop = prop.propellant_kg
    com = np.array([0.0, 0.0, -1.0])
    dt = 0.01

    # 1. Verify throttle lag, gimbal slew limit, and exact mass conservation over 200 steps
    integrated_mdot = 0.0
    prev_throttle = 0.0
    for step_idx in range(200):
        out = prop.step(
            dt_s=dt,
            action=np.array([1.0, 1.0, -0.5, 0.5]),
            ambient_pressure_pa=101_325.0,
            ambient_temp_k=288.15,
            com_body_m=com,
            altitude_agl_m=100.0,
            rot_body_to_world=np.eye(3),
        )
        integrated_mdot += out.mass_flow_kg_s * dt
        if step_idx == 0:
            # First-order lag means throttle does not jump instantaneously to 1.0
            assert 0.0 < out.throttle < 0.5
            # Slew-rate limit clamps single-step gimbal change
            assert out.gimbal_rad[0] == pytest.approx(
                spec.gimbal_rate_limit_rad_s * dt, rel=1e-6
            )
        assert out.throttle >= prev_throttle - 1e-12
        prev_throttle = out.throttle

    burned = initial_prop - prop.propellant_kg
    assert burned > 40.0
    assert burned == pytest.approx(integrated_mdot, rel=1e-10)
    assert burned == pytest.approx(prop.total_burned_kg, rel=1e-12)

    # Check exact TVC torque = (r_nozzle - r_CoM) x F_thrust_body
    nozzle_pos = np.array([0.0, 0.0, spec.nozzle_z_m])
    expected_tvc = np.cross(nozzle_pos - com, out.thrust_vector_body_n)
    np.testing.assert_allclose(out.tvc_torque_body_nm, expected_tvc, rtol=1e-12)
    # Positive gimbal_pitch_cmd produces positive pitch torque (+tau_y)
    assert out.tvc_torque_body_nm[1] > 0.0
    # Negative gimbal_yaw_cmd produces negative X torque (-tau_x)
    assert out.tvc_torque_body_nm[0] < 0.0
    # Positive rcs_roll_cmd produces positive Z roll torque
    assert out.rcs_torque_body_nm[2] == pytest.approx(0.5 * spec.rcs_roll_torque_nm)
    # Nozzle heated up significantly under full thrust
    assert out.nozzle_temp_k > 900.0

    # 2. Isp increases from sea level to vacuum
    assert prop.isp_at_pressure(101_325.0) == pytest.approx(spec.isp_sl_s)
    assert prop.isp_at_pressure(0.0) == pytest.approx(spec.isp_vac_s)
    assert prop.isp_at_pressure(0.0) > prop.isp_at_pressure(101_325.0)

    # 3. Ground effect increases thrust near pad without burning extra fuel
    prop_ge = PropulsionModel(spec)
    prop_ge.reset(propellant_fraction=0.5, initial_throttle=1.0)
    out_high = prop_ge.step(
        dt_s=dt,
        action=np.array([1.0, 0.0, 0.0, 0.0]),
        ambient_pressure_pa=101_325.0,
        ambient_temp_k=288.15,
        com_body_m=com,
        altitude_agl_m=200.0,
        rot_body_to_world=np.eye(3),
    )
    prop_ge.reset(propellant_fraction=0.5, initial_throttle=1.0)
    out_low = prop_ge.step(
        dt_s=dt,
        action=np.array([1.0, 0.0, 0.0, 0.0]),
        ambient_pressure_pa=101_325.0,
        ambient_temp_k=288.15,
        com_body_m=com,
        altitude_agl_m=0.5,
        rot_body_to_world=np.eye(3),
    )
    assert out_low.thrust_n > out_high.thrust_n * 1.05
    assert out_low.dm_burned_kg == pytest.approx(out_high.dm_burned_kg, rel=1e-12)

    # 4. Dry-out flameout: thrust drops strictly to zero once propellant hits 0
    prop_dry = PropulsionModel(spec)
    prop_dry.reset(propellant_fraction=0.0005, initial_throttle=1.0)
    for _ in range(20):
        last = prop_dry.step(
            dt_s=0.05,
            action=np.array([1.0, 0.0, 0.0, 0.0]),
            ambient_pressure_pa=101_325.0,
            ambient_temp_k=288.15,
            com_body_m=com,
            altitude_agl_m=100.0,
            rot_body_to_world=np.eye(3),
        )
    assert prop_dry.propellant_kg == 0.0
    assert last.thrust_n == 0.0
    assert last.mass_flow_kg_s == 0.0
    # Tsiolkovsky conservation check at high altitude (no ground effect)
    assert out_high.thrust_n == pytest.approx(
        out_high.mass_flow_kg_s * out_high.isp_s * STANDARD_GRAVITY_MPS2, rel=1e-6
    )


def test_modular_packages_direct_imports_and_gravity_model() -> None:
    import apogee_aerodynamics
    import apogee_material
    import apogee_physics

    assert apogee_material.get_material("al_li_2195").density_kg_m3 == 2710.0
    assert apogee_aerodynamics.ground_effect_factor(
        0.0, gain=0.10, scale_m=3.0
    ) == pytest.approx(1.10)
    g_earth = apogee_physics.GravityModel("earth")
    np.testing.assert_allclose(g_earth.vector_world_at(0.0), [0.0, 0.0, -9.80665])
    assert g_earth.magnitude_at(10_000.0) < g_earth.magnitude_at(0.0)
