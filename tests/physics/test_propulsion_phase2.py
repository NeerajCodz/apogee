"""Unit and physics conservation tests for Phase 2 propulsion, slosh, thermal, material, and aero."""

from __future__ import annotations

import math

import numpy as np
import pytest
from apogee_aerodynamics import (
    SUTTON_GRAVES_K_EARTH,
    SUTTON_GRAVES_K_MARS,
    AerodynamicsModel,
    AtmosphereModel,
    WindModel,
    mach_drag_factor,
    sutton_graves_heat_flux,
)
from apogee_material import (
    ENGINE_CLUSTER_PRESETS,
    HULL_MATERIAL_PRESETS,
    build_vehicle_spec,
    default_vehicle_spec,
    get_engine_cluster_preset,
    get_material,
    list_engine_cluster_presets,
    list_hull_presets,
)
from apogee_propulsion import (
    STANDARD_GRAVITY_MPS2,
    EngineClusterModel,
    PropellantSloshModel,
    ThermalAndLoadModel,
    isentropic_exit_pressure_ratio,
    solve_supersonic_exit_mach,
)


def test_material_thermal_properties_and_engine_cluster_presets() -> None:
    for key in HULL_MATERIAL_PRESETS:
        mat = get_material(key)
        assert mat.yield_strength_mpa is not None and mat.yield_strength_mpa > 200.0
        assert (
            mat.thermal_conductivity_w_mk is not None
            and mat.thermal_conductivity_w_mk > 0.0
        )
        assert mat.specific_heat_j_kg_k is not None and mat.specific_heat_j_kg_k > 100.0
        assert mat.emissivity is not None and 0.0 < mat.emissivity <= 1.0

    hull_list = list_hull_presets()
    assert len(hull_list) == len(HULL_MATERIAL_PRESETS)
    assert all("thermal_conductivity_w_mk" in item for item in hull_list)
    assert all("specific_heat_j_kg_k" in item for item in hull_list)

    assert set(ENGINE_CLUSTER_PRESETS) == {"1_engine", "3_engine", "9_engine_octaweb"}
    assert get_engine_cluster_preset(1).key == "1_engine"
    assert get_engine_cluster_preset(3).key == "3_engine"
    assert get_engine_cluster_preset(9).key == "9_engine_octaweb"
    assert len(list_engine_cluster_presets()) == 3

    # Every cluster must be geometrically balanced (centroid at (0, 0))
    for key, preset in ENGINE_CLUSTER_PRESETS.items():
        pts = np.array(preset.positions_xy_m, dtype=np.float64)
        assert pts.shape == (preset.num_engines, 2)
        np.testing.assert_allclose(pts.mean(axis=0), [0.0, 0.0], atol=1e-12)
        spec = build_vehicle_spec("al_li_2195", engine_cluster=key)
        assert spec.engine_cluster == key
        assert spec.to_metadata()["num_engines"] == preset.num_engines

    with pytest.raises(ValueError, match="unknown engine"):
        get_engine_cluster_preset(5)


def test_aerodynamics_sutton_graves_mach_drag_and_gust_injection() -> None:
    # Sutton-Graves exact scaling: q_dot = k * sqrt(rho / R_n) * v^3
    q1 = sutton_graves_heat_flux(1.0, 500.0, 0.6, k_sg=SUTTON_GRAVES_K_EARTH)
    q2 = sutton_graves_heat_flux(1.0, 1000.0, 0.6, k_sg=SUTTON_GRAVES_K_EARTH)
    assert q2 == pytest.approx(8.0 * q1, rel=1e-12)
    q_rho = sutton_graves_heat_flux(4.0, 500.0, 0.6, k_sg=SUTTON_GRAVES_K_EARTH)
    assert q_rho == pytest.approx(2.0 * q1, rel=1e-12)
    q_mars = sutton_graves_heat_flux(1.0, 500.0, 0.6, k_sg=SUTTON_GRAVES_K_MARS)
    assert q_mars > q1
    assert sutton_graves_heat_flux(0.0, 2000.0, 0.6) == 0.0

    # Transonic/supersonic wave drag curve
    assert mach_drag_factor(0.0) == pytest.approx(1.0)
    assert mach_drag_factor(0.5) == pytest.approx(1.0)
    assert mach_drag_factor(1.05) > 1.75
    assert mach_drag_factor(1.05) > mach_drag_factor(2.5) > 1.20

    # AerodynamicsModel returns heat_flux_w_m2 and reflects transonic drag rise
    spec = default_vehicle_spec()
    aero = AerodynamicsModel(spec)
    atmo = AtmosphereModel("earth").sample(1000.0)
    com = np.array([0.0, 0.0, -1.0])
    out_sub = aero.compute(
        vel_world_mps=np.array([0.0, 0.0, -120.0]),
        ang_vel_body_radps=np.zeros(3),
        rot_body_to_world=np.eye(3),
        wind_world_mps=np.zeros(3),
        atmo=atmo,
        com_body_m=com,
    )
    out_trans = aero.compute(
        vel_world_mps=np.array([0.0, 0.0, -350.0]),
        ang_vel_body_radps=np.zeros(3),
        rot_body_to_world=np.eye(3),
        wind_world_mps=np.zeros(3),
        atmo=atmo,
        com_body_m=com,
    )
    assert out_trans.mach > 1.0
    assert out_trans.heat_flux_w_m2 > out_sub.heat_flux_w_m2 * 10.0
    # Drag normalized by v^2 increases significantly at transonic Mach
    cd_eff_sub = abs(out_sub.force_body_n[2]) / (120.0**2)
    cd_eff_trans = abs(out_trans.force_body_n[2]) / (350.0**2)
    assert cd_eff_trans > cd_eff_sub * 1.5

    # Gust impulse injection works even with zero turbulence and decays smoothly
    wind = WindModel((2.0, 0.0, 0.0), turbulence_intensity=0.0, seed=1)
    base = wind.wind_at(20.0).copy()
    wind.inject_gust((12.0, -6.0, 0.0), decay_time_s=2.0)
    spiked = wind.wind_at(20.0)
    np.testing.assert_allclose(spiked - base, [12.0, -6.0, 0.0], atol=1e-12)
    for _ in range(100):
        wind.step(0.02)  # 2.0 s elapsed => e^-1 decay
    decayed = wind.wind_at(20.0) - base
    np.testing.assert_allclose(
        decayed, [12.0 * math.exp(-1.0), -6.0 * math.exp(-1.0), 0.0], rtol=1e-6
    )


def test_engine_cluster_asymmetric_torque_nozzle_pressure_and_conservation() -> None:
    # Isentropic nozzle checks
    m_e = solve_supersonic_exit_mach(16.0)
    assert 3.0 < m_e < 4.2
    pe_pc = isentropic_exit_pressure_ratio(16.0)
    assert 0.004 < pe_pc < 0.02

    spec = build_vehicle_spec("al_li_2195", engine_cluster="9_engine_octaweb")
    cluster = EngineClusterModel(spec, engine_cluster=9)
    cluster.reset(propellant_fraction=0.7, initial_throttle=0.0)
    com = np.array([0.0, 0.0, -1.0])
    dt = 0.01

    # 1. Spool-up with all 9 engines healthy -> zero asymmetric torque at zero gimbal
    for _ in range(60):
        out_healthy = cluster.step(
            dt_s=dt,
            action=np.array([1.0, 0.0, 0.0, 0.0]),
            ambient_pressure_pa=101_325.0,
            ambient_temp_k=288.15,
            com_body_m=com,
            altitude_agl_m=100.0,
            rot_body_to_world=np.eye(3),
        )
    assert out_healthy.engine_health == (True,) * 9
    assert out_healthy.thrust_n > 0.98 * spec.max_thrust_n
    np.testing.assert_allclose(
        out_healthy.asymmetric_torque_body_nm, [0.0, 0.0, 0.0], atol=1e-9
    )
    np.testing.assert_allclose(
        out_healthy.tvc_torque_body_nm, [0.0, 0.0, 0.0], atol=1e-9
    )
    assert out_healthy.chamber_pressure_pa > 9.0e6
    assert out_healthy.exit_pressure_pa > 50_000.0
    assert 0.5 < out_healthy.pressure_ratio < 1.5

    # Vacuum pressure ratio is orders of magnitude larger than sea level (plume bloom!)
    out_vac = cluster.step(
        dt_s=dt,
        action=np.array([1.0, 0.0, 0.0, 0.0]),
        ambient_pressure_pa=0.0,
        ambient_temp_k=250.0,
        com_body_m=com,
        altitude_agl_m=100.0,
        rot_body_to_world=np.eye(3),
    )
    assert out_vac.pressure_ratio > out_healthy.pressure_ratio * 1000.0

    # 2. Kill outer engine #1 (located at +X = +0.42 m, Y = 0) -> genuine asymmetric pitch torque!
    prop_before = cluster.propellant_kg
    cluster.kill_engine(1)
    assert cluster.engine_health[1] is False
    assert cluster.active_count == 8

    integrated_dm = 0.0
    for _ in range(50):
        out_eo = cluster.step(
            dt_s=dt,
            action=np.array([1.0, 0.0, 0.0, 0.0]),
            ambient_pressure_pa=101_325.0,
            ambient_temp_k=288.15,
            com_body_m=com,
            altitude_agl_m=100.0,
            rot_body_to_world=np.eye(3),
        )
        integrated_dm += out_eo.mass_flow_kg_s * dt

    # Exact Tsiolkovsky mass conservation across multi-engine fault
    assert prop_before - cluster.propellant_kg == pytest.approx(
        integrated_dm, rel=1e-10
    )
    assert out_eo.per_engine_thrust_n[1] == pytest.approx(0.0, abs=1e-2)
    assert out_eo.thrust_n == pytest.approx(spec.max_thrust_n * (8.0 / 9.0), rel=0.02)

    # Exact analytical verification: sum((r_i - r_CoM) x F_i)
    # Losing +X engine leaves unbalanced -X engine thrust (+Z), so r=(-0.42, 0, z) x F=(0, 0, +F_i) => +tau_y!
    expected_tvc = np.zeros(3)
    for i in range(9):
        f_i = np.array([0.0, 0.0, out_eo.per_engine_thrust_n[i]])
        expected_tvc += np.cross(cluster.engine_positions_body_m[i] - com, f_i)
    np.testing.assert_allclose(out_eo.tvc_torque_body_nm, expected_tvc, rtol=1e-12)
    assert out_eo.asymmetric_torque_body_nm[1] > 3_000.0
    assert abs(out_eo.asymmetric_torque_body_nm[0]) < 1e-9

    with pytest.raises(ValueError, match="out of range"):
        cluster.kill_engine(9)


def test_propellant_slosh_com_shift_baffle_damping_and_dry_limit() -> None:
    spec = default_vehicle_spec()
    slosh_low = PropellantSloshModel(spec, baffle_damping_ratio=0.05)
    slosh_high = PropellantSloshModel(spec, baffle_damping_ratio=0.35)
    lox = spec.lox_tank.max_propellant_kg * 0.7
    rp1 = spec.rp1_tank.max_propellant_kg * 0.7
    m_tot = spec.dry_mass_kg + lox + rp1

    # Zero lateral accel -> zero slosh
    out0 = slosh_low.step(
        dt_s=0.01,
        lox_kg=lox,
        rp1_kg=rp1,
        total_mass_kg=m_tot,
        com_z_m=-1.0,
        proper_accel_body_mps2=np.array([0.0, 0.0, 12.0]),
    )
    np.testing.assert_array_equal(out0.slosh_xy_m, [0.0, 0.0])
    np.testing.assert_array_equal(out0.com_body_m, [0.0, 0.0, -1.0])
    np.testing.assert_array_equal(out0.slosh_force_body_n, [0.0, 0.0, 0.0])

    # Apply lateral proper acceleration (+4 m/s^2 along +X) -> liquid sloshes toward -X
    for _ in range(40):
        o_lo = slosh_low.step(
            dt_s=0.01,
            lox_kg=lox,
            rp1_kg=rp1,
            total_mass_kg=m_tot,
            com_z_m=-1.0,
            proper_accel_body_mps2=np.array([4.0, 0.0, 12.0]),
        )
        o_hi = slosh_high.step(
            dt_s=0.01,
            lox_kg=lox,
            rp1_kg=rp1,
            total_mass_kg=m_tot,
            com_z_m=-1.0,
            proper_accel_body_mps2=np.array([4.0, 0.0, 12.0]),
        )
    assert o_lo.slosh_xy_m[0] < -0.01
    assert o_lo.com_body_m[0] < 0.0
    assert abs(o_lo.slosh_force_body_n[0]) > 10.0
    # Exact CoM shift conservation
    expected_com_x = (
        o_lo.lox_slosh_mass_kg * o_lo.lox_slosh_xy_m[0]
        + o_lo.rp1_slosh_mass_kg * o_lo.rp1_slosh_xy_m[0]
    ) / m_tot
    assert o_lo.com_body_m[0] == pytest.approx(expected_com_x, rel=1e-12)

    # Free ring-down after removing lateral excitation: higher baffle damping decays faster
    for _ in range(150):
        o_lo = slosh_low.step(
            dt_s=0.01,
            lox_kg=lox,
            rp1_kg=rp1,
            total_mass_kg=m_tot,
            com_z_m=-1.0,
            proper_accel_body_mps2=np.array([0.0, 0.0, 12.0]),
        )
        o_hi = slosh_high.step(
            dt_s=0.01,
            lox_kg=lox,
            rp1_kg=rp1,
            total_mass_kg=m_tot,
            com_z_m=-1.0,
            proper_accel_body_mps2=np.array([0.0, 0.0, 12.0]),
        )
    assert abs(o_hi.slosh_xy_m[0]) < abs(o_lo.slosh_xy_m[0])

    # Dry tanks produce zero slosh and zero reaction loads
    o_dry = slosh_low.step(
        dt_s=0.01,
        lox_kg=0.0,
        rp1_kg=0.0,
        total_mass_kg=spec.dry_mass_kg,
        com_z_m=-1.2,
        proper_accel_body_mps2=np.array([10.0, 5.0, 12.0]),
    )
    np.testing.assert_array_equal(o_dry.slosh_xy_m, [0.0, 0.0])
    np.testing.assert_array_equal(o_dry.slosh_force_body_n, [0.0, 0.0, 0.0])


def test_thermal_aero_heating_structural_yield_stress_and_leg_dampers() -> None:
    specs = {k: build_vehicle_spec(k) for k in HULL_MATERIAL_PRESETS}
    models = {k: ThermalAndLoadModel(s) for k, s in specs.items()}
    for m in models.values():
        m.reset(ambient_temp_k=288.15)

    # 1. Under identical high thrust + bending torque, stress_ratio scales inversely with yield strength
    stress_ratios = {}
    for k, m in models.items():
        out = m.step(
            dt_s=0.02,
            air_density_kgm3=1.225,
            airspeed_mps=40.0,
            ambient_temp_k=288.15,
            throttle=1.0,
            total_mass_kg=3000.0,
            thrust_body_n=np.array([0.0, 0.0, 75_000.0]),
            aero_force_body_n=np.array([2_000.0, 0.0, 5_000.0]),
            bending_torque_body_nm=np.array([0.0, 120_000.0, 0.0]),
            ground_contact_n=0.0,
            leg_deploy=0.0,
        )
        stress_ratios[k] = out.stress_ratio
        expected_g = np.linalg.norm([2_000.0, 0.0, 80_000.0]) / (
            3000.0 * STANDARD_GRAVITY_MPS2
        )
        assert out.g_load == pytest.approx(expected_g, rel=1e-9)
        assert out.leg_stroke_m == 0.0

    # Steel 304L (290 MPa) > Al-Li 2195 (520 MPa) > Carbon Composite (600 MPa)
    assert (
        stress_ratios["steel_304l"]
        > stress_ratios["al_li_2195"]
        > stress_ratios["carbon_composite"]
    )

    # 2. Supersonic reentry aero-heating raises hull temperature significantly, then cools radiatively
    m_al = ThermalAndLoadModel(specs["al_li_2195"])
    m_al.reset(ambient_temp_k=250.0)
    for _ in range(200):
        out_hot = m_al.step(
            dt_s=0.05,
            air_density_kgm3=0.40,
            airspeed_mps=850.0,
            ambient_temp_k=250.0,
            throttle=0.8,
            total_mass_kg=2600.0,
            thrust_body_n=np.array([0.0, 0.0, 60_000.0]),
            aero_force_body_n=np.array([0.0, 0.0, 40_000.0]),
            bending_torque_body_nm=np.zeros(3),
        )
    assert out_hot.aero_heat_flux_w_m2 > 50_000.0
    assert out_hot.hull_temp_k > 270.0
    assert out_hot.nozzle_temp_k > 900.0
    peak_hull = out_hot.hull_temp_k
    peak_noz = out_hot.nozzle_temp_k

    # Cut throttle and slow down -> radiative + convective cooling lowers both hull & nozzle temps
    for _ in range(200):
        out_cool = m_al.step(
            dt_s=0.05,
            air_density_kgm3=1.225,
            airspeed_mps=5.0,
            ambient_temp_k=250.0,
            throttle=0.0,
            total_mass_kg=2600.0,
            thrust_body_n=np.zeros(3),
            aero_force_body_n=np.zeros(3),
            bending_torque_body_nm=np.zeros(3),
            ground_contact_n=35_000.0,
            leg_deploy=1.0,
        )
    assert out_cool.hull_temp_k < peak_hull
    assert out_cool.nozzle_temp_k < peak_noz
    # Landing leg hydraulic dampers compress under ground contact when deployed
    assert 0.10 < out_cool.leg_stroke_m <= m_al.leg_max_stroke_m
    assert out_cool.leg_load_n == pytest.approx(35_000.0)
