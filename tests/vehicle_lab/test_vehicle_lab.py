"""Unit and live-simulation tests for `apogee_vehicle_lab` (architect & Monte Carlo)."""

from __future__ import annotations

import json
import math

import numpy as np
import pytest
from apogee_material import VehicleSpec, validate_inertia_physical
from apogee_vehicle_lab import (
    CHI2_2DOF_95,
    PROPELLANT_SPECS,
    CustomVehicleParams,
    MonteCarloConfig,
    build_custom_vehicle_spec,
    compute_error_ellipse_95,
    design_vehicle,
    design_vehicle_with_spec,
    list_propellant_specs,
    list_vehicle_presets,
    run_monte_carlo,
)


def test_propellant_specs_real_densities_and_isp():
    kero = PROPELLANT_SPECS["kerolox"]
    meth = PROPELLANT_SPECS["methalox"]
    assert kero.oxidizer_density_kg_m3 == pytest.approx(1141.0)
    assert kero.fuel_density_kg_m3 == pytest.approx(810.0)
    assert kero.isp_sl_nominal_s == pytest.approx(282.0)
    assert kero.isp_vac_nominal_s == pytest.approx(311.0)

    assert meth.oxidizer_density_kg_m3 == pytest.approx(1141.0)
    assert meth.fuel_density_kg_m3 == pytest.approx(422.0)
    assert meth.isp_sl_nominal_s == pytest.approx(330.0)
    assert meth.isp_vac_nominal_s == pytest.approx(363.0)
    assert len(list_propellant_specs()) == 2
    assert len(list_vehicle_presets()) >= 4


def test_design_vehicle_analytical_masses_tsiolkovsky_and_json():
    params = CustomVehicleParams(
        hull_length_m=12.0,
        hull_radius_m=0.60,
        wall_thickness_mm=8.0,
        material_preset="al_li_2195",
        propellant_type="kerolox",
        engine_cluster=1,
        expansion_ratio=16.0,
        leg_span_m=2.4,
        grid_fin_area_m2=0.80,
        propellant_fraction=0.85,
        planet="earth",
    )
    spec, report = design_vehicle_with_spec(params)
    assert isinstance(spec, VehicleSpec)
    assert validate_inertia_physical(np.asarray(report["inertia_wet_kgm2"]))
    assert validate_inertia_physical(np.asarray(report["inertia_dry_kgm2"]))

    # Must be strictly JSON-serializable without NaN/Inf
    encoded = json.dumps(report, allow_nan=False)
    assert isinstance(encoded, str)

    # Mass conservation: component sum == dry_mass_kg, dry + prop == wet_mass_kg
    comp_sum = (
        report["hull_kg"]
        + report["tanks_kg"]
        + report["avionics_kg"]
        + report["engines_kg"]
        + report["legs_kg"]
        + report["grid_fins_kg"]
    )
    assert comp_sum == pytest.approx(report["dry_mass_kg"], abs=0.1)
    assert report["dry_mass_kg"] + report["propellant_kg"] == pytest.approx(
        report["wet_mass_kg"], abs=0.1
    )

    # Exact Tsiolkovsky Rocket Equation verification: dv = Isp * g0 * ln(m_wet / m_dry)
    expected_dv = (
        report["isp_effective_s"]
        * 9.80665
        * math.log(report["wet_mass_kg"] / report["dry_mass_kg"])
    )
    assert report["delta_v_mps"] == pytest.approx(expected_dv, rel=1e-3)
    assert report["isp_sl_s"] == pytest.approx(282.0, abs=0.05)
    assert report["isp_vac_s"] == pytest.approx(311.0, abs=0.05)
    assert report["twr_dry"] > report["twr_wet"] > 1.0
    assert report["max_bending_safety_factor"] > 1.0
    assert report["static_margin_wet_m"] == pytest.approx(
        report["cop_z_m"] - report["com_wet_z_m"], abs=1e-3
    )


def test_design_vehicle_material_propellant_and_planet_physics_trends():
    al_kero = design_vehicle(
        {"material_preset": "al_li_2195", "propellant_type": "kerolox"}
    )
    steel_kero = design_vehicle(
        {"material_preset": "steel_304l", "propellant_type": "kerolox"}
    )
    cfrp_kero = design_vehicle(
        {"material_preset": "carbon_composite", "propellant_type": "kerolox"}
    )
    al_meth = design_vehicle(
        {"material_preset": "al_li_2195", "propellant_type": "methalox"}
    )
    al_moon = design_vehicle(
        {
            "material_preset": "al_li_2195",
            "propellant_type": "methalox",
            "planet": "moon",
        }
    )

    # Density ordering: carbon_composite (1600) < al_li_2195 (2710) < steel_304l (8000)
    assert cfrp_kero["hull_kg"] < al_kero["hull_kg"] < steel_kero["hull_kg"]
    assert cfrp_kero["dry_mass_kg"] < al_kero["dry_mass_kg"] < steel_kero["dry_mass_kg"]
    assert cfrp_kero["delta_v_mps"] > al_kero["delta_v_mps"] > steel_kero["delta_v_mps"]

    # Methalox has lower bulk density (less mass in same tank volume) but higher Isp & higher delta-v
    assert al_meth["propellant_kg"] < al_kero["propellant_kg"]
    assert al_meth["isp_sl_s"] == pytest.approx(330.0, abs=0.05)
    assert al_meth["isp_vac_s"] == pytest.approx(363.0, abs=0.05)
    assert al_meth["delta_v_mps"] > al_kero["delta_v_mps"]

    # Moon vacuum uses vacuum Isp and lower lunar gravity -> much higher TWR & delta-v
    assert al_moon["isp_effective_s"] == pytest.approx(al_moon["isp_vac_s"], abs=0.05)
    assert al_moon["twr_wet"] > al_meth["twr_wet"] * 5.0
    assert al_moon["delta_v_mps"] > al_meth["delta_v_mps"]

    # Thicker hull wall raises bending safety factor
    thin = design_vehicle({"wall_thickness_mm": 3.0})
    thick = design_vehicle({"wall_thickness_mm": 11.0})
    assert thick["max_bending_safety_factor"] > thin["max_bending_safety_factor"]


def test_design_vehicle_validation_errors():
    with pytest.raises(ValueError, match="hull_length_m"):
        design_vehicle({"hull_length_m": 2.0})
    with pytest.raises(ValueError, match="propellant_type"):
        design_vehicle({"propellant_type": "hydrolox"})
    with pytest.raises(ValueError, match="material_preset"):
        design_vehicle({"material_preset": "unobtanium"})
    spec = build_custom_vehicle_spec({"engine_cluster": 9, "hull_radius_m": 1.0})
    assert spec.engine_cluster == "9_engine_octaweb"


def test_error_ellipse_95_known_rotated_distribution():
    rng = np.random.default_rng(123)
    theta_true = math.radians(35.0)
    rot = np.array(
        [
            [math.cos(theta_true), -math.sin(theta_true)],
            [math.sin(theta_true), math.cos(theta_true)],
        ]
    )
    sigma_major, sigma_minor = 3.0, 0.8
    raw = np.column_stack(
        [rng.normal(0.0, sigma_major, 4000), rng.normal(0.0, sigma_minor, 4000)]
    )
    pts = raw @ rot.T + np.array([1.5, -0.7])
    ell = compute_error_ellipse_95(pts)
    assert ell["mean_xy_m"][0] == pytest.approx(1.5, abs=0.15)
    assert ell["mean_xy_m"][1] == pytest.approx(-0.7, abs=0.15)
    assert ell["semi_major_m"] == pytest.approx(
        math.sqrt(CHI2_2DOF_95) * sigma_major, rel=0.08
    )
    assert ell["semi_minor_m"] == pytest.approx(
        math.sqrt(CHI2_2DOF_95) * sigma_minor, rel=0.08
    )
    assert ell["semi_major_m"] > ell["semi_minor_m"] > 0.0
    # Orientation matches mod pi
    angle_diff = abs(
        (ell["angle_rad"] - theta_true + math.pi / 2) % math.pi - math.pi / 2
    )
    assert angle_diff < 0.12


def test_run_monte_carlo_live_mujoco_dispersion_and_determinism():
    cfg = MonteCarloConfig(
        policy="autopilot",
        num_trials=4,
        base_seed=5100,
        scenario="windy",
        wind_speed_mps=4.5,
        wind_std_mps=1.5,
        turbulence=0.25,
        max_seconds=35.0,
    )
    res1 = run_monte_carlo(cfg)
    res2 = run_monte_carlo(cfg)
    assert res1 == res2
    json.dumps(res1, allow_nan=False)

    assert res1["num_trials"] == 4
    assert len(res1["trials"]) == 4
    assert res1["landing_rate"] >= 0.75
    assert 0.0 <= res1["cep50_m"] <= res1["cep90_m"]
    ell = res1["error_ellipse_95"]
    assert ell["semi_major_m"] >= ell["semi_minor_m"] >= 0.0
    assert ell["confidence"] == 0.95
    assert (
        res1["fuel_percentiles"]["p10"]
        <= res1["fuel_percentiles"]["p50"]
        <= res1["fuel_percentiles"]["p90"]
    )
    assert (
        res1["touchdown_vz_stats"]["max_mps"]
        >= res1["touchdown_vz_stats"]["p50_mps"]
        >= 0.0
    )

    for item in res1["trials"]:
        assert set(item.keys()) >= {
            "seed",
            "x_m",
            "y_m",
            "error_m",
            "outcome",
            "fuel_pct",
            "vz_mps",
            "peak_g",
        }
        assert item["error_m"] == pytest.approx(
            math.hypot(item["x_m"], item["y_m"]), abs=0.01
        )
