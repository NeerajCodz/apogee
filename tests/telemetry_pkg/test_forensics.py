"""Tests for apogee_telemetry post-flight forensics, Rocket Equation Delta-V accounting, and v2 EKF validation."""

from __future__ import annotations

import csv
import io
import json
import math
from pathlib import Path

import numpy as np
import pytest
from apogee_telemetry import analyze_flight, export_csv

from apogee.telemetry.v2 import (
    TelemetryError,
    build_recording_v2,
    build_sample_v2,
    parse_recording_v2,
)

_REPO_ROOT = Path(__file__).resolve().parents[2]
_DEMO_V2_PATH = _REPO_ROOT / "apps" / "viewer" / "realistic-demo-v2.json"


def _make_synthetic_recording(
    *,
    duration_s: float = 5.0,
    dt_s: float = 0.05,
    v0_z: float = -20.0,
    lateral_accel: float = 0.0,
    g0: float = 9.80665,
    m0: float = 3400.0,
    dry_mass: float = 2000.0,
    isp: float = 282.0,
    outcome: str = "landed",
    fault_overrides: dict[int, dict[str, object]] | None = None,
    quat_fn=None,
) -> dict:
    """Build an analytically exact synthetic Telemetry v2 recording for verification."""
    n = round(duration_s / dt_s) + 1
    a_net_z = -v0_z / duration_s  # decelerate from v0_z to 0 in duration_s
    a_thrust_z = a_net_z + g0

    samples = []
    pos = np.array([0.0, 0.0, 60.0], dtype=np.float64)
    vel = np.array([0.0, 0.0, v0_z], dtype=np.float64)
    mass = m0

    for i in range(n):
        t = i * dt_s
        # Optional oscillatory lateral steering acceleration (zero net lateral dv, nonzero steering loss!)
        a_lat_x = lateral_accel * math.sin(2.0 * math.pi * t / duration_s)
        a_thrust_vec = np.array([a_lat_x, 0.0, a_thrust_z], dtype=np.float64)
        thrust_vec = mass * a_thrust_vec
        thrust_mag = float(np.linalg.norm(thrust_vec))
        prop_kg = max(0.0, mass - dry_mass)
        prop_frac = min(1.0, prop_kg / 1800.0)
        q = [1.0, 0.0, 0.0, 0.0] if quat_fn is None else quat_fn(i, t)

        phys: dict[str, object] = {
            "mass_kg": mass,
            "propellant_kg": prop_kg,
            "propellant_fraction": prop_frac,
            "lox_fraction": prop_frac,
            "fuel_fraction": prop_frac,
            "com_body_m": [0.0, 0.0, -0.9],
            "cop_body_m": [0.0, 0.0, 0.5],
            "inertia_diag_kgm2": [48000.0, 48000.0, 1200.0],
            "thrust_n": thrust_mag,
            "thrust_vector_world_n": thrust_vec.tolist(),
            "gimbal_rad": [0.0, 0.0],
            "rcs_torque_body_nm": [0.0, 0.0, 0.0],
            "wind_world_mps": [0.0, 0.0, 0.0],
            "drag_world_n": [0.0, 0.0, 0.0],
            "gravity_world_mps2": [0.0, 0.0, -g0],
            "dynamic_pressure_pa": 0.0,
            "air_density_kgm3": 1.225,
            "mach": 0.0,
            "nozzle_temp_k": 900.0,
            "leg_deploy": 1.0 if i > n // 2 else 0.0,
            "ground_contact_n": 0.0,
        }
        if fault_overrides and i in fault_overrides:
            phys.update(fault_overrides[i])

        samples.append(
            build_sample_v2(
                time_s=t,
                position_m=pos,
                orientation_wxyz=q,
                physics=phys,
                action=[0.2, 0.0, 0.0, 0.0] if i > 0 else None,
                outcome=outcome if i == n - 1 else None,
            )
        )

        # Advance state analytically with midpoint integration
        a_total = np.array([a_lat_x, 0.0, a_net_z], dtype=np.float64)
        pos = pos + vel * dt_s + 0.5 * a_total * (dt_s * dt_s)
        vel = vel + a_total * dt_s
        mdot = thrust_mag / (isp * 9.80665)
        mass = max(dry_mass, mass - mdot * dt_s)

    return build_recording_v2(
        samples=samples,
        vehicle={
            "material_preset": "al_li_2195",
            "hull_length_m": 12.0,
            "hull_radius_m": 0.6,
            "dry_mass_kg": dry_mass,
            "max_propellant_kg": 1800.0,
            "max_thrust_n": 75000.0,
            "max_gimbal_rad": math.radians(10.0),
            "isp_sl_s": isp,
            "isp_vac_s": isp,
            "foot_z_m": -7.2,
        },
        environment={
            "planet": "earth",
            "gravity_surface_mps2": g0,
            "sea_level_density_kgm3": 1.225,
            "mean_wind_mps": [0.0, 0.0, 0.0],
            "turbulence_intensity": 0.0,
        },
    )


def test_forensics_bundled_realistic_demo_v2_and_csv_export() -> None:
    recording = parse_recording_v2(
        json.loads(_DEMO_V2_PATH.read_text(encoding="utf-8"))
    )
    report = analyze_flight(recording)

    assert report["outcome"] == "landed"
    assert report["grade"] in {"A+", "A", "B", "C"}
    assert 65.0 <= report["score"] <= 100.0

    dv = report["delta_v"]
    assert dv["total_expended_mps"] > 30.0
    assert dv["gravity_loss_mps"] > 20.0
    assert dv["drag_loss_mps"] > 0.0
    assert dv["steering_loss_mps"] >= 0.0
    assert dv["net_velocity_change_mps"] > 0.0
    assert dv["tsiolkovsky_ideal_mps"] > 25.0
    # Momentum conservation on the live MuJoCo recording closes tightly
    assert dv["conservation_residual_mps"] < 3.0

    ma = report["mass_audit"]
    assert ma["conserved"] is True
    assert ma["monotonic_mass"] is True
    assert ma["all_finite"] is True
    assert ma["mass_propellant_discrepancy_kg"] < 0.05
    assert ma["recorded_propellant_burned_kg"] > 50.0

    env = report["envelope"]
    assert env["duration_s"] > 5.0
    assert env["peak_g_load"] > 1.0
    assert env["max_q_pa"] > 0.0
    assert env["peak_nozzle_temp_k"] > 300.0
    assert env["ekf_present"] is False
    assert env["ekf_pos_rmse_m"] is None

    # CSV export round-trip
    csv_text = export_csv(recording)
    rows = list(csv.DictReader(io.StringIO(csv_text)))
    assert len(rows) == len(recording["samples"])
    assert "time_s" in rows[0]
    assert "thrust_n" in rows[0]
    assert "mass_kg" in rows[0]


def test_forensics_exact_analytical_rocket_equation_conservation() -> None:
    # Pure vertical burn: v0 = -20 -> 0 in 5 s => a_net = +4 m/s^2, a_T = 13.80665 m/s^2
    # Exact total_dv = 69.03325 m/s, gravity_loss = 49.03325 m/s, steering_loss = 0, net_dv = 20.0 m/s
    rec = _make_synthetic_recording(
        duration_s=5.0, dt_s=0.05, v0_z=-20.0, lateral_accel=0.0
    )
    report = analyze_flight(rec)
    dv = report["delta_v"]

    assert dv["total_expended_mps"] == pytest.approx(69.03325, abs=0.05)
    assert dv["gravity_loss_mps"] == pytest.approx(49.03325, abs=0.05)
    assert dv["drag_loss_mps"] == pytest.approx(0.0, abs=1e-6)
    assert dv["steering_loss_mps"] == pytest.approx(0.0, abs=1e-6)
    assert dv["net_velocity_change_mps"] == pytest.approx(20.0, abs=0.15)
    assert dv["conservation_residual_mps"] < 0.2
    assert report["mass_audit"]["conserved"] is True
    assert report["mass_audit"]["isp_burn_discrepancy_pct"] < 1.0

    # With oscillatory lateral thrust vectoring -> nonzero steering loss!
    rec_steer = _make_synthetic_recording(
        duration_s=5.0, dt_s=0.05, v0_z=-20.0, lateral_accel=6.0
    )
    dv_steer = analyze_flight(rec_steer)["delta_v"]
    assert dv_steer["steering_loss_mps"] > 1.5
    assert dv_steer["total_expended_mps"] > dv["total_expended_mps"] + 1.5
    assert dv_steer["conservation_residual_mps"] < 0.25


def test_forensics_detects_all_faulted_anomalies_with_timestamps() -> None:
    max_gimb = math.radians(10.0)
    overrides: dict[int, dict[str, object]] = {}
    for i in range(10, 20):
        overrides[i] = {"gimbal_rad": [max_gimb, 0.0]}
    overrides[25] = {"stress_ratio": 1.15}
    overrides[35] = {"nozzle_temp_k": 1950.0, "hull_temp_k": 980.0}
    overrides[45] = {
        "gps_healthy": False,
        "imu_healthy": False,
        "ekf_pos_m": [10.0, 0.0, 30.0],
        "ekf_pos_error_m": 8.5,
        "ekf_vel_error_mps": 4.2,
        "ekf_sigma_m": [1.5, 1.5, 1.2],
        "ekf_wind_est_mps": [2.0, -1.0, 0.0],
    }
    overrides[80] = {
        "propellant_kg": 0.2,
        "propellant_fraction": 0.0001,
        "mass_kg": 2000.2,
    }
    # Force remaining samples after exhaustion to also have low propellant so mass stays monotonic
    for i in range(81, 101):
        overrides[i] = {
            "propellant_kg": 0.0,
            "propellant_fraction": 0.0,
            "mass_kg": 2000.0,
        }

    # Tilt 45 deg at sample 50
    def _quat(i: int, _t: float) -> list[float]:
        if i == 50:
            half = math.radians(45.0) * 0.5
            return [math.cos(half), 0.0, math.sin(half), 0.0]
        return [1.0, 0.0, 0.0, 0.0]

    rec = _make_synthetic_recording(
        duration_s=5.0,
        dt_s=0.05,
        v0_z=-20.0,
        outcome="crashed",
        fault_overrides=overrides,
        quat_fn=_quat,
    )
    report = analyze_flight(rec)
    by_code = {a["code"]: a for a in report["anomalies"]}

    expected_times = {
        "tvc_saturation": 0.50,
        "structural_overstress": 1.25,
        "thermal_limit": 1.75,
        "gps_blackout": 2.25,
        "imu_fault": 2.25,
        "ekf_divergence": 2.25,
        "excessive_tilt": 2.50,
        "propellant_exhaustion": 4.00,
    }
    for code, expected_t in expected_times.items():
        assert code in by_code, f"missing expected anomaly {code}"
        assert by_code[code]["time_s"] == pytest.approx(expected_t, abs=1e-6)
    assert "hard_touchdown" in by_code
    assert report["grade"] == "F"
    assert report["score"] < 40.0
    assert report["envelope"]["ekf_present"] is True
    assert report["envelope"]["ekf_max_pos_error_m"] == pytest.approx(8.5)

    # CSV export includes optional EKF/stress/hull columns
    csv_text = export_csv(rec)
    reader = csv.DictReader(io.StringIO(csv_text))
    assert reader.fieldnames is not None
    for col in (
        "stress_ratio",
        "hull_temp_k",
        "ekf_pos_error_m",
        "gps_healthy",
        "imu_healthy",
    ):
        assert col in reader.fieldnames


def test_v2_validation_accepts_ekf_and_rejects_invalid_ekf_fields() -> None:
    rec = _make_synthetic_recording(
        duration_s=0.2,
        dt_s=0.05,
        fault_overrides={
            0: {
                "ekf_pos_m": [0.1, -0.2, 60.0],
                "ekf_pos_error_m": 0.25,
                "ekf_vel_error_mps": 0.12,
                "ekf_sigma_m": [0.15, 0.15, 0.10],
                "ekf_wind_est_mps": [3.0, -1.5, 0.0],
                "gps_healthy": True,
                "imu_healthy": True,
            }
        },
    )
    assert parse_recording_v2(rec)["schema_version"] == 2

    # Negative ekf_pos_error_m rejected
    bad1 = json.loads(json.dumps(rec))
    bad1["samples"][0]["physics"]["ekf_pos_error_m"] = -0.1
    with pytest.raises(TelemetryError, match="nonnegative"):
        parse_recording_v2(bad1)

    # Negative ekf_sigma_m rejected
    bad2 = json.loads(json.dumps(rec))
    bad2["samples"][0]["physics"]["ekf_sigma_m"] = [0.1, -0.05, 0.1]
    with pytest.raises(TelemetryError, match="nonnegative"):
        parse_recording_v2(bad2)

    # Non-boolean gps_healthy rejected
    bad3 = json.loads(json.dumps(rec))
    bad3["samples"][0]["physics"]["gps_healthy"] = 1
    with pytest.raises(TelemetryError, match="boolean"):
        parse_recording_v2(bad3)
