"""Comprehensive physics, conservation, and Telemetry v2 tests for apogee_staging."""

from __future__ import annotations

import math

import numpy as np
import pytest
from apogee_staging import (
    MISSION_PHASES,
    FullMissionConfig,
    apply_stage_separation_impulse,
    run_full_mission,
)

from apogee.telemetry.v2 import (
    _pose,
    _validate_environment,
    _validate_physics,
    _validate_vehicle,
)


def test_stage_separation_momentum_conservation_exact() -> None:
    """Pneumatic pusher impulse must satisfy m1*dv1 + m2*dv2 == 0 to floating-point precision."""
    m1 = 11_420.5
    m2 = 8_910.25
    v1 = np.array([1_180.0, -42.5, 920.0], dtype=np.float64)
    v2 = v1.copy()
    axis = np.array([0.62, -0.15, 0.77], dtype=np.float64)
    impulse_ns = 18_500.0

    res = apply_stage_separation_impulse(
        m1, v1, m2, v2, impulse_ns=impulse_ns, sep_axis_world=axis
    )

    p_before = m1 * v1 + m2 * v2
    p_after = m1 * res.v1_after_mps + m2 * res.v2_after_mps
    assert np.allclose(p_after, p_before, atol=1e-9, rtol=1e-12)
    assert np.allclose(
        m1 * res.delta_v1_mps + m2 * res.delta_v2_mps, np.zeros(3), atol=1e-9
    )
    assert res.momentum_error_ns < 1e-9

    expected_rel = impulse_ns * (1.0 / m1 + 1.0 / m2)
    assert math.isclose(res.relative_sep_speed_mps, expected_rel, rel_tol=1e-12)
    assert float(np.dot(res.delta_v2_mps, axis)) > 0.0
    assert float(np.dot(res.delta_v1_mps, axis)) < 0.0


def test_full_orbital_mission_rtls_six_phases_and_physics() -> None:
    """Default Earth RTLS mission executes all 6 phases + landed with realistic physics & Telemetry v2."""
    rec = run_full_mission(FullMissionConfig(target_mode="rtls", seed=42))

    assert rec["schema_version"] == 2
    assert rec["mission_type"] == "full_orbital"
    assert rec["frame"] == "world_z_up_body_z_thrust_wxyz"
    assert rec["units"] == "SI"

    # All phases executed in order
    phase_names = [p["name"] for p in rec["phases"]]
    assert tuple(phase_names) == MISSION_PHASES
    prev_end = 0.0
    for phase in rec["phases"]:
        assert phase["start_s"] >= prev_end - 1e-6
        assert phase["end_s"] >= phase["start_s"]
        prev_end = phase["end_s"]

    summary = rec["summary"]
    assert summary["outcome"] == "landed"
    assert summary["max_altitude_m"] > 35_000.0
    assert summary["max_speed_mps"] > 1_100.0
    assert summary["max_q_pa"] > 8_000.0
    assert 1.5 <= summary["peak_g_load"] <= 8.0
    assert summary["peak_hull_temp_k"] > 350.0
    assert summary["stage_sep_time_s"] > 50.0
    assert summary["stage2_apogee_km"] > 120.0
    assert summary["landing_error_m"] < 5.0
    assert summary["fuel_remaining_pct"] > 0.0
    assert summary["momentum_conservation_error_ns"] < 1e-8
    assert summary["stage_sep_rel_vel_mps"] > 1.0

    # Validate Telemetry v2 structure across every sample
    _pose(rec["pad"], "$.pad")
    _validate_vehicle(rec["vehicle"], "$.vehicle")
    _validate_environment(rec["environment"], "$.environment")

    samples = rec["samples"]
    assert len(samples) >= 80
    prev_t = -1.0
    saw_stage2_attached = False
    saw_stage2_separated = False
    saw_stage2_burn = False
    for idx, s in enumerate(samples):
        assert s["time_s"] > prev_t
        prev_t = s["time_s"]
        _pose(s["rocket"], f"$.samples[{idx}].rocket")
        _validate_physics(s["physics"], f"$.samples[{idx}].physics")
        assert len(s["action"]) == 4
        assert all(-1.0 - 1e-6 <= a <= 1.0 + 1e-6 for a in s["action"])
        assert s["phase"] in MISSION_PHASES

        s2 = s["stage2"]
        assert len(s2["position_m"]) == 3
        assert len(s2["orientation_wxyz"]) == 4
        assert math.isclose(math.hypot(*s2["orientation_wxyz"]), 1.0, abs_tol=1e-4)
        assert len(s2["velocity_mps"]) == 3
        if s2["separated"]:
            saw_stage2_separated = True
            if s2["thrust_n"] > 1_000.0:
                saw_stage2_burn = True
        else:
            saw_stage2_attached = True

        if idx < len(samples) - 1:
            assert s["outcome"] is None
        else:
            assert s["outcome"] == "landed"

    assert saw_stage2_attached
    assert saw_stage2_separated
    assert saw_stage2_burn
    # Stage 2 must climb far above the landed Stage 1 booster
    assert samples[-1]["stage2"]["position_m"][2] > 100_000.0


@pytest.mark.parametrize("target_mode", ["rtls", "droneship", "tower"])
def test_target_modes_land_accurately(target_mode: str) -> None:
    """RTLS, offshore droneship, and catch-tower modes all complete cleanly."""
    rec = run_full_mission(FullMissionConfig(target_mode=target_mode, seed=7))
    summary = rec["summary"]
    assert summary["outcome"] == "landed"
    assert summary["landing_error_m"] < 5.0
    assert summary["stage2_apogee_km"] > 120.0

    final_pos = rec["samples"][-1]["rocket"]["position_m"]
    if target_mode == "droneship":
        assert rec["pad"]["position_m"][0] > 10_000.0
    elif target_mode == "tower":
        assert math.isclose(final_pos[2], 16.0, abs_tol=0.2)
        assert all(s["physics"]["leg_deploy"] == 0.0 for s in rec["samples"])


@pytest.mark.parametrize(
    ("planet", "propellant_type", "material_preset"),
    [
        ("earth", "kerolox", "al_li_2195"),
        ("mars", "methalox", "steel_304l"),
        ("moon", "methalox", "carbon_composite"),
    ],
)
def test_multi_planet_and_propellant_variants(
    planet: str, propellant_type: str, material_preset: str
) -> None:
    """Staging engine supports Earth/Mars/Moon, Methalox/Kerolox, and all hull materials."""
    rec = run_full_mission(
        {
            "planet": planet,
            "propellant_type": propellant_type,
            "material_preset": material_preset,
            "target_mode": "rtls",
            "wind_speed_mps": 3.0,
            "seed": 11,
        }
    )
    summary = rec["summary"]
    assert summary["outcome"] == "landed"
    assert summary["landing_error_m"] < 5.0
    assert all(s["rocket"]["position_m"][2] >= 0.0 for s in rec["samples"])
    if planet == "moon":
        assert summary["max_q_pa"] == 0.0
    else:
        assert summary["max_q_pa"] > 0.0


def test_determinism_and_config_validation() -> None:
    """Identical config/seed is deterministic; invalid config raises ValueError."""
    r1 = run_full_mission(FullMissionConfig(seed=123))
    r2 = run_full_mission(FullMissionConfig(seed=123))
    assert r1["summary"] == r2["summary"]
    assert len(r1["samples"]) == len(r2["samples"])

    with pytest.raises(ValueError, match="target_mode"):
        FullMissionConfig(target_mode="suborbital")
    with pytest.raises(ValueError, match="propellant_type"):
        FullMissionConfig(propellant_type="hydrolox")
