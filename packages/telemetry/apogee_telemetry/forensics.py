"""Post-flight physics conservation, Rocket Equation Delta-V accounting, and anomaly forensics."""

from __future__ import annotations

import csv
import io
import math
from typing import Any

import numpy as np

_G0_STD = 9.80665


def _quat_to_rotmat(quat_wxyz: list[float] | np.ndarray) -> np.ndarray:
    q = np.asarray(quat_wxyz, dtype=np.float64)
    norm = float(np.linalg.norm(q))
    if not math.isfinite(norm) or norm < 1e-12:
        return np.eye(3, dtype=np.float64)
    w, x, y, z = q / norm
    return np.array(
        [
            [
                1.0 - 2.0 * (y * y + z * z),
                2.0 * (x * y - w * z),
                2.0 * (x * z + w * y),
            ],
            [
                2.0 * (x * y + w * z),
                1.0 - 2.0 * (x * x + z * z),
                2.0 * (y * z - w * x),
            ],
            [
                2.0 * (x * z - w * y),
                2.0 * (y * z + w * x),
                1.0 - 2.0 * (x * x + y * y),
            ],
        ],
        dtype=np.float64,
    )


def _tilt_deg(quat_wxyz: list[float] | np.ndarray) -> float:
    rot = _quat_to_rotmat(quat_wxyz)
    cos_tilt = float(np.clip(rot[2, 2], -1.0, 1.0))
    return math.degrees(math.acos(cos_tilt))


def _estimate_velocities(times: np.ndarray, positions: np.ndarray) -> np.ndarray:
    """Estimate world-frame velocities from sampled positions using 2nd-order finite diffs."""
    n = len(times)
    vels = np.zeros((n, 3), dtype=np.float64)
    if n < 2:
        return vels
    dt = np.diff(times)
    dp = np.diff(positions, axis=0)
    seg_v = np.divide(
        dp,
        dt[:, None],
        out=np.zeros_like(dp),
        where=dt[:, None] > 1e-9,
    )
    vels[0] = seg_v[0]
    vels[-1] = seg_v[-1]
    if n > 2:
        # Exact 2nd-order 3-point Lagrange derivatives at endpoints (exact for constant accel)
        h0, h1 = float(dt[0]), float(dt[1])
        if h0 > 1e-9 and h1 > 1e-9:
            vels[0] = (
                -(2.0 * h0 + h1) / (h0 * (h0 + h1)) * positions[0]
                + (h0 + h1) / (h0 * h1) * positions[1]
                - h0 / (h1 * (h0 + h1)) * positions[2]
            )
        hm1, hm2 = float(dt[-1]), float(dt[-2])
        if hm1 > 1e-9 and hm2 > 1e-9:
            vels[-1] = (
                hm1 / (hm2 * (hm1 + hm2)) * positions[-3]
                - (hm1 + hm2) / (hm1 * hm2) * positions[-2]
                + (2.0 * hm1 + hm2) / (hm1 * (hm1 + hm2)) * positions[-1]
            )
        # Time-weighted interior velocity estimate
        w_left = dt[1:, None]
        w_right = dt[:-1, None]
        denom = w_left + w_right
        vels[1:-1] = np.divide(
            w_left * seg_v[:-1] + w_right * seg_v[1:],
            denom,
            out=0.5 * (seg_v[:-1] + seg_v[1:]),
            where=denom > 1e-9,
        )
    return vels


def _pad_pose_at(
    recording: dict[str, Any], sample: dict[str, Any]
) -> tuple[np.ndarray, np.ndarray]:
    """Return (pad_pos_m, pad_vel_mps) for a sample (supporting moving droneship pads)."""
    phys = sample.get("physics", {})
    if "pad_pos_m" in phys:
        p = np.asarray(phys["pad_pos_m"], dtype=np.float64)
    elif sample.get("pad") is not None:
        p = np.asarray(sample["pad"]["position_m"], dtype=np.float64)
    else:
        p = np.asarray(
            recording.get("pad", {}).get("position_m", [0.0, 0.0, 0.0]),
            dtype=np.float64,
        )
    if "pad_vel_mps" in phys:
        v = np.asarray(phys["pad_vel_mps"], dtype=np.float64)
    else:
        v = np.zeros(3, dtype=np.float64)
    return p, v


def analyze_flight(recording: dict[str, Any]) -> dict[str, Any]:
    """Run full post-flight physics conservation, Delta-V loss, and anomaly forensics.

    Accepts any valid APOGEE Telemetry v2 recording (Phase 1, 2, or 3 with optional
    EKF/slosh/thermal/droneship fields) and returns a JSON-serializable report dict.
    """
    if not isinstance(recording, dict) or not isinstance(
        recording.get("samples"), list
    ):
        raise TypeError(
            "recording must be a Telemetry v2 dict with a non-empty 'samples' list"
        )
    samples: list[dict[str, Any]] = recording["samples"]
    if not samples:
        raise ValueError("recording.samples must be non-empty")

    vehicle = recording.get("vehicle", {})
    env = recording.get("environment", {})
    n = len(samples)

    times = np.array([float(s["time_s"]) for s in samples], dtype=np.float64)
    positions = np.array([s["rocket"]["position_m"] for s in samples], dtype=np.float64)
    quats = [s["rocket"]["orientation_wxyz"] for s in samples]
    velocities = _estimate_velocities(times, positions)

    masses = np.array(
        [float(s["physics"]["mass_kg"]) for s in samples], dtype=np.float64
    )
    props = np.array(
        [float(s["physics"]["propellant_kg"]) for s in samples], dtype=np.float64
    )
    prop_fracs = np.array(
        [float(s["physics"]["propellant_fraction"]) for s in samples], dtype=np.float64
    )
    thrusts = np.array(
        [float(s["physics"]["thrust_n"]) for s in samples], dtype=np.float64
    )
    thrust_vecs = np.array(
        [s["physics"]["thrust_vector_world_n"] for s in samples], dtype=np.float64
    )
    drag_vecs = np.array(
        [s["physics"]["drag_world_n"] for s in samples], dtype=np.float64
    )
    grav_vecs = np.array(
        [s["physics"]["gravity_world_mps2"] for s in samples], dtype=np.float64
    )
    gimbals = np.array([s["physics"]["gimbal_rad"] for s in samples], dtype=np.float64)
    dyn_press = np.array(
        [float(s["physics"]["dynamic_pressure_pa"]) for s in samples], dtype=np.float64
    )
    densities = np.array(
        [float(s["physics"]["air_density_kgm3"]) for s in samples], dtype=np.float64
    )
    machs = np.array([float(s["physics"]["mach"]) for s in samples], dtype=np.float64)
    nozzle_temps = np.array(
        [float(s["physics"]["nozzle_temp_k"]) for s in samples], dtype=np.float64
    )
    contacts = np.array(
        [float(s["physics"]["ground_contact_n"]) for s in samples], dtype=np.float64
    )
    tilts_deg = np.array([_tilt_deg(q) for q in quats], dtype=np.float64)

    g0_surface = float(env.get("gravity_surface_mps2", _G0_STD))
    rho_sl = float(env.get("sea_level_density_kgm3", 1.225))
    isp_sl = float(vehicle.get("isp_sl_s", 282.0))
    isp_vac = float(vehicle.get("isp_vac_s", 311.0))
    max_gimbal_rad = float(vehicle.get("max_gimbal_rad", math.radians(10.0)))
    dry_mass_kg = float(
        vehicle.get("dry_mass_kg", max(1.0, float(masses[-1] - props[-1])))
    )
    foot_z_m = float(vehicle.get("foot_z_m", -7.2))

    # Locate first touchdown contact index (for airborne impulse accounting)
    td_idx = n - 1
    for i in range(n):
        if contacts[i] > 0.05 * masses[i] * max(0.1, g0_surface):
            td_idx = i
            break

    # ------------------------------------------------------------------
    # 1. Rocket Equation Delta-V Loss Accounting
    # ------------------------------------------------------------------
    safe_masses = np.maximum(1.0, masses)
    a_thrust_mag = thrusts / safe_masses
    a_thrust_vec = thrust_vecs / safe_masses[:, None]
    a_drag_vec = drag_vecs / safe_masses[:, None]
    a_drag_mag = np.linalg.norm(a_drag_vec, axis=1)

    total_dv_all = 0.0
    total_dv_flight = 0.0
    imp_thrust_vec = np.zeros(3, dtype=np.float64)
    imp_grav_vec = np.zeros(3, dtype=np.float64)
    imp_drag_vec = np.zeros(3, dtype=np.float64)
    drag_loss_mag = 0.0
    est_prop_burned_kg = 0.0

    for i in range(n - 1):
        dt = float(times[i + 1] - times[i])
        if dt <= 0.0:
            continue
        dv_seg = 0.5 * (a_thrust_mag[i] + a_thrust_mag[i + 1]) * dt
        total_dv_all += dv_seg

        # Altitude/density-interpolated Isp burn estimate
        rho_mid = 0.5 * (densities[i] + densities[i + 1])
        p_frac = float(np.clip(rho_mid / rho_sl, 0.0, 1.0)) if rho_sl > 1e-6 else 0.0
        isp_mid = isp_vac + (isp_sl - isp_vac) * p_frac
        f_mid = 0.5 * (thrusts[i] + thrusts[i + 1])
        est_prop_burned_kg += (f_mid / max(1.0, isp_mid * _G0_STD)) * dt

        if i < td_idx:
            total_dv_flight += dv_seg
            imp_thrust_vec += 0.5 * (a_thrust_vec[i] + a_thrust_vec[i + 1]) * dt
            imp_grav_vec += 0.5 * (grav_vecs[i] + grav_vecs[i + 1]) * dt
            imp_drag_vec += 0.5 * (a_drag_vec[i] + a_drag_vec[i + 1]) * dt
            drag_loss_mag += 0.5 * (a_drag_mag[i] + a_drag_mag[i + 1]) * dt

    imp_thrust_norm = float(np.linalg.norm(imp_thrust_vec))
    if imp_thrust_norm > 1e-6:
        e_thrust = imp_thrust_vec / imp_thrust_norm
    else:
        g_norm = float(np.linalg.norm(imp_grav_vec))
        e_thrust = (
            (-imp_grav_vec / g_norm) if g_norm > 1e-6 else np.array([0.0, 0.0, 1.0])
        )

    # Exact impulse projection onto mean thrust axis:
    # total_dv_flight = steering_loss + gravity_loss + drag_net_loss + net_dv_along_thrust
    gravity_loss_mps = max(0.0, float(-np.dot(e_thrust, imp_grav_vec)))
    drag_net_loss_mps = float(-np.dot(e_thrust, imp_drag_vec))
    steering_loss_mps = max(0.0, float(total_dv_flight - imp_thrust_norm))
    delta_v_vec = velocities[td_idx] - velocities[0]
    net_velocity_change_mps = float(np.linalg.norm(delta_v_vec))
    net_velocity_change_along_thrust_mps = float(np.dot(e_thrust, delta_v_vec))

    # Momentum balance residual on the thrust axis (measures discretization / slosh / bounce residual)
    conservation_residual_mps = abs(
        total_dv_flight
        - (
            gravity_loss_mps
            + drag_net_loss_mps
            + steering_loss_mps
            + net_velocity_change_along_thrust_mps
        )
    )

    # Tsiolkovsky ideal Delta-V from mass ratio
    avg_rho = float(np.mean(densities))
    p_frac_avg = float(np.clip(avg_rho / rho_sl, 0.0, 1.0)) if rho_sl > 1e-6 else 0.0
    isp_eff = isp_vac + (isp_sl - isp_vac) * p_frac_avg
    mass_ratio = max(1.0, float(masses[0]) / max(1.0, float(masses[-1])))
    tsiolkovsky_ideal_mps = float(isp_eff * _G0_STD * math.log(mass_ratio))

    efficiency_pct = (
        100.0 * net_velocity_change_mps / total_dv_all if total_dv_all > 1e-6 else 0.0
    )

    delta_v = {
        "total_expended_mps": float(total_dv_all),
        "total_delta_v_mps": float(total_dv_all),
        "flight_expended_mps": float(total_dv_flight),
        "tsiolkovsky_ideal_mps": float(tsiolkovsky_ideal_mps),
        "gravity_loss_mps": float(gravity_loss_mps),
        "drag_loss_mps": float(drag_loss_mag),
        "drag_net_loss_mps": float(drag_net_loss_mps),
        "steering_loss_mps": float(steering_loss_mps),
        "net_velocity_change_mps": float(net_velocity_change_mps),
        "net_velocity_change_along_thrust_mps": float(
            net_velocity_change_along_thrust_mps
        ),
        "conservation_residual_mps": float(conservation_residual_mps),
        "efficiency_pct": float(efficiency_pct),
    }

    # ------------------------------------------------------------------
    # 2. Mass Conservation Audit
    # ------------------------------------------------------------------
    recorded_mass_delta = float(masses[0] - masses[-1])
    recorded_prop_burned = float(props[0] - props[-1])
    mass_prop_discrepancy = abs(recorded_mass_delta - recorded_prop_burned)
    isp_discrepancy_pct = (
        100.0
        * abs(recorded_prop_burned - est_prop_burned_kg)
        / max(1.0, recorded_prop_burned)
        if recorded_prop_burned > 1e-3
        else 0.0
    )
    all_finite = bool(
        np.isfinite(masses).all()
        and np.isfinite(props).all()
        and np.all(masses > 0.0)
        and np.all(props >= -1e-6)
    )
    monotonic_mass = bool(np.all(np.diff(masses) <= 1e-4)) if n > 1 else True
    conserved = bool(all_finite and monotonic_mass and mass_prop_discrepancy < 0.5)

    mass_audit = {
        "initial_mass_kg": float(masses[0]),
        "final_mass_kg": float(masses[-1]),
        "dry_mass_kg": float(dry_mass_kg),
        "recorded_mass_delta_kg": float(recorded_mass_delta),
        "recorded_propellant_burned_kg": float(recorded_prop_burned),
        "estimated_propellant_burned_kg": float(est_prop_burned_kg),
        "mass_propellant_discrepancy_kg": float(mass_prop_discrepancy),
        "isp_burn_discrepancy_pct": float(isp_discrepancy_pct),
        "propellant_remaining_kg": float(props[-1]),
        "propellant_remaining_pct": float(100.0 * prop_fracs[-1]),
        "monotonic_mass": monotonic_mass,
        "all_finite": all_finite,
        "conserved": conserved,
    }

    # ------------------------------------------------------------------
    # 3. Envelope & Safety Extremes
    # ------------------------------------------------------------------
    g_loads = np.zeros(n, dtype=np.float64)
    hull_temps: list[float] = []
    stress_ratios: list[float] = []
    slosh_radii: list[float] = []
    ekf_pos_errs: list[float] = []
    ekf_vel_errs: list[float] = []

    for i, s in enumerate(samples):
        p = s["physics"]
        if "g_load" in p:
            g_loads[i] = float(p["g_load"])
        else:
            non_grav_f = (
                thrust_vecs[i] + drag_vecs[i] + np.array([0.0, 0.0, contacts[i]])
            )
            g_loads[i] = float(np.linalg.norm(non_grav_f)) / (safe_masses[i] * _G0_STD)
        if "hull_temp_k" in p:
            hull_temps.append(float(p["hull_temp_k"]))
        if "stress_ratio" in p:
            stress_ratios.append(float(p["stress_ratio"]))
        if "slosh_xy_m" in p:
            sxy = p["slosh_xy_m"]
            slosh_radii.append(math.hypot(float(sxy[0]), float(sxy[1])))
        if "ekf_pos_error_m" in p:
            ekf_pos_errs.append(float(p["ekf_pos_error_m"]))
        if "ekf_vel_error_mps" in p:
            ekf_vel_errs.append(float(p["ekf_vel_error_mps"]))

    gimbal_mags_deg = np.degrees(np.linalg.norm(gimbals, axis=1))
    pad_pos_td, pad_vel_td = _pad_pose_at(recording, samples[td_idx])
    pad_pos_end, _ = _pad_pose_at(recording, samples[-1])

    # Use velocity right before impact/contact for touchdown speed
    v_td_idx = max(0, td_idx - 1) if td_idx > 0 and contacts[td_idx] > 0.0 else td_idx
    rel_v_td = velocities[v_td_idx] - pad_vel_td
    td_vz = abs(float(rel_v_td[2]))
    td_vxy = math.hypot(float(rel_v_td[0]), float(rel_v_td[1]))
    td_speed = float(np.linalg.norm(rel_v_td))

    rel_pos_end = positions[-1] - pad_pos_end
    rel_pos_td = positions[td_idx] - pad_pos_td
    td_error_m = math.hypot(float(rel_pos_end[0]), float(rel_pos_end[1]))
    td_initial_error_m = math.hypot(float(rel_pos_td[0]), float(rel_pos_td[1]))

    ekf_present = bool(
        env.get("use_ekf") is True
        or any(e > 1e-12 for e in ekf_pos_errs)
        or any(
            any(float(v) > 1e-12 for v in s["physics"].get("ekf_sigma_m", ()))
            for s in samples
        )
        or any(
            s["physics"].get("gps_healthy") is False
            or s["physics"].get("imu_healthy") is False
            for s in samples
        )
    )
    ekf_pos_rmse = (
        float(math.sqrt(sum(e * e for e in ekf_pos_errs) / len(ekf_pos_errs)))
        if ekf_present and ekf_pos_errs
        else None
    )
    ekf_vel_rmse = (
        float(math.sqrt(sum(e * e for e in ekf_vel_errs) / len(ekf_vel_errs)))
        if ekf_present and ekf_vel_errs
        else None
    )
    ekf_max_pos_err = float(max(ekf_pos_errs)) if ekf_present and ekf_pos_errs else None

    outcome = samples[-1].get("outcome")
    envelope = {
        "duration_s": float(times[-1] - times[0]),
        "sample_count": n,
        "outcome": outcome,
        "peak_g_load": float(np.max(g_loads)),
        "max_q_pa": float(np.max(dyn_press)),
        "peak_mach": float(np.max(machs)),
        "peak_nozzle_temp_k": float(np.max(nozzle_temps)),
        "peak_hull_temp_k": float(max(hull_temps)) if hull_temps else None,
        "peak_stress_ratio": float(max(stress_ratios)) if stress_ratios else 0.0,
        "peak_slosh_m": float(max(slosh_radii)) if slosh_radii else 0.0,
        "max_tilt_deg": float(np.max(tilts_deg)),
        "max_gimbal_deg": float(np.max(gimbal_mags_deg)),
        "touchdown_time_s": float(times[td_idx]),
        "touchdown_speed_mps": float(td_speed),
        "touchdown_vz_mps": float(td_vz),
        "touchdown_vxy_mps": float(td_vxy),
        "touchdown_error_m": float(td_error_m),
        "touchdown_contact_error_m": float(td_initial_error_m),
        "ekf_present": ekf_present,
        "ekf_pos_rmse_m": ekf_pos_rmse,
        "ekf_vel_rmse_mps": ekf_vel_rmse,
        "ekf_max_pos_error_m": ekf_max_pos_err,
    }

    # ------------------------------------------------------------------
    # 4. Automated Anomaly & Root-Cause Detector
    # ------------------------------------------------------------------
    anomalies: list[dict[str, Any]] = []

    def _add_anomaly(
        code: str,
        severity: str,
        time_s: float,
        value: float | bool,
        threshold: float | bool,
        message: str,
    ) -> None:
        anomalies.append(
            {
                "code": code,
                "severity": severity,
                "time_s": float(time_s),
                "value": value if isinstance(value, bool) else float(value),
                "threshold": threshold
                if isinstance(threshold, bool)
                else float(threshold),
                "message": message,
            }
        )

    # 4a. Propellant exhaustion
    exhaust_idx = next(
        (i for i in range(n) if prop_fracs[i] <= 0.005 or props[i] <= 1.0),
        None,
    )
    if exhaust_idx is not None:
        _add_anomaly(
            "propellant_exhaustion",
            "critical",
            times[exhaust_idx],
            float(props[exhaust_idx]),
            1.0,
            f"Propellant exhausted ({props[exhaust_idx]:.1f} kg remaining) at t={times[exhaust_idx]:.2f}s",
        )

    # 4b. Sustained TVC saturation (>= 95% max gimbal for >= 0.20s or >= 5 consecutive samples)
    sat_limit = 0.95 * max_gimbal_rad
    sat_start: int | None = None
    for i in range(n):
        is_sat = abs(gimbals[i, 0]) >= sat_limit or abs(gimbals[i, 1]) >= sat_limit
        if is_sat:
            if sat_start is None:
                sat_start = i
            dur = float(times[i] - times[sat_start])
            if dur >= 0.20 or (i - sat_start + 1) >= 6:
                peak_deg = math.degrees(
                    float(np.max(np.abs(gimbals[sat_start : i + 1])))
                )
                _add_anomaly(
                    "tvc_saturation",
                    "warning",
                    times[sat_start],
                    peak_deg,
                    math.degrees(sat_limit),
                    f"TVC gimbal saturated ({peak_deg:.1f} deg) starting at t={times[sat_start]:.2f}s",
                )
                break
        else:
            sat_start = None

    # 4c. Structural overstress
    for i, s in enumerate(samples):
        sr = s["physics"].get("stress_ratio")
        if sr is not None and float(sr) >= 0.85:
            peak_sr = float(max(stress_ratios))
            sev = "critical" if peak_sr >= 1.0 else "warning"
            _add_anomaly(
                "structural_overstress",
                sev,
                times[i],
                peak_sr,
                1.0 if sev == "critical" else 0.85,
                f"Structural stress ratio reached {peak_sr:.2f} (first exceeded at t={times[i]:.2f}s)",
            )
            break

    # 4d. Thermal limit (nozzle >= 1750 K or hull >= 900 K)
    thermal_hit: tuple[float, float, float, str] | None = None
    for i, s in enumerate(samples):
        nt = float(nozzle_temps[i])
        ht = s["physics"].get("hull_temp_k")
        if nt >= 1750.0:
            thermal_hit = (
                times[i],
                nt,
                1750.0,
                f"Nozzle temperature exceeded limit ({nt:.0f} K)",
            )
            break
        if ht is not None and float(ht) >= 900.0:
            thermal_hit = (
                times[i],
                float(ht),
                900.0,
                f"Hull temperature exceeded limit ({float(ht):.0f} K)",
            )
            break
    if thermal_hit is not None:
        t_th, val_th, thr_th, msg_th = thermal_hit
        _add_anomaly(
            "thermal_limit",
            "critical" if val_th >= thr_th * 1.1 else "warning",
            t_th,
            val_th,
            thr_th,
            f"{msg_th} at t={t_th:.2f}s",
        )

    # 4e. Hard touchdown / crash
    if outcome == "crashed" or td_vz > 3.0 or td_vxy > 1.5:
        _add_anomaly(
            "hard_touchdown",
            "critical",
            times[td_idx],
            max(td_vz, td_vxy),
            3.0 if td_vz > 3.0 or outcome == "crashed" else 1.5,
            f"Hard touchdown / impact (vz={td_vz:.2f} m/s, vxy={td_vxy:.2f} m/s) at t={times[td_idx]:.2f}s",
        )

    # 4f. Excessive tilt (> 35 deg in flight or > 12 deg at touchdown)
    tilt_flight_idx = next((i for i in range(n) if tilts_deg[i] > 35.0), None)
    if tilt_flight_idx is not None:
        _add_anomaly(
            "excessive_tilt",
            "critical",
            times[tilt_flight_idx],
            float(np.max(tilts_deg)),
            35.0,
            f"Excessive in-flight tilt ({float(np.max(tilts_deg)):.1f} deg) at t={times[tilt_flight_idx]:.2f}s",
        )
    elif tilts_deg[td_idx] > 12.0:
        _add_anomaly(
            "excessive_tilt",
            "critical",
            times[td_idx],
            float(tilts_deg[td_idx]),
            12.0,
            f"Excessive touchdown tilt ({float(tilts_deg[td_idx]):.1f} deg) at t={times[td_idx]:.2f}s",
        )

    # 4g. GPS blackout
    gps_bad_idx = next(
        (i for i, s in enumerate(samples) if s["physics"].get("gps_healthy") is False),
        None,
    )
    if gps_bad_idx is not None:
        _add_anomaly(
            "gps_blackout",
            "warning",
            times[gps_bad_idx],
            False,
            True,
            f"GPS signal blackout detected at t={times[gps_bad_idx]:.2f}s",
        )

    # 4h. IMU fault
    imu_bad_idx = next(
        (i for i, s in enumerate(samples) if s["physics"].get("imu_healthy") is False),
        None,
    )
    if imu_bad_idx is not None:
        _add_anomaly(
            "imu_fault",
            "warning",
            times[imu_bad_idx],
            False,
            True,
            f"IMU anomaly/spike fault detected at t={times[imu_bad_idx]:.2f}s",
        )

    # 4i. EKF divergence
    ekf_div_idx = next(
        (
            i
            for i, s in enumerate(samples)
            if float(s["physics"].get("ekf_pos_error_m", 0.0)) > 5.0
            or float(s["physics"].get("ekf_vel_error_mps", 0.0)) > 3.0
        ),
        None,
    )
    if ekf_div_idx is not None:
        p_err = float(samples[ekf_div_idx]["physics"].get("ekf_pos_error_m", 0.0))
        v_err = float(samples[ekf_div_idx]["physics"].get("ekf_vel_error_mps", 0.0))
        _add_anomaly(
            "ekf_divergence",
            "critical",
            times[ekf_div_idx],
            max(p_err, v_err),
            5.0 if p_err > 5.0 else 3.0,
            f"Navigation EKF divergence (pos_err={p_err:.2f}m, vel_err={v_err:.2f}m/s) at t={times[ekf_div_idx]:.2f}s",
        )

    # 4j. Engine failure
    eng_fail_idx = next(
        (
            i
            for i, s in enumerate(samples)
            if "engine_health" in s["physics"]
            and not all(bool(h) for h in s["physics"]["engine_health"])
        ),
        None,
    )
    if eng_fail_idx is not None:
        health = samples[eng_fail_idx]["physics"]["engine_health"]
        failed_count = sum(1 for h in health if not h)
        _add_anomaly(
            "engine_failure",
            "warning",
            times[eng_fail_idx],
            float(failed_count),
            0.0,
            f"Engine-out event ({failed_count} engine(s) offline) at t={times[eng_fail_idx]:.2f}s",
        )

    # Sort anomalies chronologically
    anomalies.sort(key=lambda a: a["time_s"])

    # ------------------------------------------------------------------
    # 5. Mission Grade & Composite Score (0..100)
    # ------------------------------------------------------------------
    crit_count = sum(1 for a in anomalies if a["severity"] == "critical")
    warn_count = sum(1 for a in anomalies if a["severity"] == "warning")

    if outcome == "landed":
        score = 100.0
        score -= min(18.0, 2.2 * td_error_m)
        score -= min(14.0, 5.0 * max(0.0, td_vz - 0.8))
        score -= min(8.0, 4.0 * max(0.0, td_vxy - 0.4))
        score -= min(8.0, 0.35 * max(0.0, float(np.max(tilts_deg)) - 15.0))
        if total_dv_all > 1.0:
            steer_ratio = steering_loss_mps / total_dv_all
            score -= min(6.0, 20.0 * max(0.0, steer_ratio - 0.05))
        score -= 12.0 * crit_count + 3.0 * warn_count
        if ekf_pos_rmse is not None:
            score -= min(8.0, 2.0 * max(0.0, ekf_pos_rmse - 0.6))
        if prop_fracs[-1] < 0.05:
            score -= 5.0
    elif outcome == "timeout":
        score = 45.0 - min(20.0, 1.5 * td_error_m) - 8.0 * crit_count - 2.0 * warn_count
    elif outcome in ("crashed", "out_of_bounds"):
        score = 32.0 - min(20.0, 0.8 * td_speed) - 5.0 * crit_count - 2.0 * warn_count
    else:
        score = 60.0 - 10.0 * crit_count - 3.0 * warn_count

    score = float(np.clip(round(score, 2), 0.0, 100.0))
    if outcome == "landed" and crit_count == 0 and score >= 93.0:
        grade = "A+"
    elif score >= 85.0 and outcome == "landed":
        grade = "A"
    elif score >= 75.0:
        grade = "B"
    elif score >= 60.0:
        grade = "C"
    else:
        grade = "F"

    # ------------------------------------------------------------------
    # 6. Black-Box FDR Strip-Chart Channels
    # ------------------------------------------------------------------
    alt_agl_series = [
        float(
            max(
                0.0,
                positions[i, 2] + foot_z_m - _pad_pose_at(recording, samples[i])[0][2],
            )
        )
        for i in range(n)
    ]
    series: dict[str, list[float]] = {
        "time_s": [float(t) for t in times],
        "altitude_agl_m": alt_agl_series,
        "vz_mps": [float(v) for v in velocities[:, 2]],
        "tilt_deg": [float(t) for t in tilts_deg],
        "gimbal_deg": [float(g) for g in gimbal_mags_deg],
        "thrust_kn": [float(f / 1000.0) for f in thrusts],
        "fuel_pct": [float(100.0 * f) for f in prop_fracs],
        "g_load": [float(g) for g in g_loads],
    }
    if ekf_present:
        series["ekf_pos_error_m"] = [
            float(s["physics"].get("ekf_pos_error_m", 0.0)) for s in samples
        ]

    return {
        "grade": grade,
        "score": score,
        "outcome": outcome,
        "delta_v": delta_v,
        "mass_audit": mass_audit,
        "envelope": envelope,
        "anomalies": anomalies,
        "series": series,
    }


def export_csv(recording: dict[str, Any]) -> str:
    """Export a Telemetry v2 recording into an RFC-4180 black-box FDR CSV string."""
    if not isinstance(recording, dict) or not isinstance(
        recording.get("samples"), list
    ):
        raise TypeError(
            "recording must be a Telemetry v2 dict with a non-empty 'samples' list"
        )
    samples: list[dict[str, Any]] = recording["samples"]
    if not samples:
        raise ValueError("recording.samples must be non-empty")

    times = np.array([float(s["time_s"]) for s in samples], dtype=np.float64)
    positions = np.array([s["rocket"]["position_m"] for s in samples], dtype=np.float64)
    velocities = _estimate_velocities(times, positions)

    optional_checks = (
        ("g_load", lambda p: p.get("g_load")),
        ("stress_ratio", lambda p: p.get("stress_ratio")),
        ("hull_temp_k", lambda p: p.get("hull_temp_k")),
        (
            "slosh_r_m",
            lambda p: (
                math.hypot(float(p["slosh_xy_m"][0]), float(p["slosh_xy_m"][1]))
                if "slosh_xy_m" in p
                else None
            ),
        ),
        ("ekf_pos_error_m", lambda p: p.get("ekf_pos_error_m")),
        ("ekf_vel_error_mps", lambda p: p.get("ekf_vel_error_mps")),
        ("gps_healthy", lambda p: p.get("gps_healthy")),
        ("imu_healthy", lambda p: p.get("imu_healthy")),
    )
    active_optional = [
        name
        for name, getter in optional_checks
        if any(getter(s["physics"]) is not None for s in samples)
    ]
    getters = dict(optional_checks)

    headers = [
        "time_s",
        "pos_x_m",
        "pos_y_m",
        "pos_z_m",
        "vel_x_mps",
        "vel_y_mps",
        "vel_z_mps",
        "tilt_deg",
        "mass_kg",
        "propellant_kg",
        "propellant_fraction",
        "thrust_n",
        "gimbal_x_rad",
        "gimbal_y_rad",
        "dynamic_pressure_pa",
        "mach",
        "nozzle_temp_k",
        "ground_contact_n",
        *active_optional,
    ]

    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(headers)

    for i, s in enumerate(samples):
        p = s["physics"]
        pos = positions[i]
        vel = velocities[i]
        gimbal = p["gimbal_rad"]
        row: list[Any] = [
            f"{times[i]:.4f}",
            f"{pos[0]:.5f}",
            f"{pos[1]:.5f}",
            f"{pos[2]:.5f}",
            f"{vel[0]:.5f}",
            f"{vel[1]:.5f}",
            f"{vel[2]:.5f}",
            f"{_tilt_deg(s['rocket']['orientation_wxyz']):.4f}",
            f"{float(p['mass_kg']):.4f}",
            f"{float(p['propellant_kg']):.4f}",
            f"{float(p['propellant_fraction']):.6f}",
            f"{float(p['thrust_n']):.3f}",
            f"{float(gimbal[0]):.6f}",
            f"{float(gimbal[1]):.6f}",
            f"{float(p['dynamic_pressure_pa']):.3f}",
            f"{float(p['mach']):.5f}",
            f"{float(p['nozzle_temp_k']):.3f}",
            f"{float(p['ground_contact_n']):.3f}",
        ]
        for col in active_optional:
            val = getters[col](p)
            if val is None:
                row.append("")
            elif isinstance(val, bool):
                row.append("true" if val else "false")
            else:
                row.append(f"{float(val):.5f}")
        writer.writerow(row)

    return buf.getvalue()
