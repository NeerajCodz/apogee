"""2-axis mechanical pendulum / spring-mass-damper propellant slosh model (LOX & RP-1)."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from apogee_material import TankSpec, VehicleSpec

# First root of J_1'(xi) = 0 for the fundamental cylindrical tank lateral slosh mode (NASA SP-106).
_XI_1 = 1.8411837813406593
_SLOSH_MASS_COEFF = 2.0 / (_XI_1 * (_XI_1 * _XI_1 - 1.0))


@dataclass(frozen=True)
class SloshOutput:
    """Instantaneous 2-axis propellant slosh displacements, CoM shift, and reaction loads."""

    lox_slosh_xy_m: np.ndarray
    rp1_slosh_xy_m: np.ndarray
    lox_com_xy_m: np.ndarray
    rp1_com_xy_m: np.ndarray
    slosh_xy_m: np.ndarray
    com_shift_xy_m: np.ndarray
    com_body_m: np.ndarray
    slosh_force_body_n: np.ndarray
    slosh_torque_body_nm: np.ndarray
    lox_slosh_mass_kg: float
    rp1_slosh_mass_kg: float


def _tank_slosh_parameters(
    tank: TankSpec,
    liquid_mass_kg: float,
    axial_accel_mps2: float,
) -> tuple[float, float, float]:
    """Return (slosh_mass_kg, omega_n_radps, z_centroid_m) for a cylindrical tank."""
    m_liq = min(max(float(liquid_mass_kg), 0.0), tank.max_propellant_kg)
    if m_liq <= 1e-3:
        return 0.0, 0.0, tank.z_bottom_m
    vol = m_liq / tank.density_kg_m3
    fill_h = min(vol / tank.cross_section_m2, tank.height_m)
    if fill_h <= 1e-4:
        return 0.0, 0.0, tank.z_bottom_m

    r = tank.radius_m
    h_over_r = fill_h / r
    tanh_term = math.tanh(_XI_1 * h_over_r)
    # NASA SP-106 fundamental slosh mass fraction, bounded realistically for shallow fill
    mass_frac = min(0.45, _SLOSH_MASS_COEFF * (r / fill_h) * tanh_term)
    m_s = m_liq * mass_frac

    a_eff = max(0.5, float(axial_accel_mps2))
    omega_n = math.sqrt((_XI_1 * a_eff / r) * tanh_term)
    z_centroid = tank.z_bottom_m + 0.5 * fill_h
    return m_s, omega_n, z_centroid


class PropellantSloshModel:
    """Coupled 2-axis lateral slosh oscillators for upper LOX and lower RP-1 tanks.

    Models each tank's fundamental slosh mode as a baffled spring-mass-damper excited
    by lateral body proper acceleration, computing:
      - tank slosh displacements (`lox_slosh_xy_m`, `rp1_slosh_xy_m`, `slosh_xy_m`)
      - exact instantaneous 3D `com_body_m = [x_slosh, y_slosh, z_com]`
      - slosh reaction force (`slosh_force_body_n`) and pitching/yawing torque (`slosh_torque_body_nm`)
    """

    def __init__(
        self,
        spec: VehicleSpec,
        *,
        baffle_damping_ratio: float = 0.16,
        max_displacement_ratio: float = 0.45,
        max_slosh_force_n: float = 6_000.0,
    ) -> None:
        if baffle_damping_ratio < 0.0 or not math.isfinite(baffle_damping_ratio):
            raise ValueError("baffle_damping_ratio must be nonnegative and finite")
        if not 0.05 <= max_displacement_ratio <= 0.9:
            raise ValueError("max_displacement_ratio must lie in [0.05, 0.9]")
        self.spec = spec
        self.baffle_damping_ratio = float(baffle_damping_ratio)
        self.max_displacement_ratio = float(max_displacement_ratio)
        self.max_slosh_force_n = float(max_slosh_force_n)

        self._lox_pos = np.zeros(2, dtype=np.float64)
        self._lox_vel = np.zeros(2, dtype=np.float64)
        self._rp1_pos = np.zeros(2, dtype=np.float64)
        self._rp1_vel = np.zeros(2, dtype=np.float64)

    def reset(self) -> None:
        """Reset both LOX and RP-1 slosh oscillators to equilibrium."""
        self._lox_pos[:] = 0.0
        self._lox_vel[:] = 0.0
        self._rp1_pos[:] = 0.0
        self._rp1_vel[:] = 0.0

    def _step_oscillator(
        self,
        pos: np.ndarray,
        vel: np.ndarray,
        *,
        dt_s: float,
        omega_n: float,
        lateral_accel_xy: np.ndarray,
        max_disp_m: float,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Advance a 2D damped harmonic oscillator using exact semi-implicit substeps."""
        if omega_n <= 0.0 or dt_s <= 0.0:
            return np.zeros(2, dtype=np.float64), np.zeros(2, dtype=np.float64)

        zeta = self.baffle_damping_ratio
        # Choose substeps so omega_n * h <= 0.15 for unconditional stability even at high G
        n_sub = max(1, math.ceil(dt_s * omega_n / 0.15))
        h = dt_s / n_sub
        k_spring = omega_n * omega_n
        c_damp = 2.0 * zeta * omega_n

        p = pos.copy()
        v = vel.copy()
        forcing = -np.asarray(lateral_accel_xy, dtype=np.float64)
        for _ in range(n_sub):
            # Symplectic / semi-implicit Euler with exact exponential velocity damping
            acc = forcing - k_spring * p - c_damp * v
            v = v + acc * h
            p = p + v * h
            r = float(np.linalg.norm(p))
            if r > max_disp_m and r > 1e-12:
                n_hat = p / r
                p = n_hat * max_disp_m
                # Remove outward radial velocity against tank wall with inelastic baffle loss
                v_rad = float(np.dot(v, n_hat))
                if v_rad > 0.0:
                    v = v - 1.2 * v_rad * n_hat
        return p, v

    def step(
        self,
        *,
        dt_s: float,
        lox_kg: float,
        rp1_kg: float,
        total_mass_kg: float,
        com_z_m: float,
        proper_accel_body_mps2: np.ndarray,
        ang_accel_body_radps2: np.ndarray | None = None,
    ) -> SloshOutput:
        """Advance both tank slosh oscillators and return CoM shift + reaction loads."""
        a_prop = np.asarray(proper_accel_body_mps2, dtype=np.float64)
        a_axial = max(0.5, float(a_prop[2]))
        a_lat_base = a_prop[:2]
        alpha_b = (
            np.zeros(3, dtype=np.float64)
            if ang_accel_body_radps2 is None
            else np.asarray(ang_accel_body_radps2, dtype=np.float64)
        )

        # LOX tank
        m_s_lox, wn_lox, z_lox = _tank_slosh_parameters(
            self.spec.lox_tank, lox_kg, a_axial
        )
        # RP-1 tank
        m_s_rp1, wn_rp1, z_rp1 = _tank_slosh_parameters(
            self.spec.rp1_tank, rp1_kg, a_axial
        )

        if m_s_lox > 0.0:
            dz_lox = z_lox - float(com_z_m)
            # Tank centroid lateral accel includes alpha x [0, 0, dz] = [alpha_y*dz, -alpha_x*dz]
            a_lat_lox = a_lat_base + np.array(
                [alpha_b[1] * dz_lox, -alpha_b[0] * dz_lox], dtype=np.float64
            )
            self._lox_pos, self._lox_vel = self._step_oscillator(
                self._lox_pos,
                self._lox_vel,
                dt_s=dt_s,
                omega_n=wn_lox,
                lateral_accel_xy=a_lat_lox,
                max_disp_m=self.max_displacement_ratio * self.spec.lox_tank.radius_m,
            )
        else:
            self._lox_pos[:] = 0.0
            self._lox_vel[:] = 0.0

        if m_s_rp1 > 0.0:
            dz_rp1 = z_rp1 - float(com_z_m)
            a_lat_rp1 = a_lat_base + np.array(
                [alpha_b[1] * dz_rp1, -alpha_b[0] * dz_rp1], dtype=np.float64
            )
            self._rp1_pos, self._rp1_vel = self._step_oscillator(
                self._rp1_pos,
                self._rp1_vel,
                dt_s=dt_s,
                omega_n=wn_rp1,
                lateral_accel_xy=a_lat_rp1,
                max_disp_m=self.max_displacement_ratio * self.spec.rp1_tank.radius_m,
            )
        else:
            self._rp1_pos[:] = 0.0
            self._rp1_vel[:] = 0.0

        # Tank-level liquid centroid shifts (passed to exact 3D Parallel Axis Theorem)
        lox_com_xy = (
            (m_s_lox / lox_kg) * self._lox_pos
            if lox_kg > 1e-6 and m_s_lox > 0.0
            else np.zeros(2, dtype=np.float64)
        )
        rp1_com_xy = (
            (m_s_rp1 / rp1_kg) * self._rp1_pos
            if rp1_kg > 1e-6 and m_s_rp1 > 0.0
            else np.zeros(2, dtype=np.float64)
        )

        # Mass-weighted average slosh displacement across both tanks
        m_s_tot = m_s_lox + m_s_rp1
        if m_s_tot > 1e-6:
            slosh_xy = (m_s_lox * self._lox_pos + m_s_rp1 * self._rp1_pos) / m_s_tot
        else:
            slosh_xy = np.zeros(2, dtype=np.float64)

        # Exact net vehicle CoM lateral shift
        m_tot = max(1.0, float(total_mass_kg))
        com_shift_xy = (m_s_lox * self._lox_pos + m_s_rp1 * self._rp1_pos) / m_tot
        com_body = np.array(
            [com_shift_xy[0], com_shift_xy[1], float(com_z_m)], dtype=np.float64
        )

        # Slosh reaction forces transmitted through tank walls & baffles onto rocket body
        zeta = self.baffle_damping_ratio
        f_lox_xy = (
            m_s_lox
            * (wn_lox * wn_lox * self._lox_pos + 2.0 * zeta * wn_lox * self._lox_vel)
            if m_s_lox > 0.0
            else np.zeros(2, dtype=np.float64)
        )
        f_rp1_xy = (
            m_s_rp1
            * (wn_rp1 * wn_rp1 * self._rp1_pos + 2.0 * zeta * wn_rp1 * self._rp1_vel)
            if m_s_rp1 > 0.0
            else np.zeros(2, dtype=np.float64)
        )

        f_lox = np.array([f_lox_xy[0], f_lox_xy[1], 0.0], dtype=np.float64)
        f_rp1 = np.array([f_rp1_xy[0], f_rp1_xy[1], 0.0], dtype=np.float64)
        f_total = f_lox + f_rp1
        f_mag = float(np.linalg.norm(f_total))
        if f_mag > self.max_slosh_force_n and f_mag > 1e-9:
            scale = self.max_slosh_force_n / f_mag
            f_lox *= scale
            f_rp1 *= scale
            f_total *= scale

        r_lox = np.array([lox_com_xy[0], lox_com_xy[1], z_lox], dtype=np.float64)
        r_rp1 = np.array([rp1_com_xy[0], rp1_com_xy[1], z_rp1], dtype=np.float64)
        tau_slosh = np.cross(r_lox - com_body, f_lox) + np.cross(
            r_rp1 - com_body, f_rp1
        )

        return SloshOutput(
            lox_slosh_xy_m=self._lox_pos.copy(),
            rp1_slosh_xy_m=self._rp1_pos.copy(),
            lox_com_xy_m=lox_com_xy,
            rp1_com_xy_m=rp1_com_xy,
            slosh_xy_m=slosh_xy,
            com_shift_xy_m=com_shift_xy,
            com_body_m=com_body,
            slosh_force_body_n=f_total,
            slosh_torque_body_nm=tau_slosh,
            lox_slosh_mass_kg=float(m_s_lox),
            rp1_slosh_mass_kg=float(m_s_rp1),
        )
