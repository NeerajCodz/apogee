"""Dynamic mass, Center of Mass (CoM), and Moment of Inertia conservation."""

from __future__ import annotations

from dataclasses import dataclass

import mujoco
import numpy as np
from apogee_material import TankSpec, VehicleSpec, solid_cylinder_inertia


@dataclass(frozen=True)
class MassProperties:
    """Instantaneous rigid-body mass properties in body coordinates (+Z up)."""

    total_mass_kg: float
    dry_mass_kg: float
    propellant_mass_kg: float
    lox_mass_kg: float
    rp1_mass_kg: float
    propellant_fraction: float
    lox_fraction: float
    rp1_fraction: float
    lox_fill_height_m: float
    rp1_fill_height_m: float
    com_body_m: np.ndarray
    inertia_diag_kgm2: np.ndarray
    inertia_tensor_kgm2: np.ndarray


def _liquid_column_state(
    tank: TankSpec,
    mass_kg: float,
    lateral_com_xy_m: tuple[float, float] | np.ndarray = (0.0, 0.0),
) -> tuple[float, float, np.ndarray, tuple[float, float, float]]:
    """Return (clamped_mass, fill_height_m, com_body_m, local_diag_inertia)."""
    clamped = float(min(max(mass_kg, 0.0), tank.max_propellant_kg))
    if clamped <= 0.0:
        return (
            0.0,
            0.0,
            np.array([0.0, 0.0, tank.z_bottom_m], dtype=np.float64),
            (0.0, 0.0, 0.0),
        )
    volume_m3 = clamped / tank.density_kg_m3
    fill_height_m = min(volume_m3 / tank.cross_section_m2, tank.height_m)
    z_com = tank.z_bottom_m + 0.5 * fill_height_m
    cx, cy = float(lateral_com_xy_m[0]), float(lateral_com_xy_m[1])
    local_inertia = solid_cylinder_inertia(clamped, tank.radius_m, fill_height_m)
    return (
        clamped,
        fill_height_m,
        np.array([cx, cy, z_com], dtype=np.float64),
        local_inertia,
    )


def compute_mass_properties(
    spec: VehicleSpec,
    lox_kg: float,
    rp1_kg: float,
    *,
    lox_com_xy_m: tuple[float, float] | np.ndarray = (0.0, 0.0),
    rp1_com_xy_m: tuple[float, float] | np.ndarray = (0.0, 0.0),
) -> MassProperties:
    """Compute exact instantaneous total mass, 3D CoM, and 3x3 inertia tensor.

    Applies the exact 3D Parallel Axis Theorem across every dry structural
    component and both draining/sloshing cryogenic liquid columns (LOX & RP-1).
    """
    lox_m, lox_h, lox_com, lox_i = _liquid_column_state(
        spec.lox_tank, lox_kg, lox_com_xy_m
    )
    rp1_m, rp1_h, rp1_com, rp1_i = _liquid_column_state(
        spec.rp1_tank, rp1_kg, rp1_com_xy_m
    )

    masses: list[float] = []
    coms: list[np.ndarray] = []
    local_diags: list[tuple[float, float, float]] = []

    dry_mass = 0.0
    for comp in spec.components:
        dry_mass += comp.mass_kg
        masses.append(comp.mass_kg)
        coms.append(np.asarray(comp.com_body_m, dtype=np.float64))
        local_diags.append(comp.inertia_diag_kgm2)

    if lox_m > 0.0:
        masses.append(lox_m)
        coms.append(lox_com)
        local_diags.append(lox_i)
    if rp1_m > 0.0:
        masses.append(rp1_m)
        coms.append(rp1_com)
        local_diags.append(rp1_i)

    prop_mass = lox_m + rp1_m
    total_mass = dry_mass + prop_mass

    weighted_pos = np.zeros(3, dtype=np.float64)
    for m, r in zip(masses, coms, strict=True):
        weighted_pos += m * r
    com_body = weighted_pos / total_mass

    eye3 = np.eye(3, dtype=np.float64)
    inertia_tensor = np.zeros((3, 3), dtype=np.float64)
    for m, r, diag in zip(masses, coms, local_diags, strict=True):
        d = r - com_body
        d2 = float(np.dot(d, d))
        inertia_tensor += np.diag(diag) + m * (d2 * eye3 - np.outer(d, d))

    inertia_diag = np.diag(inertia_tensor).copy()
    prop_frac = (
        prop_mass / spec.max_propellant_kg if spec.max_propellant_kg > 0 else 0.0
    )
    lox_frac = (
        lox_m / spec.lox_tank.max_propellant_kg
        if spec.lox_tank.max_propellant_kg > 0
        else 0.0
    )
    rp1_frac = (
        rp1_m / spec.rp1_tank.max_propellant_kg
        if spec.rp1_tank.max_propellant_kg > 0
        else 0.0
    )

    return MassProperties(
        total_mass_kg=total_mass,
        dry_mass_kg=dry_mass,
        propellant_mass_kg=prop_mass,
        lox_mass_kg=lox_m,
        rp1_mass_kg=rp1_m,
        propellant_fraction=float(prop_frac),
        lox_fraction=float(lox_frac),
        rp1_fraction=float(rp1_frac),
        lox_fill_height_m=float(lox_h),
        rp1_fill_height_m=float(rp1_h),
        com_body_m=com_body,
        inertia_diag_kgm2=inertia_diag,
        inertia_tensor_kgm2=inertia_tensor,
    )


def sync_mujoco_mass_properties(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    body_id: int,
    props: MassProperties,
    *,
    scratch_data: mujoco.MjData | None = None,
) -> None:
    """Update MuJoCo body mass, CoM (`body_ipos`), and principal inertia in-place.

    Requires the target body to be compiled with a non-zero initial ``<inertial pos>``
    (i.e. ``body_simple == 0``) so MuJoCo allocates the full coupled 6x6 mass matrix,
    then calls ``mujoco.mj_setConst`` so all derived inertial constants update.

    Because ``mujoco.mj_setConst`` resets ``qpos`` to ``qpos0`` on the ``MjData``
    passed to it, pass a dedicated ``scratch_data`` (fastest) or let this helper
    save and restore the live ``data`` state automatically.
    """
    if int(model.body_simple[body_id]) != 0:
        raise ValueError(
            "MuJoCo body was compiled as simple (zero initial inertial pos); "
            "declare a non-zero <inertial pos='0 0 -1.0' .../> in MJCF to enable "
            "coupled dynamic CoM shifting."
        )
    model.body_mass[body_id] = props.total_mass_kg
    model.body_ipos[body_id] = props.com_body_m
    model.body_inertia[body_id] = props.inertia_diag_kgm2
    if scratch_data is not None:
        mujoco.mj_setConst(model, scratch_data)
        return
    saved_qpos = data.qpos.copy()
    saved_qvel = data.qvel.copy()
    saved_warm = data.qacc_warmstart.copy()
    saved_xfrc = data.xfrc_applied.copy()
    saved_qfrc = data.qfrc_applied.copy()
    saved_time = float(data.time)
    mujoco.mj_setConst(model, data)
    data.qpos[:] = saved_qpos
    data.qvel[:] = saved_qvel
    data.qacc_warmstart[:] = saved_warm
    data.xfrc_applied[:] = saved_xfrc
    data.qfrc_applied[:] = saved_qfrc
    data.time = saved_time
