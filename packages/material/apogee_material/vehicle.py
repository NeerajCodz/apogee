"""Vehicle structural geometry, component mass breakdown, and inertia primitives."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .materials import HULL_MATERIAL_PRESETS, get_material


def hollow_cylinder_inertia(
    mass_kg: float,
    r_inner_m: float,
    r_outer_m: float,
    length_m: float,
) -> tuple[float, float, float]:
    """Principal inertia (Ixx, Iyy, Izz) of a hollow cylinder about its centroid."""
    if mass_kg <= 0.0:
        return (0.0, 0.0, 0.0)
    r2_sum = r_inner_m * r_inner_m + r_outer_m * r_outer_m
    izz = 0.5 * mass_kg * r2_sum
    ixx = (mass_kg / 12.0) * (3.0 * r2_sum + length_m * length_m)
    return (ixx, ixx, izz)


def solid_cylinder_inertia(
    mass_kg: float,
    radius_m: float,
    length_m: float,
) -> tuple[float, float, float]:
    """Principal inertia (Ixx, Iyy, Izz) of a solid cylinder about its centroid."""
    return hollow_cylinder_inertia(mass_kg, 0.0, radius_m, length_m)


def frustum_shell_inertia(
    mass_kg: float,
    r_bottom_m: float,
    r_top_m: float,
    height_m: float,
) -> tuple[tuple[float, float, float], float]:
    """Principal inertia and centroid offset from bottom of a thin conical frustum shell.

    Returns ``((Ixx, Iyy, Izz), z_centroid_from_bottom)``.
    """
    if mass_kg <= 0.0:
        return ((0.0, 0.0, 0.0), 0.5 * height_m)
    r1 = max(0.0, float(r_bottom_m))
    r2 = max(0.0, float(r_top_m))
    r_sum = r1 + r2
    if r_sum <= 0.0:
        return ((0.0, 0.0, 0.0), 0.5 * height_m)
    z_c = height_m * (r1 + 2.0 * r2) / (3.0 * r_sum)
    izz = 0.5 * mass_kg * (r1 * r1 + r2 * r2)
    z_var = (height_m * height_m) * (
        (r1 * r1 + 4.0 * r1 * r2 + r2 * r2) / (18.0 * r_sum * r_sum)
    )
    ixx = 0.5 * izz + mass_kg * z_var
    return ((ixx, ixx, izz), z_c)


def symmetric_quad_inertia(
    single_mass_kg: float,
    single_local_diag: tuple[float, float, float],
    radial_offset_m: float,
) -> tuple[float, float, float]:
    """Combined inertia of 4 identical components placed at 0/90/180/270 deg in XY."""
    ix, iy, iz = single_local_diag
    ixx_local = 2.0 * (ix + iy)
    iyy_local = 2.0 * (ix + iy)
    izz_local = 4.0 * iz
    r2 = radial_offset_m * radial_offset_m
    return (
        ixx_local + 2.0 * single_mass_kg * r2,
        iyy_local + 2.0 * single_mass_kg * r2,
        izz_local + 4.0 * single_mass_kg * r2,
    )


def symmetric_quad_rod_inertia(
    single_mass_kg: float,
    length_m: float,
    radial_mid_m: float,
    tilt_from_z_rad: float,
) -> tuple[float, float, float]:
    """Combined diagonal inertia of 4 symmetric angled landing-leg struts about their Z midplane."""
    s = math.sin(tilt_from_z_rad)
    c = math.cos(tilt_from_z_rad)
    factor = (single_mass_kg * length_m * length_m) / 12.0
    local_diag = (factor * (c * c), factor, factor * (s * s))
    return symmetric_quad_inertia(single_mass_kg, local_diag, radial_mid_m)


@dataclass(frozen=True)
class EngineClusterPreset:
    """Multi-engine aft cluster geometry and nozzle expansion parameters."""

    key: str
    name: str
    num_engines: int
    positions_xy_m: tuple[tuple[float, float], ...]
    nozzle_expansion_ratio: float
    chamber_pressure_pa: float
    description: str = ""


def _ring_positions(
    count: int, radius_m: float, *, include_center: bool
) -> tuple[tuple[float, float], ...]:
    pts: list[tuple[float, float]] = []
    if include_center:
        pts.append((0.0, 0.0))
    ring_n = count - (1 if include_center else 0)
    for idx in range(ring_n):
        angle = 2.0 * math.pi * idx / ring_n
        x = radius_m * math.cos(angle)
        y = radius_m * math.sin(angle)
        pts.append((0.0 if abs(x) < 1e-12 else x, 0.0 if abs(y) < 1e-12 else y))
    return tuple(pts)


ENGINE_CLUSTER_PRESETS: dict[str, EngineClusterPreset] = {
    "1_engine": EngineClusterPreset(
        key="1_engine",
        name="Single Center Engine",
        num_engines=1,
        positions_xy_m=((0.0, 0.0),),
        nozzle_expansion_ratio=16.0,
        chamber_pressure_pa=9_700_000.0,
        description="Single center-mounted regenerative gimballed engine.",
    ),
    "3_engine": EngineClusterPreset(
        key="3_engine",
        name="3-Engine Tri-Cluster",
        num_engines=3,
        positions_xy_m=_ring_positions(3, 0.30, include_center=False),
        nozzle_expansion_ratio=16.0,
        chamber_pressure_pa=9_700_000.0,
        description="Three-engine triangular landing/reentry cluster.",
    ),
    "9_engine_octaweb": EngineClusterPreset(
        key="9_engine_octaweb",
        name="9-Engine Octaweb",
        num_engines=9,
        positions_xy_m=_ring_positions(9, 0.42, include_center=True),
        nozzle_expansion_ratio=16.0,
        chamber_pressure_pa=9_700_000.0,
        description="Center engine surrounded by an 8-engine Octaweb thrust ring.",
    ),
}

_CLUSTER_COUNT_MAP: dict[int, str] = {
    1: "1_engine",
    3: "3_engine",
    9: "9_engine_octaweb",
}


def get_engine_cluster_preset(cluster: str | int) -> EngineClusterPreset:
    """Resolve an engine cluster preset by string key or integer engine count (1, 3, 9)."""
    if isinstance(cluster, int) and not isinstance(cluster, bool):
        if cluster in _CLUSTER_COUNT_MAP:
            return ENGINE_CLUSTER_PRESETS[_CLUSTER_COUNT_MAP[cluster]]
        raise ValueError(
            f"unknown engine count {cluster!r}; expected one of {sorted(_CLUSTER_COUNT_MAP)}"
        )
    if isinstance(cluster, str) and cluster in ENGINE_CLUSTER_PRESETS:
        return ENGINE_CLUSTER_PRESETS[cluster]
    raise ValueError(
        f"unknown engine cluster {cluster!r}; expected one of {sorted(ENGINE_CLUSTER_PRESETS)} or 1/3/9"
    )


def list_engine_cluster_presets() -> list[dict[str, object]]:
    """Return API/UI-friendly metadata for selectable multi-engine cluster presets."""
    return [
        {
            "key": preset.key,
            "name": preset.name,
            "num_engines": preset.num_engines,
            "positions_xy_m": [[x, y] for x, y in preset.positions_xy_m],
            "nozzle_expansion_ratio": preset.nozzle_expansion_ratio,
            "chamber_pressure_pa": preset.chamber_pressure_pa,
            "description": preset.description,
        }
        for preset in ENGINE_CLUSTER_PRESETS.values()
    ]


@dataclass(frozen=True)
class StructuralComponent:
    """A rigid dry structural component in rocket body coordinates (+Z up)."""

    name: str
    material_key: str
    mass_kg: float
    com_body_m: tuple[float, float, float]
    inertia_diag_kgm2: tuple[float, float, float]
    z_min_m: float
    z_max_m: float


@dataclass(frozen=True)
class TankSpec:
    """Cylindrical internal propellant tank geometry and capacity."""

    name: str
    material_key: str
    z_bottom_m: float
    z_top_m: float
    radius_m: float
    max_propellant_kg: float
    density_kg_m3: float

    @property
    def height_m(self) -> float:
        return self.z_top_m - self.z_bottom_m

    @property
    def cross_section_m2(self) -> float:
        return math.pi * self.radius_m * self.radius_m

    @property
    def max_capacity_kg(self) -> float:
        return self.cross_section_m2 * self.height_m * self.density_kg_m3


@dataclass(frozen=True)
class VehicleSpec:
    """Complete physical specification of the APOGEE Mk-II reusable booster."""

    name: str
    material_preset: str
    hull_length_m: float
    hull_radius_m: float
    hull_wall_thickness_m: float
    nozzle_z_m: float
    foot_z_m: float
    foot_radius_m: float
    components: tuple[StructuralComponent, ...]
    lox_tank: TankSpec
    rp1_tank: TankSpec
    of_mixture_ratio: float
    max_propellant_kg: float
    max_thrust_n: float
    min_throttle: float
    max_gimbal_rad: float
    gimbal_rate_limit_rad_s: float
    throttle_tau_s: float
    isp_sl_s: float
    isp_vac_s: float
    rcs_z_m: float
    rcs_roll_torque_nm: float
    grid_fin_z_m: float
    grid_fin_area_m2: float
    engine_cluster: str = "1_engine"

    @property
    def dry_mass_kg(self) -> float:
        return sum(component.mass_kg for component in self.components)

    @property
    def wet_mass_kg(self) -> float:
        return self.dry_mass_kg + self.max_propellant_kg

    @property
    def reference_area_m2(self) -> float:
        return math.pi * self.hull_radius_m * self.hull_radius_m

    @property
    def side_area_m2(self) -> float:
        return 2.0 * self.hull_radius_m * self.hull_length_m

    def to_metadata(self) -> dict[str, object]:
        """Serialize vehicle geometry and material summary for telemetry v2 / API."""
        hull_mat = get_material(self.material_preset)
        cluster_preset = get_engine_cluster_preset(self.engine_cluster)
        return {
            "name": self.name,
            "material_preset": self.material_preset,
            "material_name": hull_mat.name,
            "hull_density_kg_m3": hull_mat.density_kg_m3,
            "hull_yield_strength_mpa": hull_mat.yield_strength_mpa,
            "hull_length_m": self.hull_length_m,
            "hull_radius_m": self.hull_radius_m,
            "nozzle_z_m": self.nozzle_z_m,
            "foot_z_m": self.foot_z_m,
            "foot_radius_m": self.foot_radius_m,
            "dry_mass_kg": round(self.dry_mass_kg, 3),
            "max_propellant_kg": round(self.max_propellant_kg, 3),
            "wet_mass_kg": round(self.wet_mass_kg, 3),
            "max_thrust_n": round(self.max_thrust_n, 3),
            "min_throttle": self.min_throttle,
            "max_gimbal_rad": round(self.max_gimbal_rad, 6),
            "isp_sl_s": self.isp_sl_s,
            "isp_vac_s": self.isp_vac_s,
            "lox_tank_z_m": [self.lox_tank.z_bottom_m, self.lox_tank.z_top_m],
            "rp1_tank_z_m": [self.rp1_tank.z_bottom_m, self.rp1_tank.z_top_m],
            "engine_cluster": cluster_preset.key,
            "num_engines": cluster_preset.num_engines,
        }


def build_vehicle_spec(
    material_preset: str = "al_li_2195",
    *,
    max_propellant_kg: float = 1800.0,
    max_thrust_n: float | None = None,
    min_throttle: float = 0.2,
    of_mixture_ratio: float = 2.56,
    engine_cluster: str | int = "1_engine",
) -> VehicleSpec:
    """Build the APOGEE Mk-II reusable booster for a chosen structural hull material."""
    if material_preset not in HULL_MATERIAL_PRESETS:
        raise ValueError(
            f"material_preset must be one of {HULL_MATERIAL_PRESETS}, got {material_preset!r}"
        )
    cluster_preset = get_engine_cluster_preset(engine_cluster)
    if max_propellant_kg <= 0.0:
        raise ValueError("max_propellant_kg must be positive")
    if not 0.0 <= min_throttle < 1.0:
        raise ValueError("min_throttle must lie in [0, 1)")
    if of_mixture_ratio <= 0.0:
        raise ValueError("of_mixture_ratio must be positive")

    hull_mat = get_material(material_preset)
    ti_mat = get_material("ti_6al_4v")
    inc_mat = get_material("inconel_718")
    cfrp_mat = get_material("carbon_composite")
    lox_mat = get_material("lox")
    rp1_mat = get_material("rp1")

    hull_length_m = 12.0
    hull_radius_m = 0.60
    hull_wall_m = 0.008
    r_inner_hull = hull_radius_m - hull_wall_m

    # 1. Primary cylindrical fuselage shell: z in [-6.0, +6.0]
    hull_vol = math.pi * (hull_radius_m**2 - r_inner_hull**2) * hull_length_m
    hull_mass = hull_vol * hull_mat.density_kg_m3
    hull_comp = StructuralComponent(
        name="fuselage_shell",
        material_key=hull_mat.key,
        mass_kg=hull_mass,
        com_body_m=(0.0, 0.0, 0.0),
        inertia_diag_kgm2=hollow_cylinder_inertia(
            hull_mass, r_inner_hull, hull_radius_m, hull_length_m
        ),
        z_min_m=-6.0,
        z_max_m=6.0,
    )

    # 2. Nose / interstage reinforced collar: z in [+4.4, +6.0]
    interstage_len = 1.6
    interstage_wall = 0.006
    interstage_r_out = r_inner_hull
    interstage_r_in = interstage_r_out - interstage_wall
    interstage_vol = (
        math.pi * (interstage_r_out**2 - interstage_r_in**2) * interstage_len
    )
    interstage_mass = interstage_vol * hull_mat.density_kg_m3
    interstage_comp = StructuralComponent(
        name="nose_interstage",
        material_key=hull_mat.key,
        mass_kg=interstage_mass,
        com_body_m=(0.0, 0.0, 5.2),
        inertia_diag_kgm2=hollow_cylinder_inertia(
            interstage_mass, interstage_r_in, interstage_r_out, interstage_len
        ),
        z_min_m=4.4,
        z_max_m=6.0,
    )

    # 3. Three cryogenic tank bulkheads at z = +4.4, 0.0, -4.4 (hull material)
    bulkhead_r = r_inner_hull
    bulkhead_t = 0.008
    single_bh_mass = math.pi * bulkhead_r**2 * bulkhead_t * hull_mat.density_kg_m3
    bh_inert = solid_cylinder_inertia(single_bh_mass, bulkhead_r, bulkhead_t)
    bh_total_mass = 3.0 * single_bh_mass
    bh_ixx = 3.0 * bh_inert[0] + 2.0 * single_bh_mass * (4.4**2)
    bh_izz = 3.0 * bh_inert[2]
    bulkheads_comp = StructuralComponent(
        name="tank_bulkheads",
        material_key=hull_mat.key,
        mass_kg=bh_total_mass,
        com_body_m=(0.0, 0.0, 0.0),
        inertia_diag_kgm2=(bh_ixx, bh_ixx, bh_izz),
        z_min_m=-4.4,
        z_max_m=4.4,
    )

    # 4. Avionics & flight-computer bay at z = +5.0 m
    avionics_mass = 90.0
    avionics_comp = StructuralComponent(
        name="avionics_bay",
        material_key="al_li_2195",
        mass_kg=avionics_mass,
        com_body_m=(0.0, 0.0, 5.0),
        inertia_diag_kgm2=solid_cylinder_inertia(avionics_mass, 0.45, 0.50),
        z_min_m=4.75,
        z_max_m=5.25,
    )

    # 5. Four Ti-6Al-4V grid fins at z = +4.8 m, radial centroid 0.85 m
    single_fin_vol = 0.0045
    single_fin_mass = single_fin_vol * ti_mat.density_kg_m3
    fin_local = (
        single_fin_mass * (0.45**2 + 0.08**2) / 12.0,
        single_fin_mass * (0.55**2 + 0.08**2) / 12.0,
        single_fin_mass * (0.55**2 + 0.45**2) / 12.0,
    )
    grid_fins_comp = StructuralComponent(
        name="grid_fins",
        material_key=ti_mat.key,
        mass_kg=4.0 * single_fin_mass,
        com_body_m=(0.0, 0.0, 4.8),
        inertia_diag_kgm2=symmetric_quad_inertia(single_fin_mass, fin_local, 0.85),
        z_min_m=4.55,
        z_max_m=5.05,
    )

    # 6. Four cold-gas nitrogen RCS thruster pods at z = +5.2 m, radial offset 0.62 m
    single_rcs_mass = 15.0
    rcs_local = solid_cylinder_inertia(single_rcs_mass, 0.10, 0.35)
    rcs_comp = StructuralComponent(
        name="rcs_pods",
        material_key=ti_mat.key,
        mass_kg=4.0 * single_rcs_mass,
        com_body_m=(0.0, 0.0, 5.2),
        inertia_diag_kgm2=symmetric_quad_inertia(single_rcs_mass, rcs_local, 0.62),
        z_min_m=5.0,
        z_max_m=5.4,
    )

    # 7. Ti-6Al-4V Octaweb thrust structure at z = -5.6 m
    octaweb_vol = 0.048
    octaweb_mass = octaweb_vol * ti_mat.density_kg_m3
    octaweb_comp = StructuralComponent(
        name="octaweb_thrust_structure",
        material_key=ti_mat.key,
        mass_kg=octaweb_mass,
        com_body_m=(0.0, 0.0, -5.6),
        inertia_diag_kgm2=hollow_cylinder_inertia(octaweb_mass, 0.25, 0.58, 0.70),
        z_min_m=-5.95,
        z_max_m=-5.25,
    )

    # 8. Inconel 718 regenerative-cooled engine bell + turbopump assembly at z = -6.3 m
    engine_vol = 0.030
    engine_mass = engine_vol * inc_mat.density_kg_m3
    bell_inertia, bell_zc = frustum_shell_inertia(engine_mass, 0.34, 0.14, 0.90)
    engine_z_com = -6.75 + bell_zc
    engine_comp = StructuralComponent(
        name="engine_bell_inconel",
        material_key=inc_mat.key,
        mass_kg=engine_mass,
        com_body_m=(0.0, 0.0, engine_z_com),
        inertia_diag_kgm2=bell_inertia,
        z_min_m=-6.75,
        z_max_m=-5.85,
    )

    # 9. Four carbon-fiber articulated landing legs (attach z=-5.8, foot z=-7.2, r=2.4)
    leg_dr = 1.80
    leg_dz = 1.40
    leg_len = math.hypot(leg_dr, leg_dz)
    leg_tilt = math.atan2(leg_dr, leg_dz)
    single_leg_vol = 0.025
    single_leg_mass = single_leg_vol * cfrp_mat.density_kg_m3
    legs_comp = StructuralComponent(
        name="landing_legs_cfrp",
        material_key=cfrp_mat.key,
        mass_kg=4.0 * single_leg_mass,
        com_body_m=(0.0, 0.0, -6.5),
        inertia_diag_kgm2=symmetric_quad_rod_inertia(
            single_leg_mass, leg_len, 1.50, leg_tilt
        ),
        z_min_m=-7.2,
        z_max_m=-5.8,
    )

    components = (
        hull_comp,
        interstage_comp,
        bulkheads_comp,
        avionics_comp,
        grid_fins_comp,
        rcs_comp,
        octaweb_comp,
        engine_comp,
        legs_comp,
    )

    tank_radius_m = 0.56
    lox_share = of_mixture_ratio / (1.0 + of_mixture_ratio)
    max_lox_kg = max_propellant_kg * lox_share
    max_rp1_kg = max_propellant_kg - max_lox_kg

    lox_tank = TankSpec(
        name="lox_tank",
        material_key=lox_mat.key,
        z_bottom_m=0.2,
        z_top_m=4.4,
        radius_m=tank_radius_m,
        max_propellant_kg=max_lox_kg,
        density_kg_m3=lox_mat.density_kg_m3,
    )
    rp1_tank = TankSpec(
        name="rp1_tank",
        material_key=rp1_mat.key,
        z_bottom_m=-4.4,
        z_top_m=-0.2,
        radius_m=tank_radius_m,
        max_propellant_kg=max_rp1_kg,
        density_kg_m3=rp1_mat.density_kg_m3,
    )
    if max_lox_kg > lox_tank.max_capacity_kg:
        raise ValueError("max LOX mass exceeds upper tank volume capacity")
    if max_rp1_kg > rp1_tank.max_capacity_kg:
        raise ValueError("max RP-1 mass exceeds lower tank volume capacity")

    dry_mass = sum(c.mass_kg for c in components)
    wet_mass = dry_mass + max_propellant_kg
    if max_thrust_n is None:
        if material_preset == "steel_304l":
            max_thrust_n = max(75000.0, round(wet_mass * 9.80665 * 1.95, -2))
        else:
            max_thrust_n = 75000.0
    if max_thrust_n <= 0.0:
        raise ValueError("max_thrust_n must be positive")

    return VehicleSpec(
        name="APOGEE Mk-II",
        material_preset=material_preset,
        hull_length_m=hull_length_m,
        hull_radius_m=hull_radius_m,
        hull_wall_thickness_m=hull_wall_m,
        nozzle_z_m=-6.75,
        foot_z_m=-7.2,
        foot_radius_m=2.4,
        components=components,
        lox_tank=lox_tank,
        rp1_tank=rp1_tank,
        of_mixture_ratio=of_mixture_ratio,
        max_propellant_kg=max_propellant_kg,
        max_thrust_n=float(max_thrust_n),
        min_throttle=float(min_throttle),
        max_gimbal_rad=math.radians(10.0),
        gimbal_rate_limit_rad_s=math.radians(40.0),
        throttle_tau_s=0.08,
        isp_sl_s=282.0,
        isp_vac_s=311.0,
        rcs_z_m=5.2,
        rcs_roll_torque_nm=1200.0,
        grid_fin_z_m=4.8,
        grid_fin_area_m2=0.80,
        engine_cluster=cluster_preset.key,
    )


def default_vehicle_spec() -> VehicleSpec:
    """Return the default Al-Li 2195 APOGEE Mk-II vehicle specification."""
    return build_vehicle_spec("al_li_2195")


def compute_dry_mass_summary(spec: VehicleSpec) -> dict[str, float]:
    """Return component-by-component dry mass dictionary plus total."""
    summary = {c.name: c.mass_kg for c in spec.components}
    summary["total_dry_kg"] = spec.dry_mass_kg
    return summary


def validate_inertia_physical(inertia_diag: np.ndarray) -> bool:
    """Check positivity and triangle inequalities for principal moments of inertia."""
    ix, iy, iz = map(float, inertia_diag)
    if ix <= 0.0 or iy <= 0.0 or iz <= 0.0:
        return False
    return (ix + iy >= iz - 1e-9) and (iy + iz >= ix - 1e-9) and (iz + ix >= iy - 1e-9)
