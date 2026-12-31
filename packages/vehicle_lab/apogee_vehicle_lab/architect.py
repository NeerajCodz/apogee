"""Parametric custom rocket vehicle architect and analytical engineering report."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any

from apogee_aerodynamics import AerodynamicsModel, get_planet
from apogee_material import (
    HULL_MATERIAL_PRESETS,
    StructuralComponent,
    TankSpec,
    VehicleSpec,
    frustum_shell_inertia,
    get_engine_cluster_preset,
    get_material,
    hollow_cylinder_inertia,
    solid_cylinder_inertia,
    symmetric_quad_inertia,
    symmetric_quad_rod_inertia,
    validate_inertia_physical,
)
from apogee_physics import compute_mass_properties

STANDARD_GRAVITY_MPS2 = 9.80665
SEA_LEVEL_PRESSURE_PA = 101_325.0


@dataclass(frozen=True)
class PropellantSpec:
    """Bipropellant chemistry, densities, mixture ratio, and nominal specific impulse."""

    key: str
    name: str
    oxidizer_key: str
    fuel_key: str
    oxidizer_density_kg_m3: float
    fuel_density_kg_m3: float
    of_mixture_ratio: float
    isp_sl_nominal_s: float
    isp_vac_nominal_s: float
    plume_style: str
    description: str

    @property
    def bulk_density_kg_m3(self) -> float:
        r = self.of_mixture_ratio
        return (1.0 + r) / (
            r / self.oxidizer_density_kg_m3 + 1.0 / self.fuel_density_kg_m3
        )


PROPELLANT_SPECS: dict[str, PropellantSpec] = {
    "kerolox": PropellantSpec(
        key="kerolox",
        name="LOX / RP-1 (Kerolox)",
        oxidizer_key="lox",
        fuel_key="rp1",
        oxidizer_density_kg_m3=get_material("lox").density_kg_m3,
        fuel_density_kg_m3=get_material("rp1").density_kg_m3,
        of_mixture_ratio=2.56,
        isp_sl_nominal_s=282.0,
        isp_vac_nominal_s=311.0,
        plume_style="amber_kerolox",
        description="Dense liquid oxygen and RP-1 kerosene with high bulk density and warm amber Mach diamonds.",
    ),
    "methalox": PropellantSpec(
        key="methalox",
        name="LOX / LCH4 (Methalox)",
        oxidizer_key="lox",
        fuel_key="ch4",
        oxidizer_density_kg_m3=get_material("lox").density_kg_m3,
        fuel_density_kg_m3=get_material("ch4").density_kg_m3,
        of_mixture_ratio=3.60,
        isp_sl_nominal_s=330.0,
        isp_vac_nominal_s=363.0,
        plume_style="violet_methalox",
        description="High-Isp liquid oxygen and liquid methane with clean blue-violet shock diamonds.",
    ),
}


def get_propellant_spec(propellant_type: str) -> PropellantSpec:
    """Resolve a supported bipropellant specification by key."""
    key = str(propellant_type).strip().lower()
    if key not in PROPELLANT_SPECS:
        raise ValueError(
            f"propellant_type must be one of {sorted(PROPELLANT_SPECS)}, got {propellant_type!r}"
        )
    return PROPELLANT_SPECS[key]


def list_propellant_specs() -> list[dict[str, Any]]:
    """Return JSON-serializable metadata for selectable propellant chemistries."""
    return [
        {
            "key": spec.key,
            "name": spec.name,
            "oxidizer_key": spec.oxidizer_key,
            "fuel_key": spec.fuel_key,
            "oxidizer_density_kg_m3": spec.oxidizer_density_kg_m3,
            "fuel_density_kg_m3": spec.fuel_density_kg_m3,
            "bulk_density_kg_m3": round(spec.bulk_density_kg_m3, 2),
            "of_mixture_ratio": spec.of_mixture_ratio,
            "isp_sl_s": spec.isp_sl_nominal_s,
            "isp_vac_s": spec.isp_vac_nominal_s,
            "plume_style": spec.plume_style,
            "description": spec.description,
        }
        for spec in PROPELLANT_SPECS.values()
    ]


def _check_finite_range(value: Any, name: str, lo: float, hi: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a finite number")
    val = float(value)
    if not math.isfinite(val):
        raise ValueError(f"{name} must be a finite number")
    if val < lo or val > hi:
        raise ValueError(f"{name} must lie in [{lo}, {hi}], got {val}")
    return val


@dataclass(frozen=True)
class CustomVehicleParams:
    """Parametric rocket geometry, materials, propulsion, and mission planet inputs."""

    hull_length_m: float = 12.0
    hull_radius_m: float = 0.60
    wall_thickness_mm: float = 8.0
    material_preset: str = "al_li_2195"
    propellant_type: str = "kerolox"
    engine_cluster: int | str = 1
    expansion_ratio: float = 16.0
    leg_span_m: float = 2.4
    grid_fin_area_m2: float = 0.80
    propellant_fraction: float = 0.85
    planet: str = "earth"
    name: str = "APOGEE Custom Booster"

    def __post_init__(self) -> None:
        length = _check_finite_range(self.hull_length_m, "hull_length_m", 6.0, 24.0)
        radius = _check_finite_range(self.hull_radius_m, "hull_radius_m", 0.3, 1.4)
        wall_mm = _check_finite_range(
            self.wall_thickness_mm, "wall_thickness_mm", 2.0, 12.0
        )
        exp_ratio = _check_finite_range(
            self.expansion_ratio, "expansion_ratio", 8.0, 40.0
        )
        leg_span = _check_finite_range(self.leg_span_m, "leg_span_m", 1.5, 5.0)
        fin_area = _check_finite_range(
            self.grid_fin_area_m2, "grid_fin_area_m2", 0.3, 2.0
        )
        prop_frac = _check_finite_range(
            self.propellant_fraction, "propellant_fraction", 0.1, 1.0
        )

        mat = str(self.material_preset).strip().lower()
        if mat not in HULL_MATERIAL_PRESETS:
            raise ValueError(
                f"material_preset must be one of {HULL_MATERIAL_PRESETS}, got {self.material_preset!r}"
            )
        prop = get_propellant_spec(self.propellant_type).key
        cluster = get_engine_cluster_preset(self.engine_cluster)
        planet_key = get_planet(str(self.planet).strip().lower()).key

        object.__setattr__(self, "hull_length_m", length)
        object.__setattr__(self, "hull_radius_m", radius)
        object.__setattr__(self, "wall_thickness_mm", wall_mm)
        object.__setattr__(self, "material_preset", mat)
        object.__setattr__(self, "propellant_type", prop)
        object.__setattr__(self, "engine_cluster", cluster.num_engines)
        object.__setattr__(self, "expansion_ratio", exp_ratio)
        object.__setattr__(self, "leg_span_m", leg_span)
        object.__setattr__(self, "grid_fin_area_m2", fin_area)
        object.__setattr__(self, "propellant_fraction", prop_frac)
        object.__setattr__(self, "planet", planet_key)
        object.__setattr__(self, "name", str(self.name or "APOGEE Custom Booster"))

    @classmethod
    def from_mapping(
        cls, params: CustomVehicleParams | dict[str, Any] | None
    ) -> CustomVehicleParams:
        """Construct validated `CustomVehicleParams` from a dataclass, dict, or None."""
        if params is None:
            return cls()
        if isinstance(params, cls):
            return params
        if not isinstance(params, dict):
            raise TypeError("params must be a CustomVehicleParams instance or dict")
        allowed = {
            "hull_length_m",
            "hull_radius_m",
            "wall_thickness_mm",
            "material_preset",
            "propellant_type",
            "engine_cluster",
            "expansion_ratio",
            "leg_span_m",
            "grid_fin_area_m2",
            "propellant_fraction",
            "planet",
            "name",
        }
        filtered = {k: v for k, v in params.items() if k in allowed and v is not None}
        return cls(**filtered)


VEHICLE_PRESETS: dict[str, CustomVehicleParams] = {
    "apogee_mk2": CustomVehicleParams(
        name="APOGEE Mk-II",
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
    ),
    "heavy_octaweb": CustomVehicleParams(
        name="Heavy Octaweb Booster",
        hull_length_m=18.0,
        hull_radius_m=0.95,
        wall_thickness_mm=9.0,
        material_preset="al_li_2195",
        propellant_type="kerolox",
        engine_cluster=9,
        expansion_ratio=16.0,
        leg_span_m=3.6,
        grid_fin_area_m2=1.40,
        propellant_fraction=0.88,
        planet="earth",
    ),
    "starship_methalox": CustomVehicleParams(
        name="Methalox Stainless Lander",
        hull_length_m=20.0,
        hull_radius_m=1.10,
        wall_thickness_mm=6.0,
        material_preset="steel_304l",
        propellant_type="methalox",
        engine_cluster=3,
        expansion_ratio=24.0,
        leg_span_m=3.8,
        grid_fin_area_m2=1.50,
        propellant_fraction=0.85,
        planet="mars",
    ),
    "lunar_hopper": CustomVehicleParams(
        name="Lunar Carbon Hopper",
        hull_length_m=8.0,
        hull_radius_m=0.55,
        wall_thickness_mm=4.5,
        material_preset="carbon_composite",
        propellant_type="methalox",
        engine_cluster=1,
        expansion_ratio=36.0,
        leg_span_m=2.8,
        grid_fin_area_m2=0.30,
        propellant_fraction=0.75,
        planet="moon",
    ),
}


def list_vehicle_presets() -> list[dict[str, Any]]:
    """Return UI/API-friendly parametric vehicle templates."""
    return [{"key": key, **asdict(preset)} for key, preset in VEHICLE_PRESETS.items()]


def _effective_isp(
    prop: PropellantSpec, expansion_ratio: float, ambient_pressure_pa: float
) -> tuple[float, float, float]:
    """Compute (isp_sl_s, isp_vac_s, isp_effective_s) accounting for nozzle expansion ratio."""
    ln_ratio = math.log(expansion_ratio / 16.0)
    isp_vac = prop.isp_vac_nominal_s * (1.0 + 0.045 * ln_ratio)
    overexpansion_penalty = 0.0022 * max(0.0, expansion_ratio - 16.0)
    isp_sl = prop.isp_sl_nominal_s * (1.0 + 0.030 * ln_ratio - overexpansion_penalty)
    isp_sl = max(180.0, min(isp_sl, isp_vac))
    p_frac = min(1.0, max(0.0, ambient_pressure_pa / SEA_LEVEL_PRESSURE_PA))
    isp_eff = isp_vac - (isp_vac - isp_sl) * p_frac
    return (isp_sl, isp_vac, isp_eff)


def _assemble_vehicle(
    params: CustomVehicleParams,
) -> tuple[VehicleSpec, dict[str, float]]:
    """Build exact `VehicleSpec` and analytical component masses for `params`."""
    hull_mat = get_material(params.material_preset)
    ti_mat = get_material("ti_6al_4v")
    inc_mat = get_material("inconel_718")
    cfrp_mat = get_material("carbon_composite")
    prop_spec = get_propellant_spec(params.propellant_type)
    cluster_preset = get_engine_cluster_preset(params.engine_cluster)
    planet = get_planet(params.planet)

    length_m = params.hull_length_m
    half_l = 0.5 * length_m
    radius_m = params.hull_radius_m
    wall_m = params.wall_thickness_mm / 1000.0
    r_inner = max(0.05, radius_m - wall_m)

    # 1. Fuselage primary shell + reinforced nose/interstage collar
    hull_vol = math.pi * (radius_m * radius_m - r_inner * r_inner) * length_m
    fuselage_mass = hull_vol * hull_mat.density_kg_m3
    fuselage_comp = StructuralComponent(
        name="fuselage_shell",
        material_key=hull_mat.key,
        mass_kg=fuselage_mass,
        com_body_m=(0.0, 0.0, 0.0),
        inertia_diag_kgm2=hollow_cylinder_inertia(
            fuselage_mass, r_inner, radius_m, length_m
        ),
        z_min_m=-half_l,
        z_max_m=half_l,
    )

    interstage_len = 0.133 * length_m
    interstage_wall = min(0.75 * wall_m, 0.5 * r_inner)
    interstage_r_in = max(0.04, r_inner - interstage_wall)
    interstage_vol = (
        math.pi
        * (r_inner * r_inner - interstage_r_in * interstage_r_in)
        * interstage_len
    )
    interstage_mass = interstage_vol * hull_mat.density_kg_m3
    interstage_z = half_l - 0.5 * interstage_len
    interstage_comp = StructuralComponent(
        name="nose_interstage",
        material_key=hull_mat.key,
        mass_kg=interstage_mass,
        com_body_m=(0.0, 0.0, interstage_z),
        inertia_diag_kgm2=hollow_cylinder_inertia(
            interstage_mass, interstage_r_in, r_inner, interstage_len
        ),
        z_min_m=half_l - interstage_len,
        z_max_m=half_l,
    )
    hull_kg = fuselage_mass + interstage_mass

    # 2. Cryogenic tank bulkheads (upper, common, lower) + internal baffle hardware
    tank_top_z = 0.365 * length_m
    tank_bot_z = -0.365 * length_m
    single_bh_mass = (
        1.15 * math.pi * (r_inner * r_inner) * wall_m * hull_mat.density_kg_m3
    )
    bh_inert = solid_cylinder_inertia(single_bh_mass, r_inner, wall_m)
    baffle_factor = 1.15
    tanks_kg = 3.0 * single_bh_mass * baffle_factor
    bh_ixx = (
        3.0 * bh_inert[0] + 2.0 * single_bh_mass * (tank_top_z * tank_top_z)
    ) * baffle_factor
    bh_izz = 3.0 * bh_inert[2] * baffle_factor
    tanks_comp = StructuralComponent(
        name="tank_bulkheads",
        material_key=hull_mat.key,
        mass_kg=tanks_kg,
        com_body_m=(0.0, 0.0, 0.0),
        inertia_diag_kgm2=(bh_ixx, bh_ixx, bh_izz),
        z_min_m=tank_bot_z,
        z_max_m=tank_top_z,
    )

    # 3. Avionics flight-computer bay + 4 cold-gas RCS pods
    r_scale = radius_m / 0.60
    avionics_bay_mass = 65.0 + 25.0 * r_scale
    avionics_z = 0.415 * length_m
    avionics_comp = StructuralComponent(
        name="avionics_bay",
        material_key="al_li_2195",
        mass_kg=avionics_bay_mass,
        com_body_m=(0.0, 0.0, avionics_z),
        inertia_diag_kgm2=solid_cylinder_inertia(
            avionics_bay_mass, 0.72 * radius_m, 0.50
        ),
        z_min_m=avionics_z - 0.25,
        z_max_m=avionics_z + 0.25,
    )

    single_rcs_mass = 12.0 + 3.0 * r_scale
    rcs_z = 0.435 * length_m
    rcs_local = solid_cylinder_inertia(single_rcs_mass, 0.10, 0.35)
    rcs_comp = StructuralComponent(
        name="rcs_pods",
        material_key=ti_mat.key,
        mass_kg=4.0 * single_rcs_mass,
        com_body_m=(0.0, 0.0, rcs_z),
        inertia_diag_kgm2=symmetric_quad_inertia(
            single_rcs_mass, rcs_local, radius_m + 0.03
        ),
        z_min_m=rcs_z - 0.18,
        z_max_m=rcs_z + 0.18,
    )
    avionics_kg = avionics_bay_mass + 4.0 * single_rcs_mass

    # 4. Four Titanium Ti-6Al-4V grid fins
    grid_fin_z = 0.40 * length_m
    grid_fins_kg = params.grid_fin_area_m2 * 0.0225 * ti_mat.density_kg_m3
    single_fin_mass = 0.25 * grid_fins_kg
    fin_span = math.sqrt(max(0.05, params.grid_fin_area_m2 / 4.0))
    fin_local = (
        single_fin_mass * (fin_span * fin_span + 0.08 * 0.08) / 12.0,
        single_fin_mass * (fin_span * fin_span + 0.08 * 0.08) / 12.0,
        single_fin_mass * (2.0 * fin_span * fin_span) / 12.0,
    )
    grid_fins_comp = StructuralComponent(
        name="grid_fins",
        material_key=ti_mat.key,
        mass_kg=grid_fins_kg,
        com_body_m=(0.0, 0.0, grid_fin_z),
        inertia_diag_kgm2=symmetric_quad_inertia(
            single_fin_mass, fin_local, radius_m + 0.5 * fin_span
        ),
        z_min_m=grid_fin_z - 0.25,
        z_max_m=grid_fin_z + 0.25,
    )

    # 5. Aft Ti-6Al-4V thrust structure + Inconel 718 engine cluster bells & turbopumps
    cluster_struct_mult = {1: 1.0, 3: 1.25, 9: 1.65}[cluster_preset.num_engines]
    cluster_eng_mult = {1: 1.0, 3: 1.48, 9: 2.25}[cluster_preset.num_engines]
    nozzle_bell_mult = 0.85 + 0.15 * math.sqrt(params.expansion_ratio / 16.0)

    thrust_struct_vol = 0.048 * (r_scale**1.6) * cluster_struct_mult
    thrust_struct_mass = thrust_struct_vol * ti_mat.density_kg_m3
    thrust_struct_z = -half_l + 0.35
    thrust_struct_comp = StructuralComponent(
        name="octaweb_thrust_structure",
        material_key=ti_mat.key,
        mass_kg=thrust_struct_mass,
        com_body_m=(0.0, 0.0, thrust_struct_z),
        inertia_diag_kgm2=hollow_cylinder_inertia(
            thrust_struct_mass, 0.40 * radius_m, 0.96 * radius_m, 0.70
        ),
        z_min_m=-half_l,
        z_max_m=-half_l + 0.70,
    )

    bell_height_m = 0.85 * (0.75 + 0.25 * math.sqrt(params.expansion_ratio / 16.0))
    nozzle_z_m = -half_l - bell_height_m
    engine_vol = 0.030 * (r_scale**1.4) * cluster_eng_mult * nozzle_bell_mult
    engine_bell_mass = engine_vol * inc_mat.density_kg_m3
    bell_r_exit = min(
        radius_m * 0.85, 0.34 * r_scale * (params.expansion_ratio / 16.0) ** 0.25
    )
    bell_r_throat = max(0.06, 0.40 * bell_r_exit)
    bell_inertia, bell_zc = frustum_shell_inertia(
        engine_bell_mass, bell_r_exit, bell_r_throat, bell_height_m
    )
    engine_comp = StructuralComponent(
        name="engine_bell_inconel",
        material_key=inc_mat.key,
        mass_kg=engine_bell_mass,
        com_body_m=(0.0, 0.0, nozzle_z_m + bell_zc),
        inertia_diag_kgm2=bell_inertia,
        z_min_m=nozzle_z_m,
        z_max_m=-half_l,
    )
    engines_kg = thrust_struct_mass + engine_bell_mass

    # 6. Four CFRP articulated landing legs
    leg_attach_z = -half_l + 0.20
    foot_z_m = min(nozzle_z_m - 0.45, -half_l - 1.20)
    leg_dr = max(0.35, params.leg_span_m - radius_m)
    leg_dz = abs(leg_attach_z - foot_z_m)
    leg_len = math.hypot(leg_dr, leg_dz)
    leg_tilt = math.atan2(leg_dr, leg_dz)
    # Cross-section scales mildly with vehicle radius & leg span
    nominal_leg_len = math.hypot(1.80, 1.40)
    single_leg_vol = 0.025 * (leg_len / nominal_leg_len) * (0.65 + 0.35 * r_scale)
    single_leg_mass = single_leg_vol * cfrp_mat.density_kg_m3
    legs_kg = 4.0 * single_leg_mass
    legs_comp = StructuralComponent(
        name="landing_legs_cfrp",
        material_key=cfrp_mat.key,
        mass_kg=legs_kg,
        com_body_m=(0.0, 0.0, 0.5 * (leg_attach_z + foot_z_m)),
        inertia_diag_kgm2=symmetric_quad_rod_inertia(
            single_leg_mass,
            leg_len,
            0.5 * (radius_m + params.leg_span_m),
            leg_tilt,
        ),
        z_min_m=foot_z_m,
        z_max_m=leg_attach_z,
    )

    components = (
        fuselage_comp,
        interstage_comp,
        tanks_comp,
        avionics_comp,
        grid_fins_comp,
        rcs_comp,
        thrust_struct_comp,
        engine_comp,
        legs_comp,
    )

    # 7. Exact stoichiometric cryogenic propellant tank partitioning
    r_tank = max(0.18, r_inner - 0.03)
    tank_area = math.pi * r_tank * r_tank
    total_tank_h = 0.68 * length_m
    gap_h = 0.02 * length_m
    # Stoichiometric volume split: V_ox / V_fuel = (O/F / rho_ox) / (1 / rho_fuel)
    ox_vol_term = prop_spec.of_mixture_ratio / prop_spec.oxidizer_density_kg_m3
    fuel_vol_term = 1.0 / prop_spec.fuel_density_kg_m3
    ox_vol_frac = ox_vol_term / (ox_vol_term + fuel_vol_term)
    h_ox = total_tank_h * ox_vol_frac
    h_fuel = total_tank_h - h_ox

    # Place fuel tank aft and LOX tank forward (standard booster layout)
    z_fuel_bot = -0.5 * (total_tank_h + gap_h)
    z_fuel_top = z_fuel_bot + h_fuel
    z_ox_bot = z_fuel_top + gap_h
    z_ox_top = z_ox_bot + h_ox

    # 88% usable volume accounts for elliptical domes, ullage, and downcomer
    ullage_efficiency = 0.88
    max_lox_kg = tank_area * h_ox * prop_spec.oxidizer_density_kg_m3 * ullage_efficiency
    max_fuel_kg = tank_area * h_fuel * prop_spec.fuel_density_kg_m3 * ullage_efficiency
    max_propellant_kg = max_lox_kg + max_fuel_kg

    lox_tank = TankSpec(
        name="lox_tank",
        material_key=prop_spec.oxidizer_key,
        z_bottom_m=z_ox_bot,
        z_top_m=z_ox_top,
        radius_m=r_tank,
        max_propellant_kg=max_lox_kg,
        density_kg_m3=prop_spec.oxidizer_density_kg_m3,
    )
    fuel_tank = TankSpec(
        name=f"{prop_spec.fuel_key}_tank",
        material_key=prop_spec.fuel_key,
        z_bottom_m=z_fuel_bot,
        z_top_m=z_fuel_top,
        radius_m=r_tank,
        max_propellant_kg=max_fuel_kg,
        density_kg_m3=prop_spec.fuel_density_kg_m3,
    )

    # 8. Propulsion performance: Isp & thrust sizing by cluster + hull scale
    isp_sl_s, isp_vac_s, _ = _effective_isp(
        prop_spec, params.expansion_ratio, planet.sea_level_pressure_pa
    )
    cluster_thrust_mult = {1: 1.0, 3: 1.65, 9: 2.65}[cluster_preset.num_engines]
    # Methalox high-chamber-pressure engines deliver ~12% higher thrust density
    prop_thrust_mult = 1.12 if params.propellant_type == "methalox" else 1.0
    max_thrust_n = 130_000.0 * (r_scale**1.8) * cluster_thrust_mult * prop_thrust_mult

    spec = VehicleSpec(
        name=params.name,
        material_preset=params.material_preset,
        hull_length_m=length_m,
        hull_radius_m=radius_m,
        hull_wall_thickness_m=wall_m,
        nozzle_z_m=nozzle_z_m,
        foot_z_m=foot_z_m,
        foot_radius_m=params.leg_span_m,
        components=components,
        lox_tank=lox_tank,
        rp1_tank=fuel_tank,
        of_mixture_ratio=prop_spec.of_mixture_ratio,
        max_propellant_kg=max_propellant_kg,
        max_thrust_n=float(max_thrust_n),
        min_throttle=0.20,
        max_gimbal_rad=math.radians(10.0),
        gimbal_rate_limit_rad_s=math.radians(40.0),
        throttle_tau_s=0.08,
        isp_sl_s=isp_sl_s,
        isp_vac_s=isp_vac_s,
        rcs_z_m=rcs_z,
        rcs_roll_torque_nm=1200.0 * (r_scale**1.5),
        grid_fin_z_m=grid_fin_z,
        grid_fin_area_m2=params.grid_fin_area_m2,
        engine_cluster=cluster_preset.key,
    )

    masses = {
        "hull_kg": hull_kg,
        "tanks_kg": tanks_kg,
        "avionics_kg": avionics_kg,
        "engines_kg": engines_kg,
        "legs_kg": legs_kg,
        "grid_fins_kg": grid_fins_kg,
    }
    return spec, masses


def build_custom_vehicle_spec(
    params: CustomVehicleParams | dict[str, Any] | None = None,
) -> VehicleSpec:
    """Build a valid physical `VehicleSpec` from parametric vehicle design inputs."""
    validated = CustomVehicleParams.from_mapping(params)
    spec, _ = _assemble_vehicle(validated)
    return spec


def design_vehicle_with_spec(
    params: CustomVehicleParams | dict[str, Any] | None = None,
) -> tuple[VehicleSpec, dict[str, Any]]:
    """Build a custom `VehicleSpec` AND its complete JSON-serializable engineering report."""
    validated = CustomVehicleParams.from_mapping(params)
    spec, masses = _assemble_vehicle(validated)
    hull_mat = get_material(validated.material_preset)
    prop_spec = get_propellant_spec(validated.propellant_type)
    planet = get_planet(validated.planet)

    lox_loaded_kg = spec.lox_tank.max_propellant_kg * validated.propellant_fraction
    fuel_loaded_kg = spec.rp1_tank.max_propellant_kg * validated.propellant_fraction
    mp_wet = compute_mass_properties(spec, lox_loaded_kg, fuel_loaded_kg)
    mp_dry = compute_mass_properties(spec, 0.0, 0.0)

    if not validate_inertia_physical(mp_wet.inertia_diag_kgm2):
        raise ValueError(
            "computed wet inertia tensor violated physical triangle inequality"
        )
    if not validate_inertia_physical(mp_dry.inertia_diag_kgm2):
        raise ValueError(
            "computed dry inertia tensor violated physical triangle inequality"
        )

    aero = AerodynamicsModel(spec)
    cop_z_m = float(aero._default_cop_body()[2])
    com_wet_z_m = float(mp_wet.com_body_m[2])
    com_dry_z_m = float(mp_dry.com_body_m[2])
    # Retrograde tail-first descent stability: CoP above CoM => positive restoring margin
    static_margin_wet_m = cop_z_m - com_wet_z_m
    static_margin_dry_m = cop_z_m - com_dry_z_m

    g_planet = planet.gravity_surface_mps2
    twr_wet = spec.max_thrust_n / max(1e-6, mp_wet.total_mass_kg * g_planet)
    twr_dry = spec.max_thrust_n / max(1e-6, mp_dry.total_mass_kg * g_planet)

    isp_sl_s, isp_vac_s, isp_eff_s = _effective_isp(
        prop_spec, validated.expansion_ratio, planet.sea_level_pressure_pa
    )
    mass_ratio = mp_wet.total_mass_kg / max(1e-6, mp_dry.total_mass_kg)
    delta_v_mps = isp_eff_s * STANDARD_GRAVITY_MPS2 * math.log(mass_ratio)
    delta_v_vac_mps = isp_vac_s * STANDARD_GRAVITY_MPS2 * math.log(mass_ratio)

    # Structural bending + axial compression safety factor under design max-Q + max gimbal load
    r_out = validated.hull_radius_m
    r_in = max(0.05, r_out - validated.wall_thickness_mm / 1000.0)
    wall_area_m2 = math.pi * (r_out * r_out - r_in * r_in)
    i_beam_m4 = 0.25 * math.pi * (r_out**4 - r_in**4)
    sec_mod_m3 = i_beam_m4 / r_out

    sigma_axial_pa = spec.max_thrust_n / max(wall_area_m2, 1e-6)
    gimbal_lat_n = spec.max_thrust_n * math.sin(spec.max_gimbal_rad)
    m_gimbal_nm = gimbal_lat_n * (0.35 * validated.hull_length_m)
    atmo_scale = planet.sea_level_density_kgm3 / 1.225
    q_design_pa = 25_000.0 * atmo_scale
    aero_lat_n = q_design_pa * spec.side_area_m2 * 0.35
    m_aero_nm = aero_lat_n * (0.25 * validated.hull_length_m)
    sigma_bend_pa = (m_gimbal_nm + m_aero_nm) / max(sec_mod_m3, 1e-9)
    yield_pa = float(hull_mat.yield_strength_mpa or 300.0) * 1e6
    max_bending_safety_factor = yield_pa / max(sigma_axial_pa + sigma_bend_pa, 1.0)

    warnings: list[str] = []
    if twr_wet < 1.05:
        warnings.append(
            f"Low wet TWR ({twr_wet:.2f} < 1.05 on {planet.name}); add engines or reduce mass."
        )
    if max_bending_safety_factor < 1.25:
        warnings.append(
            f"Structural bending safety factor ({max_bending_safety_factor:.2f}) below 1.25 flight margin."
        )
    if static_margin_dry_m < 0.0:
        warnings.append(
            "Negative dry aerodynamic static margin; increase grid fin area or lower aft mass."
        )
    if validated.leg_span_m < 1.8 * validated.hull_radius_m:
        warnings.append(
            "Narrow landing leg stance relative to hull diameter increases tip-over risk."
        )

    feasible = twr_wet >= 1.0 and max_bending_safety_factor >= 1.0
    dry_mass_kg = float(mp_dry.dry_mass_kg)
    propellant_kg = float(mp_wet.propellant_mass_kg)
    wet_mass_kg = float(mp_wet.total_mass_kg)

    vehicle_meta = spec.to_metadata()
    vehicle_meta.update(
        {
            "propellant_type": validated.propellant_type,
            "propellant_name": prop_spec.name,
            "expansion_ratio": round(validated.expansion_ratio, 2),
            "wall_thickness_mm": round(validated.wall_thickness_mm, 2),
            "leg_span_m": round(validated.leg_span_m, 3),
            "grid_fin_area_m2": round(validated.grid_fin_area_m2, 3),
            "propellant_fraction": round(validated.propellant_fraction, 4),
            "planet": validated.planet,
        }
    )

    mass_breakdown = {
        "hull_kg": round(masses["hull_kg"], 2),
        "tanks_kg": round(masses["tanks_kg"], 2),
        "avionics_kg": round(masses["avionics_kg"], 2),
        "engines_kg": round(masses["engines_kg"], 2),
        "legs_kg": round(masses["legs_kg"], 2),
        "grid_fins_kg": round(masses["grid_fins_kg"], 2),
        "dry_mass_kg": round(dry_mass_kg, 2),
        "propellant_kg": round(propellant_kg, 2),
        "lox_kg": round(lox_loaded_kg, 2),
        "fuel_kg": round(fuel_loaded_kg, 2),
        "wet_mass_kg": round(wet_mass_kg, 2),
        "propellant_mass_fraction": round(propellant_kg / max(wet_mass_kg, 1e-6), 4),
    }

    report: dict[str, Any] = {
        "params": asdict(validated),
        "vehicle": vehicle_meta,
        "mass_breakdown": mass_breakdown,
        "hull_kg": mass_breakdown["hull_kg"],
        "tanks_kg": mass_breakdown["tanks_kg"],
        "avionics_kg": mass_breakdown["avionics_kg"],
        "engines_kg": mass_breakdown["engines_kg"],
        "legs_kg": mass_breakdown["legs_kg"],
        "grid_fins_kg": mass_breakdown["grid_fins_kg"],
        "dry_mass_kg": mass_breakdown["dry_mass_kg"],
        "propellant_kg": mass_breakdown["propellant_kg"],
        "wet_mass_kg": mass_breakdown["wet_mass_kg"],
        "com_wet_z_m": round(com_wet_z_m, 4),
        "com_dry_z_m": round(com_dry_z_m, 4),
        "cop_z_m": round(cop_z_m, 4),
        "static_margin_wet_m": round(static_margin_wet_m, 4),
        "static_margin_dry_m": round(static_margin_dry_m, 4),
        "inertia_wet_kgm2": [round(float(v), 2) for v in mp_wet.inertia_diag_kgm2],
        "inertia_dry_kgm2": [round(float(v), 2) for v in mp_dry.inertia_diag_kgm2],
        "twr_wet": round(twr_wet, 3),
        "twr_dry": round(twr_dry, 3),
        "max_thrust_n": round(spec.max_thrust_n, 2),
        "isp_sl_s": round(isp_sl_s, 2),
        "isp_vac_s": round(isp_vac_s, 2),
        "isp_effective_s": round(isp_eff_s, 2),
        "delta_v_mps": round(delta_v_mps, 2),
        "delta_v_vac_mps": round(delta_v_vac_mps, 2),
        "max_bending_safety_factor": round(max_bending_safety_factor, 3),
        "propellant_type": validated.propellant_type,
        "material_preset": validated.material_preset,
        "planet": validated.planet,
        "engine_cluster": validated.engine_cluster,
        "expansion_ratio": round(validated.expansion_ratio, 2),
        "feasible": feasible,
        "warnings": warnings,
    }
    return spec, report


def design_vehicle(
    params: CustomVehicleParams | dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Design a custom parametric rocket and return a JSON-serializable engineering report."""
    _, report = design_vehicle_with_spec(params)
    return report
