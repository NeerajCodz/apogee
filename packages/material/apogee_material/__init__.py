"""Aerospace material density database and structural vehicle geometry."""

from .materials import (
    HULL_MATERIAL_PRESETS,
    MATERIALS,
    MaterialSpec,
    get_material,
    list_hull_presets,
)
from .vehicle import (
    StructuralComponent,
    TankSpec,
    VehicleSpec,
    build_vehicle_spec,
    compute_dry_mass_summary,
    default_vehicle_spec,
    frustum_shell_inertia,
    hollow_cylinder_inertia,
    solid_cylinder_inertia,
    symmetric_quad_inertia,
    symmetric_quad_rod_inertia,
    validate_inertia_physical,
)

__all__ = [
    "HULL_MATERIAL_PRESETS",
    "MATERIALS",
    "MaterialSpec",
    "StructuralComponent",
    "TankSpec",
    "VehicleSpec",
    "build_vehicle_spec",
    "compute_dry_mass_summary",
    "default_vehicle_spec",
    "frustum_shell_inertia",
    "get_material",
    "hollow_cylinder_inertia",
    "list_hull_presets",
    "solid_cylinder_inertia",
    "symmetric_quad_inertia",
    "symmetric_quad_rod_inertia",
    "validate_inertia_physical",
]
