"""Real-world aerospace material density and property database (SI units)."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class MaterialSpec:
    """Physical properties of a structural, propulsion, or propellant material."""

    key: str
    name: str
    category: str
    density_kg_m3: float
    yield_strength_mpa: float | None = None
    max_temp_k: float | None = None
    description: str = ""


MATERIALS: dict[str, MaterialSpec] = {
    "al_li_2195": MaterialSpec(
        key="al_li_2195",
        name="Al-Li 2195",
        category="structural",
        density_kg_m3=2710.0,
        yield_strength_mpa=520.0,
        max_temp_k=450.0,
        description="Aerospace aluminum-lithium alloy used in cryogenic booster tanks.",
    ),
    "steel_304l": MaterialSpec(
        key="steel_304l",
        name="Stainless Steel 304L",
        category="structural",
        density_kg_m3=8000.0,
        yield_strength_mpa=290.0,
        max_temp_k=1100.0,
        description="Cryogenic austenitic stainless steel with high thermal tolerance.",
    ),
    "carbon_composite": MaterialSpec(
        key="carbon_composite",
        name="Carbon Fiber Composite",
        category="structural",
        density_kg_m3=1600.0,
        yield_strength_mpa=600.0,
        max_temp_k=420.0,
        description="High-stiffness carbon-fiber-reinforced polymer airframe composite.",
    ),
    "inconel_718": MaterialSpec(
        key="inconel_718",
        name="Inconel 718",
        category="propulsion",
        density_kg_m3=8190.0,
        yield_strength_mpa=1035.0,
        max_temp_k=1250.0,
        description="Nickel-chromium superalloy for regenerative engine bells.",
    ),
    "ti_6al_4v": MaterialSpec(
        key="ti_6al_4v",
        name="Titanium Ti-6Al-4V",
        category="structural",
        density_kg_m3=4430.0,
        yield_strength_mpa=880.0,
        max_temp_k=870.0,
        description="High-temperature titanium alloy for grid fins and octaweb structure.",
    ),
    "lox": MaterialSpec(
        key="lox",
        name="Liquid Oxygen (LOX)",
        category="propellant",
        density_kg_m3=1141.0,
        description="Cryogenic liquid oxygen oxidizer at ~90 K.",
    ),
    "rp1": MaterialSpec(
        key="rp1",
        name="RP-1 Kerosene",
        category="propellant",
        density_kg_m3=810.0,
        description="Refined rocket-grade kerosene fuel at ~293 K.",
    ),
    "ch4": MaterialSpec(
        key="ch4",
        name="Liquid Methane (LCH4)",
        category="propellant",
        density_kg_m3=422.0,
        description="Cryogenic liquid methane fuel at ~111 K.",
    ),
}

HULL_MATERIAL_PRESETS: tuple[str, ...] = (
    "al_li_2195",
    "steel_304l",
    "carbon_composite",
)


def get_material(key: str) -> MaterialSpec:
    """Return a MaterialSpec by key or raise ValueError for unknown keys."""
    if not isinstance(key, str) or key not in MATERIALS:
        raise ValueError(
            f"unknown material {key!r}; expected one of {sorted(MATERIALS)}"
        )
    return MATERIALS[key]


def list_hull_presets() -> list[dict[str, object]]:
    """Return UI/API-friendly metadata for selectable structural hull materials."""
    presets: list[dict[str, object]] = []
    for key in HULL_MATERIAL_PRESETS:
        mat = MATERIALS[key]
        presets.append(
            {
                "key": mat.key,
                "name": mat.name,
                "density_kg_m3": mat.density_kg_m3,
                "yield_strength_mpa": mat.yield_strength_mpa,
                "max_temp_k": mat.max_temp_k,
                "description": mat.description,
            }
        )
    return presets
