"""Inverse-square planetary gravity model."""

from __future__ import annotations

import math

import numpy as np
from apogee_aerodynamics import PlanetSpec, get_planet


def inverse_square_gravity(
    g0_mps2: float,
    planet_radius_m: float,
    altitude_m: float,
) -> float:
    """Compute g(h) = g0 * (R / (R + max(0, h)))^2."""
    h = max(0.0, float(altitude_m))
    r = float(planet_radius_m)
    ratio = r / (r + h)
    return float(g0_mps2) * ratio * ratio


class GravityModel:
    """Altitude-dependent inverse-square gravity vector in world Z-up coordinates."""

    def __init__(
        self,
        planet: str | PlanetSpec = "earth",
        *,
        gravity_override_mps2: float | None = None,
    ) -> None:
        self.planet = get_planet(planet) if isinstance(planet, str) else planet
        if gravity_override_mps2 is not None:
            g = float(gravity_override_mps2)
            if not math.isfinite(g) or g <= 0.0:
                raise ValueError("gravity_override_mps2 must be finite and positive")
            self.g0_mps2 = g
        else:
            self.g0_mps2 = self.planet.gravity_surface_mps2

    def magnitude_at(self, altitude_m: float) -> float:
        """Scalar gravity acceleration magnitude at ``altitude_m``."""
        return inverse_square_gravity(self.g0_mps2, self.planet.radius_m, altitude_m)

    def vector_world_at(self, altitude_m: float) -> np.ndarray:
        """3D gravity acceleration vector ``[0, 0, -g(h)]`` in world frame."""
        return np.array([0.0, 0.0, -self.magnitude_at(altitude_m)], dtype=np.float64)
