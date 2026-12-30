"""Planetary gravity presets, exponential ISA atmosphere, and 3D wind models."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class PlanetSpec:
    """Planetary gravity and exponential ISA-like atmosphere specification."""

    key: str
    name: str
    gravity_surface_mps2: float
    radius_m: float
    sea_level_density_kgm3: float
    sea_level_pressure_pa: float
    sea_level_temp_k: float
    scale_height_m: float
    lapse_rate_k_per_m: float
    gas_constant_j_kg_k: float
    gamma: float
    sutton_graves_k: float = 1.7415e-4


PLANETS: dict[str, PlanetSpec] = {
    "earth": PlanetSpec(
        key="earth",
        name="Earth",
        gravity_surface_mps2=9.80665,
        radius_m=6_371_000.0,
        sea_level_density_kgm3=1.225,
        sea_level_pressure_pa=101_325.0,
        sea_level_temp_k=288.15,
        scale_height_m=8_500.0,
        lapse_rate_k_per_m=0.0065,
        gas_constant_j_kg_k=287.05,
        gamma=1.40,
        sutton_graves_k=1.7415e-4,
    ),
    "mars": PlanetSpec(
        key="mars",
        name="Mars",
        gravity_surface_mps2=3.72076,
        radius_m=3_389_500.0,
        sea_level_density_kgm3=0.020,
        sea_level_pressure_pa=610.0,
        sea_level_temp_k=210.0,
        scale_height_m=11_100.0,
        lapse_rate_k_per_m=0.0022,
        gas_constant_j_kg_k=188.92,
        gamma=1.29,
        sutton_graves_k=1.898e-4,
    ),
    "moon": PlanetSpec(
        key="moon",
        name="Moon",
        gravity_surface_mps2=1.625,
        radius_m=1_737_400.0,
        sea_level_density_kgm3=0.0,
        sea_level_pressure_pa=0.0,
        sea_level_temp_k=250.0,
        scale_height_m=1.0,
        lapse_rate_k_per_m=0.0,
        gas_constant_j_kg_k=287.05,
        gamma=1.40,
        sutton_graves_k=0.0,
    ),
}


def get_planet(key: str) -> PlanetSpec:
    """Return a PlanetSpec by preset key or raise ValueError."""
    if not isinstance(key, str) or key not in PLANETS:
        raise ValueError(f"unknown planet {key!r}; expected one of {sorted(PLANETS)}")
    return PLANETS[key]


def list_planet_presets() -> list[dict[str, object]]:
    """Return API-friendly list of planetary presets."""
    return [
        {
            "key": p.key,
            "name": p.name,
            "gravity_surface_mps2": p.gravity_surface_mps2,
            "radius_m": p.radius_m,
            "sea_level_density_kgm3": p.sea_level_density_kgm3,
            "sea_level_pressure_pa": p.sea_level_pressure_pa,
            "scale_height_m": p.scale_height_m,
        }
        for p in PLANETS.values()
    ]


@dataclass(frozen=True)
class AtmosphereState:
    """Local gravitational and atmospheric conditions at a given altitude."""

    altitude_m: float
    gravity_mps2: float
    density_kgm3: float
    pressure_pa: float
    temperature_k: float
    speed_of_sound_mps: float


class AtmosphereModel:
    """Altitude-dependent inverse-square gravity and exponential atmosphere."""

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
            self.gravity_surface_mps2 = g
        else:
            self.gravity_surface_mps2 = self.planet.gravity_surface_mps2

    def gravity_at(self, altitude_m: float) -> float:
        """Inverse-square gravity magnitude g(h) = g0 * (R / (R + max(0, h)))^2."""
        h = max(0.0, float(altitude_m))
        r = self.planet.radius_m
        ratio = r / (r + h)
        return self.gravity_surface_mps2 * ratio * ratio

    def sample(self, altitude_m: float) -> AtmosphereState:
        """Evaluate gravity, air density, pressure, temperature, and speed of sound."""
        h = max(0.0, float(altitude_m))
        g = self.gravity_at(h)
        p = self.planet
        if p.sea_level_density_kgm3 <= 0.0:
            return AtmosphereState(
                altitude_m=h,
                gravity_mps2=g,
                density_kgm3=0.0,
                pressure_pa=0.0,
                temperature_k=p.sea_level_temp_k,
                speed_of_sound_mps=0.0,
            )
        decay = math.exp(-h / p.scale_height_m)
        density = p.sea_level_density_kgm3 * decay
        pressure = p.sea_level_pressure_pa * decay
        temp = max(120.0, p.sea_level_temp_k - p.lapse_rate_k_per_m * min(h, 11_000.0))
        speed_of_sound = math.sqrt(p.gamma * p.gas_constant_j_kg_k * temp)
        return AtmosphereState(
            altitude_m=h,
            gravity_mps2=g,
            density_kgm3=density,
            pressure_pa=pressure,
            temperature_k=temp,
            speed_of_sound_mps=speed_of_sound,
        )


class WindModel:
    """3D steady wind with boundary-layer shear and seeded Ornstein-Uhlenbeck gusts."""

    def __init__(
        self,
        mean_wind_world_mps: tuple[float, float, float] | np.ndarray = (0.0, 0.0, 0.0),
        *,
        turbulence_intensity: float = 0.0,
        correlation_time_s: float = 2.5,
        reference_altitude_m: float = 20.0,
        shear_exponent: float = 0.143,
        seed: int | None = None,
    ) -> None:
        mean = np.asarray(mean_wind_world_mps, dtype=np.float64)
        if mean.shape != (3,) or not np.isfinite(mean).all():
            raise ValueError("mean_wind_world_mps must be a finite 3-vector")
        if turbulence_intensity < 0.0 or not math.isfinite(turbulence_intensity):
            raise ValueError("turbulence_intensity must be nonnegative and finite")
        if correlation_time_s <= 0.0 or not math.isfinite(correlation_time_s):
            raise ValueError("correlation_time_s must be positive and finite")
        self.mean_wind_world_mps = mean.copy()
        self.turbulence_intensity = float(turbulence_intensity)
        self.correlation_time_s = float(correlation_time_s)
        self.reference_altitude_m = float(reference_altitude_m)
        self.shear_exponent = float(shear_exponent)
        self._rng = np.random.default_rng(seed)
        self._gust_mps = np.zeros(3, dtype=np.float64)
        self._impulse_gust_mps = np.zeros(3, dtype=np.float64)
        self._impulse_tau_s = float(correlation_time_s)

    def reset(
        self,
        *,
        seed: int | None = None,
        mean_wind_world_mps: tuple[float, float, float] | np.ndarray | None = None,
        turbulence_intensity: float | None = None,
    ) -> None:
        """Reset turbulence state and optionally update parameters / RNG seed."""
        if mean_wind_world_mps is not None:
            mean = np.asarray(mean_wind_world_mps, dtype=np.float64)
            if mean.shape != (3,) or not np.isfinite(mean).all():
                raise ValueError("mean_wind_world_mps must be a finite 3-vector")
            self.mean_wind_world_mps = mean.copy()
        if turbulence_intensity is not None:
            if turbulence_intensity < 0.0 or not math.isfinite(turbulence_intensity):
                raise ValueError("turbulence_intensity must be nonnegative and finite")
            self.turbulence_intensity = float(turbulence_intensity)
        self._rng = np.random.default_rng(seed)
        self._gust_mps = np.zeros(3, dtype=np.float64)
        self._impulse_gust_mps = np.zeros(3, dtype=np.float64)
        self._impulse_tau_s = self.correlation_time_s

    def inject_gust(
        self,
        gust_world_mps: tuple[float, float, float] | np.ndarray,
        *,
        decay_time_s: float | None = None,
    ) -> np.ndarray:
        """Inject an instantaneous 3D wind gust impulse (world frame) that decays smoothly."""
        vec = np.asarray(gust_world_mps, dtype=np.float64)
        if vec.shape != (3,) or not np.isfinite(vec).all():
            raise ValueError("gust_world_mps must be a finite 3-vector")
        if decay_time_s is not None:
            tau = float(decay_time_s)
            if not math.isfinite(tau) or tau <= 0.0:
                raise ValueError("decay_time_s must be positive and finite")
            self._impulse_tau_s = tau
        self._impulse_gust_mps = self._impulse_gust_mps + vec
        return self._impulse_gust_mps.copy()

    def step(self, dt_s: float) -> np.ndarray:
        """Advance the 3D Ornstein-Uhlenbeck turbulence and gust impulse state by ``dt_s``."""
        if dt_s <= 0.0:
            return (self._gust_mps + self._impulse_gust_mps).copy()
        if self.turbulence_intensity > 0.0:
            phi = math.exp(-dt_s / self.correlation_time_s)
            sigma = self.turbulence_intensity * math.sqrt(max(0.0, 1.0 - phi * phi))
            noise = self._rng.normal(0.0, 1.0, size=3)
            noise[2] *= 0.5
            self._gust_mps = phi * self._gust_mps + sigma * noise
        if np.any(self._impulse_gust_mps):
            decay = math.exp(-dt_s / max(1e-6, self._impulse_tau_s))
            self._impulse_gust_mps = self._impulse_gust_mps * decay
            if float(np.linalg.norm(self._impulse_gust_mps)) < 1e-6:
                self._impulse_gust_mps[:] = 0.0
        return (self._gust_mps + self._impulse_gust_mps).copy()

    def wind_at(self, altitude_m: float) -> np.ndarray:
        """Return instantaneous 3D wind vector (m/s, world frame) at ``altitude_m``."""
        h = max(0.5, float(altitude_m))
        shear = (h / self.reference_altitude_m) ** self.shear_exponent
        shear = min(max(shear, 0.25), 1.80)
        return (
            self.mean_wind_world_mps * shear + self._gust_mps + self._impulse_gust_mps
        )

    @property
    def gust_mps(self) -> np.ndarray:
        return (self._gust_mps + self._impulse_gust_mps).copy()
