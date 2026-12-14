"""APOGEE's held-out v1 grid. Run as a module to print its JSON manifest."""

import json
from dataclasses import asdict, dataclass
from itertools import product

SUITE_ID = "apogee-grid-v1"


@dataclass(frozen=True)
class Scenario:
    """One fixed upright start with zero spin and horizontal velocity."""

    reset_seed: int
    position_m: tuple[float, float, float]
    vz_m_s: float

    @property
    def episode_id(self):
        return f"eval-{self.reset_seed}"

    @property
    def band(self):
        x, y, _ = self.position_m
        return ("center", "edge", "corner")[bool(x) + bool(y)]


# Keep the order and IDs in docs/reward-ablations.md. No RNG is consumed.
_XY = (-1.0, 0.0, 1.0)
SUITE = tuple(
    Scenario(9000 + i, (x, y, z), vz)
    for i, (x, y, z, vz) in enumerate(product(_XY, _XY, (2.5, 4.5), (-1.0, 0.0)))
)
HELD_OUT_SEEDS = frozenset(case.reset_seed for case in SUITE)


def manifest() -> dict:
    """Return a fresh machine-readable manifest without changing any RNG state."""
    return {
        "suite_id": SUITE_ID,
        "split": "held_out",
        "quaternion_wxyz": [1, 0, 0, 0],
        "angular_velocity_rad_s": [0, 0, 0],
        "horizontal_velocity_m_s": [0, 0],
        "scenarios": [
            {"id": case.episode_id, "band": case.band, **asdict(case)} for case in SUITE
        ],
    }


if __name__ == "__main__":
    print(json.dumps(manifest(), indent=2, allow_nan=False))
