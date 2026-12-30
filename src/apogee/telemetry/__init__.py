"""Transport-independent telemetry validation and coordinate conversions."""

from .v1 import (
    TelemetryError,
    parse_recording,
    world_to_viewer_quaternion,
    world_to_viewer_vector,
)
from .v2 import (
    PHYSICS_V2_KEYS,
    build_recording_v2,
    build_sample_v2,
    parse_recording_v2,
)

__all__ = [
    "PHYSICS_V2_KEYS",
    "TelemetryError",
    "build_recording_v2",
    "build_sample_v2",
    "parse_recording",
    "parse_recording_v2",
    "world_to_viewer_quaternion",
    "world_to_viewer_vector",
]
