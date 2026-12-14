# Simulation and capture

The [Gymnasium environment](../envs/README.md) loads the
[MuJoCo scene](../../../assets/mujoco/README.md), steps physics and
classifies outcomes. Training and evaluation run headlessly.

Use [capture](capture.md) to record a seeded episode for the
[Three.js viewer](../../../apps/viewer/README.md). The `--no-video` option
writes telemetry without a graphics backend. For individual RGB frames,
use the [OSMesa renderer](offscreen.py) in a fresh Python process.
