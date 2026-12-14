# Capture a simulated episode

Run from a checkout with the [locked Python environment](../../../docs/development.md).
For video on Linux install `libosmesa6` and FFmpeg with `libx264` and
`-fps_mode` support. The default operation has no window or GPU requirement.

```sh
env -u DISPLAY .venv/bin/python -m apogee.simulation.capture runs/demo \
    --scenario train --seed 91 --max-seconds 5
```

To write telemetry without configuring a graphics backend or encoder, use
`--no-video` and a different destination. This command needs only the sim extra.
It uses the normal simulator imports. Unset any system GL overrides that select
an unavailable backend.

```sh
.venv/bin/python -m apogee.simulation.capture runs/trace --no-video --max-seconds 0.07
```

For Python use `apogee.simulation.capture.record_episode(output, seed=42,
scenario="debug", max_seconds=30.0, video=True)`. For video start a fresh
process before importing MuJoCo or OpenGL. The recorder selects
`MUJOCO_GL=osmesa` and `PYOPENGL_PLATFORM=osmesa` before those imports.
See [the rendering API](offscreen.py) for rendering individual RGB frames.

## Timing and output

The policy samples the environment's action space with seed + 1. Both this
seed and the reset seed must fit in unsigned 32 bits. The default scenario is
`debug`. Other options are `train` and `evaluation` from the environment.
These are individual random episodes, outside the fixed benchmark. The time
limit must be a positive multiple of 0.01 s, up to 30 s.

- `trajectory.json` follows [telemetry v1](../../../docs/telemetry/v1.md).
  Every frame and pose comes from the same MuJoCo state. The first sample is
  the reset at time zero. Each action starts at its sample. The final sample
  records the actual terminal or truncated state, with a null action.
- `episode.mp4` contains 320 × 240 H.264 video with a fixed camera. Each
  sample has one corresponding frame. Normally they are 0.05 s apart
  (20 fps). Variable frame timestamps on the 100 Hz physics clock preserve
  shorter final intervals. The terminal image is displayed for another
  0.01 s, so use telemetry time for episode duration. The pad camera may
  lose sight of a departing vehicle.
- `manifest.json` contains capture settings, seeds, outcome, actual duration,
  sample count and file names relative to the output folder. The video field
  is null for a telemetry-only recording. The CLI also prints this JSON.

Choose a **new** directory on a local filesystem that supports hard links.
The recorder rejects an existing directory and writes the manifest last.
Ignore incomplete captures without that file. Video stages frame data in
the destination for FFmpeg, using at most about 133 MiB for frames at the
30 s limit. The renderer and environment close before encoding. A missing
backend, encoder error or 120 s encoding timeout fails the command. Preserve
the source revision and locked software with your captures. Exact pixels
and video bytes can vary across platforms.

## Verification

The real graphics checks require OSMesa, FFmpeg and ffprobe. The default
suite exercises trajectory replay, early termination and encoder errors
without the optional system libraries.

```sh
env -u DISPLAY APOGEE_TEST_OSMESA=1 .venv/bin/python -m pytest -q \
    tests/simulation/test_offscreen.py tests/simulation/test_capture.py
```
