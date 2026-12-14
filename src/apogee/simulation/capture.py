"""Record one seeded random episode to telemetry v1 and optional OSMesa video."""

import argparse
import json
import shutil
import subprocess
from contextlib import closing, nullcontext, suppress
from pathlib import Path
from tempfile import TemporaryDirectory

from apogee.simulation.offscreen import load_osmesa, rgb_frames
from apogee.telemetry import parse_recording

_WIDTH, _HEIGHT = 320, 240


def _encode(folder, samples):
    # Input frame names are generated here. The 100 Hz timebase preserves even
    # the last, possibly shortened, v1 control interval in the MP4 timestamps.
    with (folder / "frames.ffconcat").open("w", encoding="ascii") as stream:
        stream.write("ffconcat version 1.0\n")
        for i, sample in enumerate(samples):
            stream.write(f"file {i}.ppm\noption framerate 100\n")
            if i + 1 < len(samples):
                dt = samples[i + 1]["time_s"] - sample["time_s"]
                stream.write(f"duration {dt:.6f}\n")
    try:
        subprocess.run(
            [
                "ffmpeg",
                "-nostdin",
                "-xerror",
                "-loglevel",
                "error",
                "-n",
                "-f",
                "concat",
                "-safe",
                "0",
                "-i",
                "frames.ffconcat",
                "-fps_mode",
                "vfr",
                "-c:v",
                "libx264",
                "-bf",
                "0",
                "-threads",
                "1",
                "-pix_fmt",
                "yuv420p",
                "-movflags",
                "+faststart",
                "episode.mp4",
            ],
            cwd=folder,
            stderr=subprocess.PIPE,
            text=True,
            check=True,
            timeout=120,
        )
    except subprocess.CalledProcessError as exc:
        raise RuntimeError(f"FFmpeg encoding failed: {exc.stderr.strip()}") from exc
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError("FFmpeg encoding exceeded 120 seconds") from exc
    encoded = folder / "episode.mp4"
    if not encoded.is_file() or not encoded.stat().st_size:
        raise RuntimeError("FFmpeg returned an empty video")


def _rollout(env, folder, seed, scenario, render):
    env.reset(seed=seed, options={"scenario": scenario})
    env.action_space.seed(seed + 1)
    samples = []
    outcome = None
    while True:
        if render is not None:
            pixels = render(env.data)
            with (folder / f"{len(samples)}.ppm").open("xb") as stream:
                stream.write(f"P6\n{_WIDTH} {_HEIGHT}\n255\n".encode("ascii"))
                stream.write(pixels.tobytes())
        action = env.action_space.sample() if outcome is None else None
        samples.append(
            {
                "time_s": float(env.data.time),
                "rocket": {
                    "position_m": env.data.qpos[:3].tolist(),
                    "orientation_wxyz": env.data.qpos[3:7].tolist(),
                },
                "action": None if action is None else action.tolist(),
                "outcome": outcome,
            }
        )
        if action is None:
            break
        _, _, terminated, truncated, info = env.step(action)
        if terminated or truncated:
            outcome = info["outcome"]
            if outcome is None:
                raise RuntimeError("episode ended without an outcome")
    return parse_recording(
        {
            "schema_version": 1,
            "frame": "world_z_up_body_z_thrust_wxyz",
            "units": "SI",
            # v1 fixes the origin at the top centre of the horizontal pad.
            "pad": {"position_m": [0, 0, 0], "orientation_wxyz": [1, 0, 0, 0]},
            "samples": samples,
        }
    )


def record_episode(output, *, seed=42, scenario="debug", max_seconds=30.0, video=True):
    """Write to a new directory. A manifest is the final completion marker."""
    if type(seed) is not int or not 0 <= seed < 2**32 - 1:
        raise ValueError("seed and seed + 1 must fit in unsigned 32-bit integers")
    if type(max_seconds) not in (float, int) or not 0 < max_seconds <= 30:
        raise ValueError("max_seconds must be in (0, 30]")
    if (
        type(video) is not bool
        or type(scenario) is not str
        or scenario not in ("debug", "train", "evaluation")
    ):
        raise ValueError("invalid video flag or scenario")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    try:
        if video:
            if not shutil.which("ffmpeg"):
                raise RuntimeError("Install FFmpeg with libx264 or use --no-video")
            load_osmesa()
        from apogee.envs import RocketLandingEnv

        with TemporaryDirectory(dir=output) as temp:
            folder = Path(temp)
            with closing(RocketLandingEnv(max_seconds=max_seconds)) as env:
                physics_dt = float(env.model.opt.timestep)
                control_dt = physics_dt * env.control_substeps
                frames = (
                    rgb_frames(env.model, width=_WIDTH, height=_HEIGHT)
                    if video
                    else nullcontext()
                )
                with frames as render:
                    recording = _rollout(env, folder, seed, scenario, render)
            samples = recording["samples"]
            if video:
                _encode(folder, samples)
            manifest = {
                "schema_version": 1,
                "environment": "Apogee/RocketLanding-v0",
                "scenario": scenario,
                "policy": "uniform_random_action_space",
                "environment_seed": seed,
                "action_seed": seed + 1,
                "max_seconds": max_seconds,
                "duration_s": samples[-1]["time_s"],
                "outcome": samples[-1]["outcome"],
                "physics_dt_s": physics_dt,
                "control_dt_s": control_dt,
                "sample_count": len(samples),
                "trajectory": "trajectory.json",
                "video": {
                    "path": "episode.mp4",
                    "nominal_fps": 1 / control_dt,
                    "width_px": _WIDTH,
                    "height_px": _HEIGHT,
                    "frame_count": len(samples),
                }
                if video
                else None,
            }
            for name, value in (
                ("trajectory.json", recording),
                ("manifest.json", manifest),
            ):
                (folder / name).write_text(
                    json.dumps(value, indent=2, allow_nan=False) + "\n",
                    encoding="utf-8",
                )
            # Publish only complete files and refuse even a late name collision.
            names = ["trajectory.json", "manifest.json"]
            if video:
                names.insert(0, "episode.mp4")
            for name in names:
                (output / name).hardlink_to(folder / name)
            return manifest
    except BaseException:
        with suppress(OSError):
            output.rmdir()  # Remove only our own empty reservation.
        raise


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="new capture directory")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--scenario", choices=("debug", "train", "evaluation"), default="debug"
    )
    parser.add_argument("--max-seconds", type=float, default=30.0)
    parser.add_argument("--no-video", action="store_true")
    args = parser.parse_args(argv)
    try:
        report = record_episode(
            args.output,
            seed=args.seed,
            scenario=args.scenario,
            max_seconds=args.max_seconds,
            video=not args.no_video,
        )
    except (ValueError, OSError, RuntimeError, ImportError) as exc:
        parser.error(str(exc))
    print(json.dumps(report))


if __name__ == "__main__":
    main()
