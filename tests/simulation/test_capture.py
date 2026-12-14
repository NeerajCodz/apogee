"""Exercise the capture CLI with real simulation and optional software video."""

import json
import os
import subprocess
import sys
from contextlib import nullcontext

import numpy as np
import pytest

from apogee.simulation import capture
from apogee.telemetry import parse_recording


def read_trajectory(folder):
    value = json.loads((folder / "trajectory.json").read_text())
    return parse_recording(value)["samples"]


def test_simulator_clock_and_next_action(tmp_path, monkeypatch):
    from apogee.envs import RocketLandingEnv

    def unexpected():
        pytest.fail("graphics initialized during telemetry-only capture")

    monkeypatch.setattr(capture, "load_osmesa", unexpected)
    session = tmp_path / "session"
    metadata = capture.record_episode(session, seed=77, max_seconds=0.07, video=False)
    assert metadata == json.loads((session / "manifest.json").read_text())
    assert metadata["environment_seed"] == 77 and metadata["action_seed"] == 78
    assert metadata["video"] is None and not (session / "episode.mp4").exists()
    assert metadata["control_dt_s"] == 0.05
    samples = read_trajectory(session)
    assert [s["time_s"] for s in samples] == pytest.approx([0, 0.05, 0.07])
    assert samples[-1]["action"] is None
    assert samples[-1]["outcome"] == metadata["outcome"] == "timeout"
    # The action belongs to the interval starting at this sample.
    with RocketLandingEnv(max_seconds=0.07) as env:
        env.reset(seed=77, options={"scenario": "debug"})
        for sample in samples:
            np.testing.assert_allclose(
                sample["rocket"]["position_m"], env.data.qpos[:3]
            )
            np.testing.assert_allclose(
                sample["rocket"]["orientation_wxyz"], env.data.qpos[3:7]
            )
            if sample["action"] is not None:
                env.step(sample["action"])


def test_repeatable_early_termination_and_existing_directory(tmp_path):
    first, second = tmp_path / "a", tmp_path / "b"
    for path in (first, second):
        report = capture.record_episode(path, video=False, scenario="train", seed=91)
        assert report["duration_s"] < report["max_seconds"]
        assert report["sample_count"] == len(read_trajectory(path))
    with pytest.raises(FileExistsError):
        capture.record_episode(first, seed=11, video=False)
    assert read_trajectory(first) == read_trajectory(second)


@pytest.mark.parametrize(
    "options",
    [
        {"seed": -1},
        {"seed": 2**32 - 1},
        {"seed": True},
        {"max_seconds": float("nan")},
        {"max_seconds": 0.015},
        {"max_seconds": 31},
        {"scenario": "unknown"},
    ],
)
def test_invalid_capture_options(tmp_path, options):
    target = tmp_path / "reject"
    with pytest.raises(ValueError):
        capture.record_episode(target, video=False, **options)
    assert not target.exists()


def test_missing_ffmpeg(tmp_path, monkeypatch):
    monkeypatch.setattr(capture.shutil, "which", lambda _: None)
    with pytest.raises(RuntimeError, match="--no-video"):
        capture.record_episode(tmp_path / "missing")


@pytest.mark.parametrize("failure", ["timeout", "failed", "empty"])
def test_failed_encoder_cleans_up(tmp_path, monkeypatch, failure):
    target = tmp_path / "failed"

    def run(args, **kwargs):
        assert kwargs["check"] and kwargs["timeout"] > 0
        if failure == "timeout":
            raise subprocess.TimeoutExpired(args, 120)
        if failure == "failed":
            raise subprocess.CalledProcessError(1, args, stderr="failed")
        (kwargs["cwd"] / "episode.mp4").touch()

    monkeypatch.setattr(capture.shutil, "which", lambda name: name)
    monkeypatch.setattr(capture.subprocess, "run", run)
    monkeypatch.setattr(capture, "load_osmesa", lambda: None)
    monkeypatch.setattr(
        capture, "rgb_frames", lambda *a, **kw: nullcontext(lambda _: np.zeros(3))
    )
    with pytest.raises(RuntimeError, match="FFmpeg"):
        capture.record_episode(target, max_seconds=0.01)
    assert not target.exists()


@pytest.mark.skipif(
    os.getenv("APOGEE_TEST_OSMESA") != "1", reason="opt-in OSMesa and FFmpeg"
)
def test_encoded_frame_timestamps(tmp_path):
    target = tmp_path / "video"
    env = os.environ.copy()
    env.pop("DISPLAY", None)
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "apogee.simulation.capture",
            str(target),
            "--max-seconds",
            "0.07",
        ],
        check=False,
        env=env,
        text=True,
        capture_output=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stderr
    video = json.loads(result.stdout)["video"]
    assert video["nominal_fps"] == 20
    assert {p.name for p in target.iterdir()} == {
        "episode.mp4",
        "trajectory.json",
        "manifest.json",
    }
    probe = json.loads(
        subprocess.check_output(
            [
                "ffprobe",
                "-v",
                "error",
                "-of",
                "json",
                "-show_entries",
                "stream=width,height:frame=pts_time",
                str(target / video["path"]),
            ],
            timeout=15,
        )
    )
    assert probe["streams"][0]["width"] == video["width_px"] == 320
    assert probe["streams"][0]["height"] == video["height_px"] == 240
    timestamps = [float(frame["pts_time"]) for frame in probe["frames"]]
    assert len(timestamps) == video["frame_count"] == 3
    assert timestamps == pytest.approx([s["time_s"] for s in read_trajectory(target)])
