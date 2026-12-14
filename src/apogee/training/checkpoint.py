"""Persist and reload trusted local training runs for CPU inference."""

import hashlib
import json
import platform
import subprocess
from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path

import stable_baselines3 as sb3

from apogee.configuration import load_config

ENV_ID = "Apogee/RocketLanding-v0"
PACKAGES = ("stable-baselines3", "torch", "gymnasium", "mujoco", "numpy", "tensorboard")


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def provenance():
    # A caller may be training from outside the checkout or from a wheel.
    root = Path(__file__).resolve().parents[3]
    revision = dirty = None
    if (root / ".git").exists():

        def git(*args):
            return subprocess.check_output(
                ["git", *args],
                cwd=root,
                text=True,
                stderr=subprocess.DEVNULL,
                timeout=5,
            ).strip()

        try:
            revision = git("rev-parse", "HEAD")
            dirty = bool(git("status", "--porcelain"))
        except (OSError, subprocess.SubprocessError):
            pass
    lock = root / "uv.lock"
    return {
        "revision": revision,
        "dirty": dirty,
        "lock_sha256": digest(lock) if lock.exists() else None,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "packages": {name: version(name) for name in PACKAGES},
    }


def write_manifest(run, data):
    temporary = run / "manifest.tmp"
    temporary.write_text(
        json.dumps(data, allow_nan=False, indent=2) + "\n", encoding="utf8"
    )
    temporary.replace(run / "manifest.json")


def save_checkpoint(run, model, manifest):
    archive = run / "final.zip"
    # Publish the completion marker only after closing the archive.
    with archive.open("xb") as stream:
        model.save(stream)
    manifest["checkpoint"] = {
        "file": archive.name,
        "sha256": digest(archive),
        "steps": model.num_timesteps,
    }
    write_manifest(run, manifest)


def load_checkpoint(run_dir):
    """Load a trusted local SB3 checkpoint. Hashes detect corruption, not authorship."""
    run = Path(run_dir)
    archive = run / "final.zip"
    settings = run / "config.json"
    try:
        manifest = json.loads((run / "manifest.json").read_text(encoding="utf8"))
        entry = manifest["checkpoint"]
        config = load_config(settings)
        training = config.training
        if (
            manifest["schema_version"] != 1
            or manifest["environment"] != ENV_ID
            or manifest["training"] != asdict(training)
            or manifest["control_steps"] != training.total_timesteps
            or manifest["packages"]["stable-baselines3"] != sb3.__version__
            or manifest["config_sha256"] != digest(settings)
            or entry["file"] != archive.name
            or entry["sha256"] != digest(archive)
            or entry["steps"] != training.total_timesteps
        ):
            raise ValueError("incompatible version, training budget or file digest")
        cls = {"ppo": sb3.PPO, "sac": sb3.SAC, "td3": sb3.TD3}[training.algorithm]
        model = cls.load(archive, device="cpu")
        if (
            model.observation_space.shape != (13,)
            or model.action_space.shape != (4,)
            or model.num_timesteps != entry["steps"]
            or model.seed != training.seed
        ):
            raise ValueError("incompatible policy")
    except Exception as exc:
        # SB3 can raise multiple third-party exceptions for unreadable archives.
        raise ValueError(f"cannot load checkpoint from {run}: {exc}") from exc
    return model, config
