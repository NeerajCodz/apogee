"""Real short CPU runs. Landing success is not a smoke test requirement."""

import json
import math
import subprocess
import sys
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pytest
import torch
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

from apogee.configuration import default_config, resolve_config, save_config
from apogee.training import train
from apogee.training.checkpoint import load_checkpoint


def smoke_config():
    return resolve_config(
        asdict(default_config()),
        {
            "training.total_timesteps": 16,
            "task.max_episode_steps": 3,
            "reward.timeout": 11,
        },
    )


def test_cpu_cli_and_reproducible_checkpoint(tmp_path, capsys, monkeypatch):
    settings = tmp_path / "input.json"
    save_config(smoke_config(), settings)
    original_save = train.save_checkpoint
    actions = []

    def capture(run, model, manifest):
        obs = np.arange(13, dtype=np.float32)
        actions.append(model.predict(obs, deterministic=True)[0])
        original_save(run, model, manifest)

    monkeypatch.setattr(train, "save_checkpoint", capture)
    args = [
        "--config",
        str(settings),
        "--output",
        str(tmp_path),
        "--algorithm",
        "ppo",
        "--steps",
        "8",
        "--seed",
        "7",
    ]
    threads = torch.get_num_threads()
    train.main([*args, "--no-metrics"])
    run = Path(capsys.readouterr().out.strip())
    assert not (run / "metrics.jsonl").exists()
    train.main([*args, "--eval-every", "4"])
    second = Path(capsys.readouterr().out.strip())
    assert run != second
    assert threads == torch.get_num_threads()
    assert (run / "config.json").read_bytes() == (second / "config.json").read_bytes()
    np.testing.assert_allclose(actions[0], actions[1], atol=1e-6)
    script = """
import sys, json
import numpy as np
from apogee.training.checkpoint import load_checkpoint
model, config = load_checkpoint(sys.argv[1])
assert config.training.seed == 7 and model.num_timesteps == 8
assert model.device.type == 'cpu'
print(json.dumps(model.predict(np.arange(13, dtype=np.float32), deterministic=True)[0].tolist()))
"""
    output = subprocess.check_output(
        [sys.executable, "-c", script, str(run)], text=True
    )
    np.testing.assert_allclose(json.loads(output), actions[0], atol=1e-6)


def test_metrics_and_tensorboard(tmp_path):
    run = train.train(
        smoke_config(),
        output=tmp_path,
        log_dir=tmp_path / "logs",
        eval_every=6,
        tensorboard=True,
    )
    manifest = json.loads((run / "manifest.json").read_text())
    assert manifest["run_id"] == run.name
    assert manifest["episodes"] == 5
    assert manifest["training"] == asdict(smoke_config().training)
    assert manifest["validation"]["scenario"] == "evaluation"
    assert manifest["last_validation"]["updated_through"] == 16
    assert manifest["packages"]["stable-baselines3"]
    assert "revision" in manifest
    logs = tmp_path / "logs" / run.name
    events = [
        json.loads(line) for line in (logs / "metrics.jsonl").read_text().splitlines()
    ]
    for event in events:
        assert all(math.isfinite(v) for v in event.values() if isinstance(v, float))
        assert event["cpu_s"] >= 0 and event["wall_s"] >= 0
    assert [e["step"] for e in events if e["event"] == "validation"] == [6, 12, 16]
    episodes = [e for e in events if e["event"] == "episode"]
    assert [e["step"] for e in episodes] == [3, 6, 9, 12, 15]
    for i, event in enumerate(episodes, 1):
        assert event["episode"] == i and event["length"] == 3
        assert event["outcome"] == "timeout" and event["weighted/timeout"] == -11
        assert event["reward"] == pytest.approx(
            sum(v for k, v in event.items() if k.startswith("weighted/"))
        )
    board = EventAccumulator(str(logs / "tensorboard")).Reload()
    assert [v.value for v in board.Scalars("episode/timeout")] == [1] * 5
    assert board.Scalars("optimizer/train/loss")[0].step == 16


def test_incomplete_and_corrupt_runs(tmp_path):
    with pytest.raises(ValueError, match="cannot load checkpoint"):
        load_checkpoint(tmp_path)
    run = train.train(smoke_config(), output=tmp_path)
    manifest = run / "manifest.json"
    data = json.loads(manifest.read_text())
    manifest.write_text(json.dumps({**data, "schema_version": 2}))
    with pytest.raises(ValueError, match="incompatible"):
        load_checkpoint(run)
    for field in ("training", "control_steps"):
        manifest.write_text(json.dumps({**data, field: None}))
        with pytest.raises(ValueError, match="incompatible"):
            load_checkpoint(run)
    manifest.write_text(json.dumps(data))
    archive = run / "final.zip"
    archive.write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="digest"):
        load_checkpoint(run)
    archive.unlink()
    with pytest.raises(ValueError, match="final.zip"):
        load_checkpoint(run)


@pytest.mark.parametrize(
    "flag,value",
    [("--steps", "1"), ("--seed", "9000"), ("--seed", "-1"), ("--eval-every", "-1")],
)
def test_invalid_cli(tmp_path, flag, value):
    with pytest.raises(SystemExit) as exc:
        train.main(["--output", str(tmp_path), flag, value])
    assert exc.value.code == 2
    assert not list(tmp_path.iterdir())
