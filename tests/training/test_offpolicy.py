"""The same CPU, artifact and fixed evaluation interfaces for SAC and TD3."""

import json
from dataclasses import asdict

import pytest

from apogee.configuration import default_config, resolve_config
from apogee.evaluation.benchmark import evaluate
from apogee.evaluation.scenarios import SUITE
from apogee.training.checkpoint import load_checkpoint
from apogee.training.train import train


@pytest.mark.parametrize("algorithm", ["sac", "td3"])
def test_replay_smoke(tmp_path, algorithm):
    raw = asdict(default_config())
    raw["training"].update(algorithm=algorithm, total_timesteps=20)
    raw["task"]["max_episode_steps"] = 3
    config = resolve_config(raw)
    run = train(config, output=tmp_path, eval_every=7)
    model, recovered = load_checkpoint(run)
    assert config == recovered and model.num_timesteps == 20
    assert model.device.type == "cpu"
    manifest = json.loads((run / "manifest.json").read_text())
    settings = manifest["settings"]
    assert settings["buffer_size"] == model.buffer_size == 50_000
    assert manifest["last_validation"]["updated_through"] == 20
    if algorithm == "td3":
        assert settings["action_noise"]["sigma"] == 0.1
        assert model.action_noise is not None
    else:
        assert settings["ent_coef"] == "auto"
        assert model.action_noise is None
    events = [
        json.loads(row) for row in (run / "metrics.jsonl").read_text().splitlines()
    ]
    updates = [e for e in events if e["event"] == "optimizer"]
    assert [e["step"] for e in updates] == [17, 18, 19, 20]
    assert "train/critic_loss" in updates[-1] and "train/actor_loss" in updates[-1]
    report = evaluate("checkpoint", run_dir=run)
    assert [row["id"] for row in report["episodes"]] == [
        case.episode_id for case in SUITE
    ]
    assert report["policy"]["training_seed"] == config.training.seed
    assert report["summary"]["rates"]["timeout"] == 1


@pytest.mark.parametrize("algorithm", ["sac", "td3"])
def test_budget_must_allow_updates(tmp_path, algorithm):
    config = resolve_config(
        asdict(default_config()),
        {
            "training.algorithm": algorithm,
            "training.total_timesteps": 17,
        },
    )
    with pytest.raises(ValueError, match="18 steps"):
        train(config, output=tmp_path)
    assert not list(tmp_path.iterdir())
