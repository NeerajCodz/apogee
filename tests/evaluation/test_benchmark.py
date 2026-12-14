"""The same held-out starts serve every policy, without borrowing training RNGs."""

import json
import random
from dataclasses import asdict

import numpy as np
import pytest
import torch

from apogee.configuration import default_config, resolve_config
from apogee.evaluation.benchmark import evaluate, main


@pytest.mark.parametrize("episodes", [0, -1, 37, 1.5, True])
def test_invalid_count(episodes):
    with pytest.raises(ValueError, match="episodes"):
        evaluate(episodes=episodes)


def test_bad_checkpoint_and_mismatched_options(tmp_path):
    with pytest.raises(ValueError, match="checkpoint"):
        evaluate("checkpoint", run_dir=tmp_path)
    with pytest.raises(ValueError, match="checkpoint"):
        evaluate("checkpoint", run_dir=tmp_path, config=default_config())
    with pytest.raises(ValueError, match="--run-dir"):
        evaluate("random", run_dir=tmp_path)


def test_complete_suite_and_controller_share_ordered_starts():
    config = resolve_config(asdict(default_config()), {"task.max_episode_steps": 1})
    random = evaluate(config=config)
    pid = evaluate("controller", config=config)
    assert random["complete_suite"] and pid["complete_suite"]
    assert (
        random["success"]
        == pid["success"]
        == {f"eval-{i}": False for i in range(9000, 9036)}
    )
    assert random["summary"]["counts"]["timeout"] == 36
    assert random["summary"]["contacts"] == 0
    assert pid["summary"]["rates"]["timeout"] == 1
    assert pid["policy"]["training_seed"] is None
    assert pid["policy"]["dt_s"] == 0.05
    for i, (r, c) in enumerate(zip(random["episodes"], pid["episodes"], strict=True)):
        assert r["reset_seed"] == c["reset_seed"] == 9000 + i
        assert r["action_seed"] == 90000 + i
        assert c["action_seed"] is None
        assert r["truncated"] and not r["terminated"]
        assert c["steps"] == 1
        assert c["duration_s"] == pytest.approx(0.05)


def test_cli_reproducible_json_and_no_overwrite(tmp_path, capsys):
    path = tmp_path / "results.json"
    main(["--episodes", "2", "--output", str(path)])
    first = json.loads(path.read_text())
    main(["--episodes", "2"])
    second = json.loads(capsys.readouterr().out)
    for report in (first, second):
        assert report.pop("rollout_wall_time_s") >= 0
        assert report["schema_version"] == 1
        assert report["suite_id"] == "apogee-grid-v1"
        assert not report["complete_suite"]
        assert len(report["episodes"]) == sum(report["summary"]["counts"].values()) == 2
        assert report["summary"]["contacts"] == 2
        assert report["config"]["simulation"]["physics_dt_s"] == 0.01
    assert first == second
    with pytest.raises(SystemExit) as failure:
        main(["--episodes", "1", "--output", str(path)])
    assert failure.value.code == 2
    assert json.loads(path.read_text())["episodes"] == first["episodes"]


def test_checkpoint_records_policy_identity_and_independent_seeds(tmp_path):
    from apogee.training.train import train

    config = resolve_config(
        asdict(default_config()),
        {
            "training.total_timesteps": 8,
            "training.seed": 21,
            "task.max_episode_steps": 2,
        },
    )
    run = train(config, output=tmp_path)
    manifest = json.loads((run / "manifest.json").read_text())
    py_state, np_state, torch_state = (
        random.getstate(),
        np.random.get_state(),
        torch.get_rng_state(),
    )
    report = evaluate("checkpoint", run_dir=run, episodes=1)
    assert random.getstate() == py_state
    np.testing.assert_equal(np.random.get_state(), np_state)
    assert torch.equal(torch.get_rng_state(), torch_state)
    assert report["config"] == asdict(config)
    assert report["policy"] == {
        "name": "ppo",
        "training_seed": 21,
        "steps": 8,
        "sha256": manifest["checkpoint"]["sha256"],
    }
    assert report["episodes"][0]["reset_seed"] == 9000
    assert report["episodes"][0]["action_seed"] is None
    assert report["episodes"][0]["steps"] == 2
    assert report["success"] == {"eval-9000": False}
