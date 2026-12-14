"""Fast regression checks for the full-budget reward study protocol."""

import json
from dataclasses import asdict

import gymnasium as gym
import numpy as np
import pytest
import torch

from apogee.training import ablation as study
from apogee.training.study_results import analyze, compact


def test_planned_matrix_and_matched_starts():
    assert len(study.SEEDS) == len(set(study.SEEDS)) == 8
    assert len(study.SUITE) == len(study.EXCLUDED) == 36
    assert study.STEPS == (32768, 65536, 98304, 131072)
    expected = np.random.Generator(np.random.PCG64(11)).uniform(
        (-1.5, -1.5, 2.5, -1), (1.5, 1.5, 4.5, 0), size=(3, 4)
    )
    for arm, terms in study.ARMS.items():
        config = study.settings(arm, 11)
        nonzero = {key: v for key, v in asdict(config.reward).items() if v}
        assert nonzero == {
            "success": 100,
            "crash": 100,
            "out_of_bounds": 100,
            "timeout": 10,
            **terms,
        }
        with gym.make(study.ENV_ID, config=config, bounds=study.BOUNDS) as env:
            starts = study.MatchedStarts(env, 11)
            for row in expected:
                obs, _ = starts.reset()
                np.testing.assert_allclose(obs[[0, 1, 2, 5]], row, rtol=1e-6)


def test_reduced_study_and_integrity(tmp_path, monkeypatch):
    monkeypatch.setattr(study, "STEPS", (8, 16))
    monkeypatch.setattr(
        study, "PPO_SETTINGS", {**study.PPO_SETTINGS, "n_steps": 8, "batch_size": 8}
    )
    monkeypatch.setattr(study, "SEEDS", (11,))
    monkeypatch.setattr(study, "ARMS", {"sparse": {}, "speed": {"speed": 0.05}})
    monkeypatch.setattr(study, "SUITE", study.SUITE[:2])
    threads = torch.get_num_threads()
    try:
        runs = [study._run(tmp_path, arm, 11) for arm in study.ARMS]
    finally:
        torch.set_num_threads(threads)
    assert all("failure" not in r for r in runs)
    study._write(
        tmp_path / "protocol.json",
        {"bounds": study.BOUNDS, "ppo": study.PPO_SETTINGS, "suite": study.manifest()},
    )
    study._write(
        tmp_path / "observations.json",
        {
            "methods": list(study.ARMS),
            "seeds": [11],
            "steps": [8, 16],
            "episodes": [s.episode_id for s in study.SUITE],
            "runs": runs,
        },
    )
    evidence = compact(tmp_path)
    evidence["runs"][0]["checkpoints"][-1]["outcomes"] = ["crashed", "timeout"]
    evidence["runs"][1]["checkpoints"][-1]["outcomes"] = ["landed", "crashed"]
    assert analyze(evidence)["paired_percentage_points"]["speed"]["mean"] == 50
    evidence["runs"][0]["config"]["training"]["seed"] = 123
    with pytest.raises(ValueError, match="configuration"):
        analyze(evidence)
    evidence["runs"][0]["config"]["training"]["seed"] = 11
    evidence["runs"].pop()
    with pytest.raises(ValueError, match="incomplete"):
        analyze(evidence)
    raw = tmp_path / "speed-11/8.json"
    original = raw.read_bytes()
    data = json.loads(original)
    first = data["episodes"][0]
    first["outcome"] = "landed" if first["outcome"] != "landed" else "crashed"
    raw.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="mismatch"):
        compact(tmp_path)
    raw.write_bytes(original)
    (tmp_path / "speed-11/8.zip").write_bytes(b"broken")
    with pytest.raises(ValueError, match="mismatch"):
        compact(tmp_path)
