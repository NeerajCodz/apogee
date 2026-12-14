"""CPU/headless integration checks for the random rollout baseline."""

import json
import math
import os
import subprocess
import sys

import pytest

from apogee.evaluation.random_policy import run_random_rollouts


def test_repeated_seeded_cpu_rollouts_have_identical_records():
    kwargs = {"seed": 15, "episodes": 3, "scenario": "debug", "max_seconds": 0.1}
    first = run_random_rollouts(**kwargs)
    second = run_random_rollouts(**kwargs)
    assert first == second
    assert len(first["episodes"]) == 3
    assert [x["environment_seed"] for x in first["episodes"]] == [15, 17, 19]
    assert [x["action_seed"] for x in first["episodes"]] == [16, 18, 20]
    assert sum(first["outcome_counts"].values()) == 3
    for episode in first["episodes"]:
        assert episode["terminated"] != episode["truncated"]
        assert episode["outcome"] in {"landed", "crashed", "out_of_bounds", "timeout"}
        assert episode["steps"] > 0
        assert math.isfinite(episode["return"])
        assert episode["simulation_time_s"] > 0


@pytest.mark.parametrize(
    "kwargs",
    [
        {"seed": -1, "episodes": 1},
        {"seed": True, "episodes": 1},
        {"seed": 0, "episodes": 0},
        {"seed": 2**32 - 1, "episodes": 1},
        {"seed": 1, "episodes": 1, "scenario": "unknown"},
        {"seed": 1, "episodes": 1, "max_seconds": float("nan")},
    ],
)
def test_invalid_input_rejected(kwargs):
    with pytest.raises(ValueError):
        run_random_rollouts(**kwargs)


def test_cli_outputs_json_without_display():
    env = os.environ.copy()
    env.pop("DISPLAY", None)
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "apogee.evaluation.random_policy",
            "--seed",
            "4",
            "--episodes",
            "2",
            "--max-seconds",
            "0.1",
        ],
        check=True,
        text=True,
        capture_output=True,
        env=env,
    )
    data = json.loads(result.stdout)
    assert data["base_seed"] == 4
    assert len(data["episodes"]) == 2
    assert result.stderr == ""
