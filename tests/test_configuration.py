import copy
import json
import math
import sys
from dataclasses import asdict, replace
from pathlib import Path

import pytest

from apogee.configuration import (
    ConfigError,
    default_config,
    load_config,
    resolve_config,
    save_config,
)


def test_committed_example_matches_defaults():
    root = Path(__file__).resolve().parents[1]
    assert load_config(root / "configs" / "default.json") == default_config()


def test_defaults_round_trip_and_resolved_override(tmp_path):
    base = asdict(default_config())
    original = copy.deepcopy(base)
    resolved = resolve_config(
        base, {"training.seed": 77, "simulation.control_substeps": 10}
    )
    assert resolved.training.seed == 77
    assert resolved.simulation.control_substeps == 10
    assert base == original
    path = tmp_path / "resolved.json"
    save_config(resolved, path)
    assert load_config(path) == resolved
    assert json.loads(path.read_text())["training"]["seed"] == 77


@pytest.mark.parametrize(
    "key,value",
    [
        ("simulation.physics_dt_s", 0),
        ("simulation.physics_dt_s", math.inf),
        ("simulation.physics_dt_s", True),
        ("simulation.control_substeps", 1.5),
        ("simulation.control_substeps", False),
        ("task.landing_radius_m", -1),
        ("task.max_landing_tilt_rad", math.pi + 1),
        ("task.max_vertical_speed_m_s", -0.1),
        ("task.stable_contact_s", 0),
        ("training.seed", -1),
        ("training.total_timesteps", 0),
        ("training.algorithm", "unknown"),
        ("training.device", "cuda"),
        ("reward.progress", math.nan),
        ("reward.crash", -1),
    ],
)
def test_reject_invalid_override(key, value):
    with pytest.raises(ConfigError):
        resolve_config(asdict(default_config()), {key: value})


def test_reject_unknown_missing_and_incomplete_input():
    data = asdict(default_config())
    data["simulation"]["typo"] = 1
    with pytest.raises(ConfigError, match="unknown"):
        resolve_config(data)
    del data["simulation"]["typo"]
    del data["simulation"]["physics_dt_s"]
    with pytest.raises(ConfigError, match="missing"):
        resolve_config(data, {"simulation.physics_dt_s": 0.01})
    with pytest.raises(ConfigError, match="unknown override"):
        resolve_config(asdict(default_config()), {"training.typo": 1})


def test_reject_invalid_schema_and_bad_json(tmp_path):
    data = asdict(default_config())
    data["schema_version"] = True
    with pytest.raises(ConfigError, match="schema_version"):
        resolve_config(data)
    bad = tmp_path / "bad.json"
    bad.write_text("{")
    with pytest.raises(ConfigError, match="cannot load"):
        load_config(bad)


def test_reward_config_interoperability():
    shaping = pytest.importorskip("apogee.rewards.shaping")
    assert (
        shaping.RewardConfig(**asdict(default_config().reward))
        == shaping.RewardConfig()
    )


@pytest.mark.parametrize(
    ("valid", "duplicate"),
    [
        ('"schema_version": 1', '"schema_version": 2, "schema_version": 1'),
        ('"device": "cpu"', '"device": "cuda", "device": "cpu"'),
    ],
)
def test_duplicate_fields_are_never_silently_ignored(tmp_path, valid, duplicate):
    path = tmp_path / "ambiguous.json"
    path.write_text(json.dumps(asdict(default_config())).replace(valid, duplicate))
    with pytest.raises(ConfigError, match="duplicate field"):
        load_config(path)


@pytest.mark.parametrize(
    "overrides",
    [
        {"simulation.physics_dt_s": 1e308},
        {"simulation.control_substeps": 10**500},
    ],
)
def test_control_interval_must_be_finite(overrides):
    with pytest.raises(ConfigError, match="control interval"):
        resolve_config(asdict(default_config()), overrides)


def test_training_seed_uses_sb3_range():
    base = asdict(default_config())
    assert resolve_config(base, {"training.seed": 2**32 - 1}).training.seed == 2**32 - 1
    with pytest.raises(ConfigError, match="training.seed"):
        resolve_config(base, {"training.seed": 2**32})


@pytest.mark.parametrize("key", ["training.device", "training.algorithm"])
def test_non_string_is_rejected_before_comparison(key):
    class NonString:
        def __eq__(self, other):
            raise AssertionError("unexpected comparison")

    with pytest.raises(ConfigError, match=key):
        resolve_config(asdict(default_config()), {key: NonString()})


@pytest.mark.parametrize("key", ["training.total_timesteps", "task.max_episode_steps"])
def test_override_must_fit_json_integer_limit(key):
    limit = sys.get_int_max_str_digits()
    if not limit:
        pytest.skip("Python integer digit limit disabled")
    with pytest.raises(ConfigError, match=key):
        resolve_config(asdict(default_config()), {key: 10**limit})


def test_save_rejects_lossy_handwritten_config(tmp_path):
    base = default_config()
    config = replace(base, reward=replace(base.reward, progress=2**53 + 1))
    path = tmp_path / "config.json"
    with pytest.raises(ConfigError, match="precision"):
        save_config(config, path)
    assert not path.exists()
