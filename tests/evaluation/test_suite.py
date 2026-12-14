"""Hold-out contract and reward-independent measurements on known states."""

import json
import math
from collections import Counter
from itertools import product

import numpy as np
import pytest

from apogee.evaluation.metrics import effort, episode_metrics, state_metrics, summarize
from apogee.evaluation.scenarios import HELD_OUT_SEEDS, SUITE, SUITE_ID, manifest


def test_manifest_matches_preregistered_grid_and_excludes_training_seeds():
    payload = json.loads(json.dumps(manifest(), allow_nan=False))
    assert payload["suite_id"] == SUITE_ID == "apogee-grid-v1"
    assert payload["split"] == "held_out"
    assert payload["quaternion_wxyz"] == [1, 0, 0, 0]
    assert payload["angular_velocity_rad_s"] == [0, 0, 0]
    assert payload["horizontal_velocity_m_s"] == [0, 0]
    assert HELD_OUT_SEEDS == set(range(9000, 9036))
    assert HELD_OUT_SEEDS.isdisjoint({11, 23, 37, 53, 71, 89, 107, 131, 42})
    rows = payload["scenarios"]
    assert len(rows) == len(SUITE) == 36
    for i, start in enumerate(product((-1, 0, 1), (-1, 0, 1), (2.5, 4.5), (-1, 0))):
        assert (*rows[i]["position_m"], rows[i]["vz_m_s"]) == start
        assert rows[i]["id"] == f"eval-{9000 + i}"
        assert rows[i]["reset_seed"] == 9000 + i
    assert Counter(r["band"] for r in rows) == {"center": 4, "edge": 16, "corner": 16}
    payload["scenarios"].clear()
    assert len(manifest()["scenarios"]) == 36


REST = (0, 0, 1.2, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0)


def record(outcome, obs, contact=None):
    return episode_metrics(
        outcome=outcome,
        duration_s=1.0,
        effort_s=0.25,
        terminal=obs,
        first_contact=None
        if contact is None
        else {"observation": contact, "time": 0.75},
    )


def test_touchdown_is_not_terminal_state_and_missing_contact_is_explicit():
    safe = record("landed", REST, (*REST[:5], -0.2, *REST[6:]))
    hard = record("crashed", REST, (*REST[:3], 0, 3, -4, *REST[6:]))
    off_pad = record("crashed", REST, (3, 4, *REST[2:]))
    timeout = record("timeout", REST)
    assert safe["terminal"]["speed_m_s"] == 0
    assert safe["first_contact"]["time_s"] == 0.75
    assert safe["first_contact"]["speed_m_s"] == 0.2
    assert hard["first_contact"]["velocity_m_s"] == [0, 3, -4]
    assert hard["first_contact"]["speed_m_s"] == 5
    assert off_pad["first_contact"]["offset_m"] == 5
    assert timeout["first_contact"] is None
    assert summarize([timeout])["first_contact_mean"]["speed_m_s"] is None
    assert summarize([timeout])["success_sd_across_starts"] is None

    report = summarize([safe, hard, off_pad, timeout])
    assert report["rates"] == {
        "landed": 0.25,
        "crashed": 0.5,
        "out_of_bounds": 0,
        "timeout": 0.25,
    }
    assert report["contacts"] == 3
    assert report["first_contact_mean"]["speed_m_s"] == pytest.approx(5.2 / 3)
    assert report["effort_s_mean"] == 0.25
    assert report["success_sd_across_starts"] == 0.5


def test_tilt_spin_and_elapsed_command_effort():
    side = state_metrics((*REST[:6], 2**-0.5, 0, 2**-0.5, 0, 1, 2, -2))
    assert side["tilt_rad"] == pytest.approx(math.pi / 2)
    assert side["spin_rad_s"] == 3
    assert effort([-1, 0, 0, 0], 0.05) == 0
    assert effort([1, -1, 1, 1], 0.01) == 0.04


def test_reject_malformed_metrics():
    with pytest.raises(ValueError):
        summarize([])
    with pytest.raises(ValueError):
        record("other", REST)
    with pytest.raises(ValueError):
        state_metrics([0] * 13)
    with pytest.raises(ValueError):
        state_metrics([math.nan, *REST[1:]])
    with pytest.raises(ValueError):
        effort([2, 0, 0, 0], 1)
    with pytest.raises(ValueError):
        effort([0, 0, 0, 0], 0)
    with pytest.raises(ValueError):
        state_metrics([1e100, *REST[1:]])
    with pytest.raises(ValueError):
        effort("0000", 0.1)


def test_scalar_validation_and_json_conversion():
    with pytest.raises(TypeError):
        effort([-1, 0, 0, 0], True)
    fields = {
        "terminal": REST,
        "duration_s": np.float32(1),
        "effort_s": np.float32(0),
        "outcome": "landed",
        "first_contact": {"observation": REST, "time": np.float32(0.75)},
    }
    json.dumps(episode_metrics(**fields), allow_nan=False)
    for name in ("duration_s", "effort_s"):
        with pytest.raises(TypeError):
            episode_metrics(**{**fields, name: True})
