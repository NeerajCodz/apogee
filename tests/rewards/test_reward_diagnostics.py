"""Check isolated components and finite arithmetic at the reward boundary."""

import math
import unittest
from dataclasses import fields, replace

from apogee.rewards import (
    LandingOutcome,
    LandingState,
    RewardConfig,
    RewardTransition,
    compute_reward,
)


class RewardDiagnosticsTests(unittest.TestCase):
    def setUp(self):
        state = LandingState((0, 0, 10), (3, 4, 0), 1, (0, 0, 2))
        self.step = RewardTransition(
            state,
            replace(state, position_m=(0, 0, 8)),
            (1, 1, 1, 1),
            0.05,
            fuel_consumed_kg=0.1,
        )

    def test_each_component_in_isolation_preserves_outcome(self):
        zero = {f.name: 0 for f in fields(RewardConfig)}
        for outcome in LandingOutcome:
            step = replace(self.step, outcome=outcome)
            baseline = compute_reward(step, RewardConfig(**zero))
            self.assertEqual(set(baseline.raw), zero.keys())
            self.assertEqual(baseline.total, 0)
            for key in zero:
                config = RewardConfig(**(zero | {key: 7}))
                result = compute_reward(step, config)
                self.assertEqual(result.outcome, outcome)
                self.assertEqual(result.raw, baseline.raw)
                self.assertEqual(result.weighted, zero | {key: 7 * baseline.raw[key]})
                self.assertEqual(result.total, 7 * baseline.raw[key])
                self.assertEqual(result.total, sum(result.weighted.values()))

    def test_invalid_weights_and_overflow_fail_loudly(self):
        for field in fields(RewardConfig):
            for weight in (-1, math.inf, -math.inf, math.nan):
                with self.assertRaises(ValueError):
                    RewardConfig(**{field.name: weight})
        with self.assertRaisesRegex(ValueError, "non-finite"):
            compute_reward(self.step, RewardConfig(progress=1e308))
