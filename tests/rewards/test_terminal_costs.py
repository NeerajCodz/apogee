"""Exercise fuel, action bounds and caller-supplied terminal events."""

import unittest
from dataclasses import replace
from itertools import product

from apogee.rewards import (
    LandingOutcome,
    LandingState,
    RewardConfig,
    RewardTransition,
    compute_reward,
)


class TerminalCostTests(unittest.TestCase):
    def setUp(self):
        state = LandingState((0, 0, 5), (0, 0, 0), 0, (0, 0, 0))
        self.step = RewardTransition(state, state, (-1, 0, 0, 0), 0.05)

    def test_effort_and_observed_fuel_are_independent(self):
        off = compute_reward(self.step)
        self.assertEqual(off.raw["control_effort"], 0)
        self.assertFalse(off.fuel_observed)
        mid = compute_reward(replace(self.step, action=(0, 0, 0, 0)))
        self.assertAlmostEqual(mid.raw["control_effort"], -0.25 * self.step.dt_s)
        for torque in product((-1, 1), repeat=3):
            full = replace(self.step, action=(1, *torque), fuel_consumed_kg=0)
            result = compute_reward(full, RewardConfig(fuel=2))
            self.assertAlmostEqual(result.raw["control_effort"], -4 * self.step.dt_s)
            self.assertTrue(result.fuel_observed)
            self.assertEqual(result.raw["fuel"], 0)
            unmeasured = compute_reward(replace(full, fuel_consumed_kg=None))
            self.assertFalse(unmeasured.fuel_observed)
            self.assertEqual(unmeasured.total, result.total)

    def test_one_event_on_last_transition_only(self):
        for event, amount in [
            (LandingOutcome.SUCCESS, 100),
            (LandingOutcome.CRASH, -100),
            (LandingOutcome.OUT_OF_BOUNDS, -100),
            (LandingOutcome.TIMEOUT, -10),
        ]:
            with self.subTest(event=event):
                final = replace(self.step, dt_s=0.01, outcome=event)
                steps = [self.step, self.step, final]
                total = sum(compute_reward(step).total for step in steps)
                self.assertAlmostEqual(total, amount - 0.01 * 0.11)
