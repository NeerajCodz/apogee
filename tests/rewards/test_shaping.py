"""Deterministic checks of reward signs, weighting and invalid inputs."""

import math
import unittest
from dataclasses import replace

from apogee.rewards import (
    LandingOutcome,
    LandingState,
    RewardConfig,
    RewardTransition,
    compute_reward,
)


class RewardTests(unittest.TestCase):
    def setUp(self):
        self.state = LandingState((0, 0, 10), (0, 0, 0), 0, (0, 0, 0))
        self.transition = RewardTransition(self.state, self.state, (-1, 0, 0, 0), 0.05)

    def test_sum_and_named_components(self):
        result = compute_reward(self.transition)
        self.assertAlmostEqual(result.total, sum(result.weighted.values()))
        self.assertEqual(set(result.raw), set(result.weighted))
        self.assertAlmostEqual(result.raw["time"], -0.05)
        self.assertLess(result.total, 0)  # no positive reward for hovering
        self.assertFalse(result.fuel_observed)

    def test_3d_progress_and_velocity(self):
        before = replace(self.state, position_m=(3, 4, 12))  # distance = 13 m
        after = replace(self.state, position_m=(0, 0, 10), velocity_mps=(3, 4, 0))
        result = compute_reward(
            replace(self.transition, previous=before, current=after, dt_s=1)
        )
        self.assertEqual(result.raw["progress"], 3)
        self.assertEqual(result.raw["speed"], -5)
        worse = compute_reward(replace(self.transition, previous=after, current=before))
        self.assertLess(worse.raw["progress"], 0)

    def test_tilt_spin_and_effort_are_penalties(self):
        state = replace(self.state, tilt_rad=0.5, angular_velocity_radps=(0, 0, 2))
        result = compute_reward(
            replace(self.transition, current=state, action=(1, 1, 0, 0), dt_s=1)
        )
        self.assertEqual(result.raw["tilt"], -0.5)
        self.assertEqual(result.raw["angular_speed"], -2)
        self.assertEqual(result.raw["control_effort"], -2)
        self.assertEqual(compute_reward(self.transition).raw["control_effort"], 0)

    def test_each_terminal_outcome_is_exclusive(self):
        for outcome in LandingOutcome:
            with self.subTest(outcome=outcome):
                result = compute_reward(replace(self.transition, outcome=outcome))
                self.assertEqual(result.outcome, outcome)
                terms = {
                    name: result.raw[name]
                    for name in ("success", "crash", "out_of_bounds", "timeout")
                }
                self.assertEqual(sum(value != 0 for value in terms.values()), 1)
                self.assertEqual(
                    terms[outcome.value], 1 if outcome == LandingOutcome.SUCCESS else -1
                )

    def test_fuel_not_inferred_from_control_effort(self):
        config = RewardConfig(fuel=2)
        with self.assertRaisesRegex(ValueError, "fuel_consumed_kg"):
            compute_reward(self.transition, config)
        result = compute_reward(replace(self.transition, fuel_consumed_kg=0.25), config)
        self.assertTrue(result.fuel_observed)
        self.assertEqual(result.weighted["fuel"], -0.5)
        self.assertEqual(result.raw["control_effort"], 0)

    def test_bad_values_are_rejected(self):
        for action in [(0, 0, 0), (math.nan, 0, 0, 0), (1.1, 0, 0, 0)]:
            with self.subTest(action=action), self.assertRaises(ValueError):
                replace(self.transition, action=action)
        for dt in (0, -1, math.inf):
            with self.subTest(dt=dt), self.assertRaises(ValueError):
                replace(self.transition, dt_s=dt)
        with self.assertRaises(ValueError):
            replace(self.state, tilt_rad=math.pi + 0.01)
        with self.assertRaises(ValueError):
            replace(self.state, velocity_mps=(0, math.nan, 0))
        with self.assertRaises(ValueError):
            replace(self.transition, fuel_consumed_kg=-1)
        with self.assertRaises(ValueError):
            replace(self.transition, outcome="success")
        with self.assertRaises(ValueError):
            RewardConfig(speed=-1)
        with self.assertRaises(ValueError):
            RewardConfig(speed=math.inf)

    def test_zero_weights_disable_component(self):
        config = RewardConfig(
            progress=0,
            speed=0,
            tilt=0,
            angular_speed=0,
            control_effort=0,
            fuel=0,
            time=0,
            success=0,
            crash=0,
            out_of_bounds=0,
            timeout=0,
        )
        self.assertEqual(compute_reward(self.transition, config).total, 0)


if __name__ == "__main__":
    unittest.main()
