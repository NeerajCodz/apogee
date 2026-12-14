"""Paired, synthetic 3D transitions in pad-relative SI units."""

import unittest
from dataclasses import replace

from apogee.rewards import (
    LandingOutcome,
    LandingState,
    RewardTransition,
    compute_reward,
)


class TrajectoryTests(unittest.TestCase):
    def test_paired_approaches_and_hover(self):
        start = LandingState((3, 4, 12), (0, 0, 0), 0, (0, 0, 0))
        step = RewardTransition(start, start, (-1, 0, 0, 0), 0.05)
        hover = compute_reward(step)
        self.assertEqual(hover.raw["progress"], 0)
        self.assertLess(hover.total, 0)
        near = replace(start, position_m=(0, 0, 12))
        approach = compute_reward(replace(step, current=near))
        retreat = compute_reward(replace(step, previous=near))
        self.assertAlmostEqual(approach.total - hover.total, 1.0)
        self.assertEqual(approach.raw["progress"], 1)
        self.assertEqual(retreat.raw["progress"], -1)
        self.assertLess(approach.total + retreat.total, 0)
        for change, term, rate in [
            ({"velocity_mps": (3, 4, 12)}, "speed", 13),
            ({"tilt_rad": 0.3}, "tilt", 0.3),
            ({"angular_velocity_radps": (1, 2, 2)}, "angular_speed", 3),
        ]:
            with self.subTest(term=term):
                result = compute_reward(replace(step, current=replace(near, **change)))
                self.assertAlmostEqual(result.raw[term], -rate * step.dt_s)
                self.assertAlmostEqual(
                    result.total - approach.total, result.weighted[term]
                )
                self.assertLess(result.total, approach.total)

    def test_short_terminal_step_scales_only_rate_costs(self):
        start = LandingState((0, 0, 2), (0, 0, -1), 0.1, (0, 0, 1))
        end = replace(start, position_m=(0, 0, 1))
        step = RewardTransition(start, end, (1, 0, 0, 0), 0.05, LandingOutcome.CRASH)
        full = compute_reward(step)
        short = compute_reward(replace(step, dt_s=0.01))
        for term in ("speed", "tilt", "angular_speed", "time", "control_effort"):
            self.assertAlmostEqual(short.weighted[term], full.weighted[term] / 5)
        for term in ("progress", "crash"):
            self.assertEqual(short.weighted[term], full.weighted[term])
