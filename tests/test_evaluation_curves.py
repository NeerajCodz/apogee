"""Synthetic checks only. No learned policy or simulator is required."""

import json
import math
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from apogee.evaluation.curves import summarize


def run(seed, *pairs):
    return {
        "method": "A",
        "seed": seed,
        "checkpoints": [
            {"step": (i + 1) * 10, "success": {"left": x, "right": y}}
            for i, (x, y) in enumerate(pairs)
        ],
    }


def example():
    return {
        "methods": ["A", "B"],
        "seeds": [1, 2],
        "steps": [10, 20],
        "episodes": ["left", "right"],
        "runs": [
            run(1, (False, False), (True, False)),
            dict(run(2, (True, False)), failure="interrupted"),
            dict(run(1), method="B"),
        ],
    }


class CurveTests(unittest.TestCase):
    def test_seed_statistics_and_failure(self):
        methods = summarize(example())["methods"]
        a = methods["A"]
        first, second = a["curve"]
        self.assertEqual(first["step"], 10)
        self.assertEqual(first["seeds_observed"], 2)
        self.assertEqual(first["observed_mean"], 0.25)
        self.assertEqual(first["samples"][1]["episode_sd"], 0.5)
        self.assertAlmostEqual(first["between_seed_sd"], math.sqrt(0.125))
        self.assertEqual(first["hoeffding_95"], [0, 1])
        self.assertEqual(first["planned_mean_bounds"], [0.25, 0.25])
        self.assertEqual(a["runs"][1]["status"], "failed")
        self.assertEqual(a["runs"][1]["failure"], "interrupted")
        self.assertEqual(a["runs"][1]["missing_steps"], [20])
        self.assertEqual(second["observed_mean"], 0.5)
        self.assertEqual(second["planned_mean_bounds"], [0.25, 0.75])
        self.assertIsNone(second["between_seed_sd"])
        self.assertIsNone(second["hoeffding_95"])

        b = methods["B"]
        self.assertEqual(b["runs"][0]["status"], "unexecuted")
        self.assertEqual(b["runs"][1]["status"], "missing")
        self.assertEqual(len(b["curve"]), 2)
        self.assertIsNone(b["curve"][0]["observed_mean"])
        self.assertEqual(b["curve"][0]["planned_mean_bounds"], [0, 1])

    def test_interval_is_per_training_seed(self):
        plan = example()
        plan["seeds"] = list(range(50))
        plan["runs"] = [run(s, (True, False)) for s in plan["seeds"]]
        a = summarize(plan)["methods"]["A"]
        self.assertEqual(a["runs"][0]["status"], "partial")
        point = a["curve"][0]
        self.assertEqual(point["between_seed_sd"], 0)
        radius = math.sqrt(math.log(40) / 100)
        self.assertEqual(point["hoeffding_95"], [0.5 - radius, 0.5 + radius])
        plan["runs"].pop()
        self.assertIsNone(summarize(plan)["methods"]["A"]["curve"][0]["hoeffding_95"])

    def test_reject_incomparable_observations(self):
        single = run(1, (True, True))
        for invalid in [
            {"steps": [20, 10]},
            {"episodes": ["left", "left"]},
            {"seeds": []},
            {"seeds": [True]},
            {"runs": [single, single]},
            {"runs": [run(3)]},
            {"runs": [dict(single, failure="")]},
            {"runs": [run(1, (1, True))]},
            {"runs": [run(1, (math.nan, False))]},
            {"episodes": ["left", "wrong"]},
            {"runs": [dict(single, checkpoints=2 * single["checkpoints"])]},
        ]:
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                summarize(example() | invalid)

    def test_cli_and_duplicate_keys(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "plan.json"
            cmd = [sys.executable, "-m", "apogee.evaluation.curves", str(path)]
            path.write_text(json.dumps(example()), encoding="utf-8")
            result = subprocess.run(cmd, capture_output=True, text=True, check=True)
            self.assertEqual(json.loads(result.stdout), summarize(example()))
            path.write_text('{"seeds":[1],"seeds":[2]}', encoding="utf-8")
            result = subprocess.run(cmd, capture_output=True, text=True, check=False)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("duplicate JSON key", result.stderr)
            self.assertFalse(result.stdout)
