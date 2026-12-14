"""Audit a complete reward study or reproduce its summary from compact evidence."""

import argparse
import json
from collections import Counter
from dataclasses import asdict
from itertools import product
from math import isfinite
from pathlib import Path
from statistics import fmean

from apogee.evaluation.curves import summarize
from apogee.evaluation.metrics import OUTCOMES
from apogee.training import ablation as study
from apogee.training.checkpoint import digest


def _read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def compact(folder):
    """Check all episode IDs, outcomes and archive hashes before publication."""
    protocol = _read(folder / "protocol.json")
    protocol.pop("command", None)  # machine-specific paths
    plan = _read(folder / "observations.json")
    expected = {
        (run["method"], run["seed"], point["step"]): point["success"]
        for run in plan["runs"]
        for point in run["checkpoints"]
    }
    runs = []
    for seed, method in product(study.SEEDS, study.ARMS):
        root = folder / f"{method}-{seed}"
        records = []
        for step in study.STEPS:
            raw = _read(root / f"{step}.json")
            success = {row["id"]: row["outcome"] == "landed" for row in raw["episodes"]}
            if (
                expected.get((method, seed, step)) != success
                or raw["sha256"] != digest(root / f"{step}.zip")
                or [row["id"] for row in raw["episodes"]] != plan["episodes"]
            ):
                raise ValueError(f"checkpoint or suite mismatch in {root}, step {step}")
            records.append(
                {
                    "step": step,
                    "sha256": raw["sha256"],
                    "outcomes": [row["outcome"] for row in raw["episodes"]],
                }
            )
        runs.append(
            {
                "method": method,
                "seed": seed,
                "cost": _read(root / "cost.json"),
                "config": _read(root / "config.json"),
                "checkpoints": records,
            }
        )
    data = {"protocol": protocol, "runs": runs}
    if analyze(data)["curves"] != summarize(plan):
        raise ValueError("published outcomes disagree with observations")
    return data


def analyze(data):
    """Use the original seed as the statistical unit. Fail on incomplete panels."""
    protocol = data["protocol"]
    if (
        protocol["bounds"] != list(study.BOUNDS)
        or protocol["ppo"] != study.PPO_SETTINGS
        or protocol["suite"] != json.loads(json.dumps(study.manifest()))
    ):
        raise ValueError("inconsistent task, PPO settings or scenario manifest")
    episodes = [s.episode_id for s in study.SUITE]
    plan = {
        "methods": list(study.ARMS),
        "seeds": list(study.SEEDS),
        "episodes": episodes,
        "steps": list(study.STEPS),
        "runs": [],
    }
    counts = {arm: {step: Counter() for step in study.STEPS} for arm in study.ARMS}
    rates = {}
    cpu_s = Counter()
    expected = set(product(study.ARMS, study.SEEDS))
    for run in data["runs"]:
        method, seed = run["method"], run["seed"]
        if (method, seed) not in expected:
            raise ValueError("unexpected or duplicate run")
        expected.remove((method, seed))
        if run["config"] != asdict(study.settings(method, seed)):
            raise ValueError("configuration disagrees with planned arm or seed")
        for name in ("wall_s", "cpu_s"):
            cost = run["cost"][name]
            if type(cost) not in (float, int) or not isfinite(cost) or cost < 0:
                raise ValueError(f"invalid {name}")
        cpu_s[method] += run["cost"]["cpu_s"]
        points = run["checkpoints"]
        if [p["step"] for p in points] != list(study.STEPS):
            raise ValueError("expected every checkpoint in schedule order")
        checkpoints = []
        for point in points:
            if len(bytes.fromhex(point["sha256"])) != 32:
                raise ValueError("invalid checkpoint hash")
            outcomes = point["outcomes"]
            if len(outcomes) != len(episodes) or not set(outcomes) <= set(OUTCOMES):
                raise ValueError("expected one outcome per scenario")
            counts[method][point["step"]].update(outcomes)
            success = {
                key: value == "landed"
                for key, value in zip(episodes, outcomes, strict=True)
            }
            checkpoints.append({"step": point["step"], "success": success})
        plan["runs"].append(
            {"method": method, "seed": seed, "checkpoints": checkpoints}
        )
        rates[method, seed] = fmean(checkpoints[-1]["success"].values())
    if expected:
        raise ValueError("incomplete study, inspect observations and failure bounds")
    paired = {}
    for arm in study.ARMS:
        if arm != "sparse":
            differences = [
                (rates[arm, seed] - rates["sparse", seed]) * 100 for seed in study.SEEDS
            ]
            paired[arm] = {"individual": differences, "mean": fmean(differences)}
    return {
        "curves": summarize(plan),
        "outcome_counts": counts,
        "paired_percentage_points": paired,
        "cpu_s": cpu_s,
        "total_cpu_s": sum(cpu_s.values()),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="study directory or evidence JSON")
    args = parser.parse_args()
    if args.source.is_dir():
        data = compact(args.source)
        with (args.source / "evidence.json").open("x", encoding="utf-8") as stream:
            print(json.dumps(data, allow_nan=False, indent=2), file=stream)
    else:
        data = _read(args.source)
    print(json.dumps(analyze(data), allow_nan=False, indent=2))


if __name__ == "__main__":
    main()
