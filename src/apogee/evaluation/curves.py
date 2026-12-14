"""Summarize held-out success across training seeds at fixed step budgets."""

import argparse
import json
from math import fsum, log, sqrt
from pathlib import Path
from statistics import fmean, stdev


def _unique_object(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("duplicate JSON key")
    return obj


def _label(value):
    return isinstance(value, str) and bool(value.strip())


def _count(value):
    return type(value) is int and value >= 0


def _validate_plan(plan):
    axes = {"methods": _label, "seeds": _count, "steps": _count, "episodes": _label}
    if not isinstance(plan, dict) or set(plan) != set(axes) | {"runs"}:
        raise ValueError("expected methods, seeds, steps, episodes and runs")
    for name, valid in axes.items():
        items = plan[name]
        if not isinstance(items, list) or not items or not all(map(valid, items)):
            raise ValueError(f"invalid or empty {name}")
        if len(items) != len(set(items)):
            raise ValueError(f"duplicate {name}")
    if sorted(plan["steps"]) != plan["steps"]:
        raise ValueError("steps must increase")
    if not isinstance(plan["runs"], list):
        raise TypeError("runs must be a list")


def _index(plan):
    runs = {}
    episodes = set(plan["episodes"])
    required = {"method", "seed", "checkpoints"}
    for run in plan["runs"]:
        if not isinstance(run, dict) or set(run) - {"failure"} != required:
            raise ValueError("expected method, seed, checkpoints and optional failure")
        method, seed = run["method"], run["seed"]
        if (
            method not in plan["methods"]
            or not _count(seed)
            or seed not in plan["seeds"]
        ):
            raise ValueError("unplanned method or seed")
        if (method, seed) in runs:
            raise ValueError(f"duplicate run for {method}, seed {seed}")
        if "failure" in run and not _label(run["failure"]):
            raise ValueError("failure must explain why a run failed")
        if not isinstance(run["checkpoints"], list):
            raise TypeError("checkpoints must be a list")
        rates = {}
        for point in run["checkpoints"]:
            if not isinstance(point, dict) or set(point) != {"step", "success"}:
                raise ValueError("expected step and success")
            step, values = point["step"], point["success"]
            if not _count(step) or step not in plan["steps"] or step in rates:
                raise ValueError(f"invalid step for {method}, seed {seed}")
            if (
                not isinstance(values, dict)
                or values.keys() != episodes
                or not all(isinstance(v, bool) for v in values.values())
            ):
                raise ValueError(f"expected one boolean per held-out episode at {step}")
            rates[step] = fmean(values.values())
        runs[method, seed] = rates, run.get("failure")
    return runs


def _point(step, samples, planned):
    rates = [row["rate"] for row in samples]
    n = len(rates)
    total = fsum(rates)
    mean = total / n if n else None
    bounds = [total / planned, (total + (planned - n)) / planned]
    interval = None
    if n == planned and n >= 2:
        # Hoeffding's two-sided bound for independent seed rates in [0, 1].
        radius = sqrt(log(2 / 0.05) / (2 * n))
        interval = [max(0, mean - radius), min(1, mean + radius)]
    return {
        "step": step,
        "seeds_observed": n,
        "samples": samples,
        "observed_mean": mean,
        "between_seed_sd": stdev(rates) if n >= 2 else None,
        "hoeffding_95": interval,
        "planned_mean_bounds": bounds,
    }


def summarize(plan: dict) -> dict:
    """Retain every planned seed and step, including wholly unexecuted methods."""
    _validate_plan(plan)
    runs = _index(plan)
    seeds, steps = plan["seeds"], plan["steps"]
    methods = {}
    for method in plan["methods"]:
        statuses = []
        samples = {step: [] for step in steps}
        for seed in seeds:
            rates, failure = runs.get((method, seed), ({}, None))
            missing = [step for step in steps if step not in rates]
            if failure:
                status = "failed"
            elif (method, seed) not in runs:
                status = "missing"
            elif not rates:
                status = "unexecuted"
            else:
                status = "partial" if missing else "complete"
            statuses.append(
                {
                    "seed": seed,
                    "status": status,
                    "failure": failure,
                    "missing_steps": missing,
                }
            )
            for step, rate in rates.items():
                samples[step].append(
                    {"seed": seed, "rate": rate, "episode_sd": sqrt(rate * (1 - rate))}
                )
        methods[method] = {
            "runs": statuses,
            "curve": [_point(step, rows, len(seeds)) for step, rows in samples.items()],
        }
    return {
        "metric": "held_out_success_rate",
        "statistical_unit": "training_seed",
        "planned_seeds": seeds,
        "episodes": plan["episodes"],
        "methods": methods,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plan", type=Path, help="JSON evaluation plan and observations")
    args = parser.parse_args()
    try:
        text = args.plan.read_text(encoding="utf-8")
        report = summarize(json.loads(text, object_pairs_hook=_unique_object))
    except (OSError, TypeError, ValueError) as error:
        parser.error(str(error))
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
