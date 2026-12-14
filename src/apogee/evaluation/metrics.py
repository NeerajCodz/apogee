"""Reward-independent episode measurements for the v1 task."""

from math import acos, hypot, isclose, isfinite
from numbers import Real
from statistics import fmean, stdev

OUTCOMES = ("landed", "crashed", "out_of_bounds", "timeout")


def _number(value):
    if isinstance(value, bool) or not isinstance(value, Real):
        raise TypeError("expected a real number")
    try:
        result = float(value)
    except OverflowError as exc:
        raise ValueError("number outside representable range") from exc
    if not isfinite(result):
        raise ValueError("expected a finite number")
    return result


def _vector(values, size):
    try:
        vector = tuple(map(_number, values))
    except TypeError as exc:
        raise ValueError("invalid vector") from exc
    if len(vector) != size:
        raise ValueError(f"expected {size} finite values")
    return vector


def state_metrics(observation) -> dict:
    """Measure the 13-element SI observation, using the world XY plane for offset."""
    obs = _vector(observation, 13)
    if max(map(abs, obs)) > float.fromhex("0x1.fffffep127"):
        raise ValueError("observation outside float32 range")
    if not isclose(hypot(*obs[6:10]), 1.0, abs_tol=1e-6):
        raise ValueError("expected a unit quaternion")
    x, y = obs[7:9]
    cosine = 1 - 2 * (x * x + y * y)
    return {
        "position_m": list(obs[:3]),
        "offset_m": hypot(*obs[:2]),
        "velocity_m_s": list(obs[3:6]),
        "speed_m_s": hypot(*obs[3:6]),
        "horizontal_speed_m_s": hypot(*obs[3:5]),
        "tilt_rad": acos(min(1.0, max(-1.0, cosine))),
        "spin_rad_s": hypot(*obs[10:13]),
    }


def effort(action, dt_s: float) -> float:
    """Squared normalized throttle plus squared torque commands, integrated in time."""
    command = _vector(action, 4)
    dt_s = _number(dt_s)
    if max(map(abs, command)) > 1 or dt_s <= 0:
        raise ValueError("expected a bounded action and positive finite time step")
    throttle = (command[0] + 1) / 2
    cost = (throttle**2 + sum(axis**2 for axis in command[1:])) * dt_s
    if not isfinite(cost):
        raise ValueError("effort overflow")
    return cost


def episode_metrics(*, outcome, duration_s, effort_s, terminal, first_contact) -> dict:
    """First contact may be absent. Never substitute a terminal pose for it."""
    if outcome not in OUTCOMES:
        raise ValueError("unknown episode outcome")
    duration_s, effort_s = _number(duration_s), _number(effort_s)
    if duration_s <= 0 or effort_s < 0:
        raise ValueError("invalid duration or effort")
    contact = None
    if first_contact is not None:
        time_s = _number(first_contact["time"])
        if not 0 <= time_s <= duration_s:
            raise ValueError("contact outside episode")
        contact = {"time_s": time_s, **state_metrics(first_contact["observation"])}
    return {
        "outcome": outcome,
        "duration_s": duration_s,
        "effort_s": effort_s,
        "terminal": state_metrics(terminal),
        "first_contact": contact,
    }


def summarize(records) -> dict:
    """Describe a fixed panel of episodes, giving each scenario equal weight."""
    if not records or any(row["outcome"] not in OUTCOMES for row in records):
        raise ValueError("expected one or more episodes with known outcomes")
    n = len(records)
    counts = {name: sum(row["outcome"] == name for row in records) for name in OUTCOMES}
    contacts = [r["first_contact"] for r in records if r["first_contact"] is not None]
    return {
        "episodes": n,
        "counts": counts,
        "rates": {key: count / n for key, count in counts.items()},
        "duration_s_mean": fmean(row["duration_s"] for row in records),
        "effort_s_mean": fmean(row["effort_s"] for row in records),
        "contacts": len(contacts),
        "first_contact_mean": {
            field: fmean(c[field] for c in contacts) if contacts else None
            for field in ("offset_m", "speed_m_s", "tilt_rad", "spin_rad_s")
        },
        "success_sd_across_starts": (
            stdev(row["outcome"] == "landed" for row in records) if n > 1 else None
        ),
    }
