"""Monte Carlo landing dispersion engine with CEP50/CEP90 and 95% confidence ellipse."""

from __future__ import annotations

import inspect
import math
from dataclasses import asdict, dataclass
from typing import Any

import gymnasium as gym
import numpy as np
from apogee_control.realistic_controller import RealisticAutopilot, tilt_angle_rad
from apogee_guidance import AdaptiveMPCController, GFOLDGuidance

import apogee.envs  # noqa: F401 - register Apogee/RealisticRocketLanding-v1
from apogee.envs import realistic_rocket as _rr_mod

REALISTIC_ENV_ID = "Apogee/RealisticRocketLanding-v1"

# 2-DOF chi-squared 95% quantile: -2 * ln(1 - 0.95)
CHI2_2DOF_95 = 5.991464547107979
SUPPORTED_MC_POLICIES = ("rl", "gfold", "mpc", "autopilot")


@dataclass(frozen=True)
class MonteCarloConfig:
    """Configuration for a seeded Monte Carlo rocket landing dispersion study."""

    policy: str = "rl"
    num_trials: int = 12
    base_seed: int = 5000
    scenario: str = "windy"
    planet: str = "earth"
    material_preset: str = "al_li_2195"
    propellant_type: str = "kerolox"
    engine_cluster: int | str = 1
    pad_mode: str = "fixed"
    wind_speed_mps: float = 5.5
    wind_std_mps: float = 2.0
    turbulence: float = 0.30
    pos_dispersion_m: float = 7.0
    vel_dispersion_mps: float = 1.8
    tilt_dispersion_deg: float = 5.5
    propellant_fraction_mean: float = 0.82
    propellant_dispersion: float = 0.10
    sensor_noise: bool = False
    use_ekf: bool = False
    fault_probability: float = 0.0
    max_seconds: float = 40.0
    checkpoint_path: str | None = None

    def __post_init__(self) -> None:
        pol = str(self.policy).strip().lower()
        if pol not in SUPPORTED_MC_POLICIES:
            raise ValueError(
                f"policy must be one of {SUPPORTED_MC_POLICIES}, got {self.policy!r}"
            )
        if isinstance(self.num_trials, bool) or not isinstance(self.num_trials, int):
            raise TypeError("num_trials must be an integer")
        if not 1 <= self.num_trials <= 100:
            raise ValueError(f"num_trials must lie in [1, 100], got {self.num_trials}")
        if not 0.0 <= float(self.fault_probability) <= 1.0:
            raise ValueError("fault_probability must lie in [0, 1]")
        if not 5.0 <= float(self.max_seconds) <= 120.0:
            raise ValueError("max_seconds must lie in [5, 120]")
        object.__setattr__(self, "policy", pol)


_SCENARIO_OVERRIDES: dict[str, dict[str, Any]] = {
    "windy": {
        "planet": "earth",
        "wind_speed_mps": 6.0,
        "wind_std_mps": 2.2,
        "turbulence": 0.35,
        "pad_mode": "fixed",
    },
    "droneship": {
        "planet": "earth",
        "wind_speed_mps": 5.5,
        "wind_std_mps": 1.8,
        "turbulence": 0.30,
        "pad_mode": "droneship",
        "engine_cluster": 3,
    },
    "engine_out": {
        "planet": "earth",
        "wind_speed_mps": 4.5,
        "wind_std_mps": 1.5,
        "turbulence": 0.25,
        "pad_mode": "fixed",
        "engine_cluster": 9,
        "fault_probability": 0.5,
    },
    "ekf_noisy": {
        "planet": "earth",
        "wind_speed_mps": 5.0,
        "wind_std_mps": 1.8,
        "turbulence": 0.30,
        "sensor_noise": True,
        "use_ekf": True,
    },
    "mars": {
        "planet": "mars",
        "material_preset": "carbon_composite",
        "wind_speed_mps": 5.0,
        "wind_std_mps": 1.5,
        "turbulence": 0.25,
        "engine_cluster": 3,
    },
    "moon": {
        "planet": "moon",
        "material_preset": "carbon_composite",
        "wind_speed_mps": 0.0,
        "wind_std_mps": 0.0,
        "turbulence": 0.0,
        "engine_cluster": 1,
    },
}


def compute_error_ellipse_95(
    points_xy: list[tuple[float, float]] | np.ndarray,
) -> dict[str, Any]:
    """Compute 95% confidence 2D Gaussian landing error ellipse from `(x, y)` touchdown coordinates."""
    arr = np.asarray(points_xy, dtype=np.float64)
    if arr.size == 0:
        return {
            "mean_xy_m": [0.0, 0.0],
            "semi_major_m": 0.0,
            "semi_minor_m": 0.0,
            "angle_rad": 0.0,
            "confidence": 0.95,
        }
    arr = arr.reshape(-1, 2)
    mean_xy = np.mean(arr, axis=0)
    if len(arr) < 2:
        r = max(0.05, float(np.linalg.norm(mean_xy)) * 0.25)
        return {
            "mean_xy_m": [round(float(mean_xy[0]), 4), round(float(mean_xy[1]), 4)],
            "semi_major_m": round(r, 4),
            "semi_minor_m": round(r, 4),
            "angle_rad": 0.0,
            "confidence": 0.95,
        }

    cov = np.cov(arr, rowvar=False, ddof=1)
    cov = 0.5 * (cov + cov.T)
    eigvals, eigvecs = np.linalg.eigh(cov)
    # Sort descending so index 0 is major axis
    order = np.argsort(eigvals)[::-1]
    lam1 = max(float(eigvals[order[0]]), 1e-6)
    lam2 = max(float(eigvals[order[1]]), 1e-6)
    v1 = eigvecs[:, order[0]]

    semi_major = math.sqrt(CHI2_2DOF_95 * lam1)
    semi_minor = math.sqrt(CHI2_2DOF_95 * lam2)
    angle_rad = math.atan2(float(v1[1]), float(v1[0]))
    return {
        "mean_xy_m": [round(float(mean_xy[0]), 4), round(float(mean_xy[1]), 4)],
        "semi_major_m": round(semi_major, 4),
        "semi_minor_m": round(semi_minor, 4),
        "angle_rad": round(angle_rad, 6),
        "confidence": 0.95,
    }


def _classify_failure(
    *,
    outcome: str,
    fuel_pct: float,
    vz_mps: float,
    tilt_deg: float,
    error_m: float,
) -> str | None:
    if outcome == "landed":
        return None
    if outcome == "timeout":
        return "timeout"
    if fuel_pct <= 0.5:
        return "fuel_exhausted"
    if error_m > 14.5:
        return "off_pad"
    if tilt_deg > 12.0:
        return "tip_over"
    if vz_mps > 3.0:
        return "hard_touchdown"
    return "out_of_bounds"


def _resolve_config(
    config: MonteCarloConfig | dict[str, Any] | None = None,
    **kwargs: Any,
) -> MonteCarloConfig:
    if isinstance(config, MonteCarloConfig) and not kwargs:
        return config
    merged: dict[str, Any] = {}
    if isinstance(config, MonteCarloConfig):
        merged.update(asdict(config))
    elif isinstance(config, dict):
        merged.update(config)
    merged.update(kwargs)

    # Accept friendly aliases (`n_trials`, `seed`)
    if "n_trials" in merged and "num_trials" not in merged:
        merged["num_trials"] = merged.pop("n_trials")
    if "seed" in merged and "base_seed" not in merged:
        merged["base_seed"] = merged.pop("seed")

    scenario = str(merged.get("scenario", "windy")).strip().lower()
    defaults = dict(_SCENARIO_OVERRIDES.get(scenario, {}))
    defaults.update({k: v for k, v in merged.items() if v is not None})

    allowed = set(MonteCarloConfig.__dataclass_fields__.keys())
    clean = {k: v for k, v in defaults.items() if k in allowed}
    if "num_trials" in clean:
        clean["num_trials"] = int(clean["num_trials"])
    if "base_seed" in clean:
        clean["base_seed"] = int(clean["base_seed"])
    return MonteCarloConfig(**clean)


def run_monte_carlo(
    config: MonteCarloConfig | dict[str, Any] | None = None,
    **kwargs: Any,
) -> dict[str, Any]:
    """Run N seeded dispersed landing episodes and compute CEP50/CEP90, 95% ellipse & stats."""
    cfg = _resolve_config(config, **kwargs)

    rl_policy = None
    if cfg.policy == "rl":
        from apogee_control.realistic_train import (
            find_bundled_checkpoint,
            load_realistic_policy,
        )

        ckpt = cfg.checkpoint_path
        if ckpt is None:
            bundled = find_bundled_checkpoint()
            if bundled is None:
                raise ValueError(
                    "no trained RL checkpoint found; supply checkpoint_path or use another policy"
                )
            ckpt = str(bundled)
        rl_policy = load_realistic_policy(ckpt)

    env_init_params = set(
        inspect.signature(_rr_mod.RealisticRocketLandingEnv.__init__).parameters
    )
    env_allowed_opts = set(getattr(_rr_mod, "_ALLOWED_OPTIONS", ()))

    env_kwargs: dict[str, Any] = {
        "planet": cfg.planet,
        "material_preset": cfg.material_preset,
        "engine_cluster": cfg.engine_cluster,
        "pad_mode": cfg.pad_mode,
        "sensor_noise": cfg.sensor_noise,
        "max_seconds": cfg.max_seconds,
    }
    if "use_ekf" in env_init_params:
        env_kwargs["use_ekf"] = cfg.use_ekf

    trials: list[dict[str, Any]] = []
    failure_taxonomy: dict[str, int] = {
        "fuel_exhausted": 0,
        "hard_touchdown": 0,
        "tip_over": 0,
        "off_pad": 0,
        "timeout": 0,
        "out_of_bounds": 0,
    }
    max_steps = round(cfg.max_seconds / 0.02) + 10

    env = gym.make(REALISTIC_ENV_ID, **env_kwargs)
    try:
        raw_env = getattr(env, "unwrapped", env)
        for idx in range(cfg.num_trials):
            trial_seed = cfg.base_seed + idx
            rng = np.random.default_rng(trial_seed)

            wind_mag = max(
                0.0,
                float(rng.normal(cfg.wind_speed_mps, max(0.0, cfg.wind_std_mps))),
            )
            wind_az = float(rng.uniform(0.0, 2.0 * math.pi))
            turb = max(0.0, float(cfg.turbulence * rng.uniform(0.65, 1.35)))
            prop_frac = float(
                np.clip(
                    rng.uniform(
                        cfg.propellant_fraction_mean - cfg.propellant_dispersion,
                        cfg.propellant_fraction_mean + cfg.propellant_dispersion,
                    ),
                    0.35,
                    0.98,
                )
            )
            tilt_rad = math.radians(cfg.tilt_dispersion_deg)

            opts: dict[str, Any] = {
                "planet": cfg.planet,
                "material_preset": cfg.material_preset,
                "propellant_fraction": prop_frac,
                "mean_wind_mps": [
                    wind_mag * math.cos(wind_az),
                    wind_mag * math.sin(wind_az),
                    0.0,
                ],
                "turbulence_intensity": turb,
                "position": [
                    float(rng.uniform(-cfg.pos_dispersion_m, cfg.pos_dispersion_m)),
                    float(rng.uniform(-cfg.pos_dispersion_m, cfg.pos_dispersion_m)),
                    float(rng.uniform(44.0, 62.0)),
                ],
                "velocity": [
                    float(rng.uniform(-cfg.vel_dispersion_mps, cfg.vel_dispersion_mps)),
                    float(rng.uniform(-cfg.vel_dispersion_mps, cfg.vel_dispersion_mps)),
                    float(rng.uniform(-8.5, -4.5)),
                ],
                "attitude": [
                    float(rng.uniform(-tilt_rad, tilt_rad)),
                    float(rng.uniform(-tilt_rad, tilt_rad)),
                    float(rng.uniform(-0.25, 0.25)),
                ],
                "pad_mode": cfg.pad_mode,
                "engine_cluster": cfg.engine_cluster,
                "sensor_noise": cfg.sensor_noise,
            }
            if "use_ekf" in env_allowed_opts:
                opts["use_ekf"] = cfg.use_ekf

            fault_injected: str | None = None
            fault_step: int | None = None
            if (
                cfg.fault_probability > 0.0
                and float(rng.random()) < cfg.fault_probability
            ):
                if (
                    int(
                        cfg.engine_cluster if isinstance(cfg.engine_cluster, int) else 1
                    )
                    >= 3
                ):
                    fault_injected = "engine_out"
                elif cfg.use_ekf and hasattr(raw_env, "inject_sensor_fault"):
                    fault_injected = "gps_blackout"
                else:
                    fault_injected = "gust_impulse"
                fault_step = int(rng.integers(50, 140))

            obs, info = env.reset(seed=trial_seed, options=opts)
            if cfg.policy == "rl" and rl_policy is not None:
                rl_policy.reset(env)
                ctrl: Any = rl_policy
            elif cfg.policy == "gfold":
                ctrl = GFOLDGuidance.from_env(env)
                ctrl.reset()
            elif cfg.policy == "mpc":
                ctrl = AdaptiveMPCController.from_env(env)
                ctrl.reset()
            else:
                ctrl = RealisticAutopilot.from_env(env)
                ctrl.reset()

            peak_g = 0.0
            outcome = "timeout"
            for step_i in range(max_steps):
                if fault_step is not None and step_i == fault_step:
                    if fault_injected == "engine_out" and hasattr(
                        raw_env, "inject_engine_out"
                    ):
                        raw_env.inject_engine_out()
                    elif fault_injected == "gps_blackout" and hasattr(
                        raw_env, "inject_sensor_fault"
                    ):
                        raw_env.inject_sensor_fault("gps_blackout")
                    elif fault_injected == "gust_impulse" and hasattr(
                        raw_env, "inject_gust"
                    ):
                        g_az = float(rng.uniform(0.0, 2.0 * math.pi))
                        raw_env.inject_gust(
                            (8.0 * math.cos(g_az), 8.0 * math.sin(g_az), 0.0)
                        )

                action = ctrl(obs, info=info)
                obs, _, terminated, truncated, info = env.step(action)
                phys = info["physics"]
                g_val = phys.get("g_load")
                if g_val is not None:
                    g_now = abs(float(g_val))
                else:
                    mass = max(1.0, float(phys.get("mass_kg", 2500.0)))
                    g_now = float(phys.get("thrust_n", 0.0)) / (mass * 9.80665)
                peak_g = max(peak_g, g_now)

                if terminated or truncated:
                    outcome = str(
                        info.get("outcome") or ("timeout" if truncated else "crashed")
                    )
                    break

            final_phys = info["physics"]
            pad_pos = final_phys.get("pad_pos_m", [0.0, 0.0, 0.0])
            pad_vel = final_phys.get("pad_vel_mps", [0.0, 0.0, 0.0])
            # Prefer true position when available (in EKF mode obs[0:3] is estimated)
            true_pos = final_phys.get("true_pos_m")
            if true_pos is not None and len(true_pos) >= 2:
                rx = float(true_pos[0]) - float(pad_pos[0])
                ry = float(true_pos[1]) - float(pad_pos[1])
            else:
                rx = float(obs[0]) - float(pad_pos[0])
                ry = float(obs[1]) - float(pad_pos[1])
            err_m = math.hypot(rx, ry)
            vz_mps = abs(float(obs[5]) - float(pad_vel[2]))
            tilt_deg = math.degrees(tilt_angle_rad(obs[6:10]))
            fuel_pct = float(np.clip(float(obs[13]) * 100.0, 0.0, 100.0))
            duration_s = float(info.get("time", 0.0))

            cause = _classify_failure(
                outcome=outcome,
                fuel_pct=fuel_pct,
                vz_mps=vz_mps,
                tilt_deg=tilt_deg,
                error_m=err_m,
            )
            if cause is not None:
                failure_taxonomy[cause] += 1

            trials.append(
                {
                    "seed": trial_seed,
                    "x_m": round(rx, 3),
                    "y_m": round(ry, 3),
                    "error_m": round(err_m, 3),
                    "outcome": outcome,
                    "fuel_pct": round(fuel_pct, 2),
                    "vz_mps": round(vz_mps, 3),
                    "peak_g": round(peak_g, 3),
                    "tilt_deg": round(tilt_deg, 2),
                    "duration_s": round(duration_s, 3),
                    "fault_injected": fault_injected,
                }
            )
    finally:
        env.close()

    n = max(1, len(trials))
    landed_trials = [t for t in trials if t["outcome"] == "landed"]
    crashed_count = sum(1 for t in trials if t["outcome"] == "crashed")
    timeout_count = sum(1 for t in trials if t["outcome"] == "timeout")

    all_errors = np.array([t["error_m"] for t in trials], dtype=np.float64)
    all_fuel = np.array([t["fuel_pct"] for t in trials], dtype=np.float64)
    all_vz = np.array([t["vz_mps"] for t in trials], dtype=np.float64)

    cep50_m = float(np.percentile(all_errors, 50))
    cep90_m = float(np.percentile(all_errors, 90))

    if landed_trials:
        landed_errs = np.array([t["error_m"] for t in landed_trials], dtype=np.float64)
        landed_cep50_m: float | None = round(float(np.percentile(landed_errs, 50)), 3)
        landed_cep90_m: float | None = round(float(np.percentile(landed_errs, 90)), 3)
    else:
        landed_cep50_m = None
        landed_cep90_m = None

    ellipse_pts = (
        [(t["x_m"], t["y_m"]) for t in landed_trials]
        if len(landed_trials) >= 2
        else [(t["x_m"], t["y_m"]) for t in trials]
    )
    error_ellipse_95 = compute_error_ellipse_95(ellipse_pts)

    return {
        "config": {
            "policy": cfg.policy,
            "scenario": cfg.scenario,
            "num_trials": cfg.num_trials,
            "base_seed": cfg.base_seed,
            "planet": cfg.planet,
            "material_preset": cfg.material_preset,
            "propellant_type": cfg.propellant_type,
            "engine_cluster": cfg.engine_cluster,
            "pad_mode": cfg.pad_mode,
            "wind_speed_mps": cfg.wind_speed_mps,
            "turbulence": cfg.turbulence,
            "sensor_noise": cfg.sensor_noise,
            "use_ekf": cfg.use_ekf,
            "fault_probability": cfg.fault_probability,
        },
        "num_trials": len(trials),
        "landed_count": len(landed_trials),
        "crashed_count": crashed_count,
        "timeout_count": timeout_count,
        "landing_rate": round(len(landed_trials) / n, 4),
        "crash_rate": round(crashed_count / n, 4),
        "timeout_rate": round(timeout_count / n, 4),
        "cep50_m": round(cep50_m, 3),
        "cep90_m": round(cep90_m, 3),
        "landed_cep50_m": landed_cep50_m,
        "landed_cep90_m": landed_cep90_m,
        "mean_error_m": round(float(np.mean(all_errors)), 3),
        "error_ellipse_95": error_ellipse_95,
        "fuel_percentiles": {
            "p10": round(float(np.percentile(all_fuel, 10)), 2),
            "p50": round(float(np.percentile(all_fuel, 50)), 2),
            "p90": round(float(np.percentile(all_fuel, 90)), 2),
        },
        "touchdown_vz_stats": {
            "mean_mps": round(float(np.mean(all_vz)), 3),
            "p50_mps": round(float(np.percentile(all_vz, 50)), 3),
            "p90_mps": round(float(np.percentile(all_vz, 90)), 3),
            "max_mps": round(float(np.max(all_vz)), 3),
        },
        "failure_taxonomy": failure_taxonomy,
        "trials": trials,
    }
