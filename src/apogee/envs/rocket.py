"""Experimental CPU-only MuJoCo landing environment."""

import math
from dataclasses import asdict
from importlib.resources import files
from typing import ClassVar

import gymnasium as gym
import mujoco
import numpy as np
from gymnasium import spaces

from apogee.configuration import Config, default_config, resolve_config
from apogee.rewards import (
    LandingOutcome,
    LandingState,
    RewardConfig,
    RewardTransition,
    compute_reward,
)

_OUTCOMES = {
    "landed": LandingOutcome.SUCCESS,
    "crashed": LandingOutcome.CRASH,
    "out_of_bounds": LandingOutcome.OUT_OF_BOUNDS,
    "timeout": LandingOutcome.TIMEOUT,
}


def _numbers(value, name):
    """Reject strings, complex numbers and nonfinite values before casting."""
    try:
        array = np.asarray(value)
        if array.dtype.kind not in "iuf":
            raise ValueError
        with np.errstate(over="ignore"):
            array = array.astype(np.float64, copy=False)
        if not np.isfinite(array).all():
            raise ValueError
        return array
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} must contain finite real numbers") from exc


def _interval(value, name, minimum, maximum):
    """A fixed vector or independent uniform intervals for its three axes."""
    data = _numbers(value, name)
    if data.shape == (3,):
        low = high = data
    elif data.shape == (2, 3):
        low, high = data
    else:
        raise ValueError(f"{name} must have shape (3,) or (2, 3)")
    if np.any(low < minimum) or np.any(high > maximum) or np.any(low > high):
        raise ValueError(f"invalid {name} range")
    return low, high


def _horizon(config, max_seconds):
    sim = config.simulation
    dt = sim.physics_dt_s
    if not mujoco.mjMINVAL < dt < mujoco.mjMAXVAL:
        raise ValueError("physics timestep outside MuJoCo numerical limits")
    if max_seconds is None:
        steps = sim.control_substeps * config.task.max_episode_steps
    else:
        seconds = _numbers(max_seconds, "max_seconds")
        if seconds.ndim or seconds <= 0:
            raise ValueError("max_seconds must be positive and finite")
        ratio = float(seconds) / dt
        if not math.isfinite(ratio) or not math.isclose(
            ratio, round(ratio), abs_tol=1e-9, rel_tol=0
        ):
            raise ValueError(
                "max_seconds must be an integer multiple of physics timestep"
            )
        steps = round(ratio)
    if not 1 <= steps <= 2**53 - 1:
        raise ValueError("episode horizon must be a positive, representable step count")
    return steps


class RocketLandingEnv(gym.Env):
    """3D landing task with ideal body-axis torques and no rendering."""

    metadata: ClassVar[dict] = {"render_modes": []}

    def __init__(
        self,
        max_seconds=None,
        *,
        config: Config | None = None,
        bounds=(20.0, -2.0, 30.0),
        render_mode=None,
    ):
        if render_mode is not None:
            raise ValueError("this headless environment has no render modes")
        if config is None:
            config = default_config()
            if max_seconds is None:
                max_seconds = 30.0
        elif not isinstance(config, Config):
            raise TypeError("config must be an apogee.configuration.Config")
        elif max_seconds is not None:
            raise ValueError("specify either config or max_seconds")
        else:
            # Validate even dataclasses constructed by hand.
            config = resolve_config(asdict(config))
        self._horizon_steps = _horizon(config, max_seconds)
        self.control_substeps = config.simulation.control_substeps
        self.max_seconds = self._horizon_steps * config.simulation.physics_dt_s
        self._task = config.task
        self._reward_config = RewardConfig(**asdict(config.reward))
        if self._reward_config.fuel:
            raise ValueError("reward.fuel must be zero without a propellant model")
        limits = _numbers(bounds, "bounds")
        if (
            limits.shape != (3,)
            or limits[0] <= 0
            or limits[1] >= limits[2]
            or np.any(np.abs(limits) >= mujoco.mjMAXVAL)
        ):
            raise ValueError("bounds require positive xy limit and increasing z limits")
        self.bounds = tuple(map(float, limits))

        xml = (
            files("apogee")
            .joinpath("assets/rocket_landing.xml")
            .read_text(encoding="utf-8")
        )
        self.model = mujoco.MjModel.from_xml_string(xml)
        self.model.opt.timestep = config.simulation.physics_dt_s
        self.data = mujoco.MjData(self.model)
        self.rocket = self.model.body("rocket").id
        self._min_support = (
            0.05
            * self.model.body_mass[self.rocket]
            * np.linalg.norm(self.model.opt.gravity)
        )
        self.action_space = spaces.Box(-1.0, 1.0, (4,), dtype=np.float32)
        limit = np.finfo(np.float32).max
        low = np.full(13, -limit, dtype=np.float32)
        low[6:10] = -1
        self.observation_space = spaces.Box(low, -low, dtype=np.float32)
        self._done = True

    def _obs(self, dtype=np.float32):
        # MuJoCo's object velocity is angular then linear in world coordinates.
        vel = np.zeros(6)
        mujoco.mj_objectVelocity(
            self.model, self.data, mujoco.mjtObj.mjOBJ_BODY, self.rocket, vel, 0
        )
        q = self.data.qpos[3:7].copy()
        norm = np.linalg.norm(q)
        if not np.isfinite(norm) or norm == 0:
            raise RuntimeError("invalid simulation quaternion")
        q /= norm
        # Canonicalize even at w=0 using the first nonzero component.
        for v in q:
            if v != 0:
                if v < 0:
                    q *= -1
                break
        obs = np.concatenate((self.data.qpos[:3], vel[3:], q, vel[:3])).astype(dtype)
        if not np.isfinite(obs).all():
            raise RuntimeError("simulation produced non-finite state")
        return obs

    def reset(self, *, seed=None, options=None):
        options = {} if options is None else options
        if not isinstance(options, dict) or set(options) - {
            "scenario",
            "position",
            "velocity",
            "attitude",
        }:
            raise ValueError("unknown reset options")
        scenario = options.get("scenario", "train")
        if not isinstance(scenario, str) or scenario not in (
            "train",
            "evaluation",
            "debug",
        ):
            raise ValueError("scenario must be train, evaluation, or debug")
        if scenario == "debug" and len(options) != 1:
            raise ValueError("debug is a fixed scenario")

        xy, zlo, zhi = self.bounds
        positions = {
            "train": ((-0.5, -0.5, 3), (0.5, 0.5, 4)),
            "evaluation": ((-0.5, -0.5, 4.5), (0.5, 0.5, 5.5)),
            "debug": (0, 0, 3),
        }
        position = _interval(
            options.get("position", positions[scenario]),
            "position",
            (-xy, -xy, zlo),
            (xy, xy, zhi),
        )
        velocity = _interval(
            options.get("velocity", (0, 0, 0)),
            "velocity",
            -mujoco.mjMAXVAL,
            mujoco.mjMAXVAL,
        )
        attitude = _interval(
            options.get("attitude", (0, 0, 0)), "attitude", -np.pi, np.pi
        )

        super().reset(seed=seed)

        def sample(interval):
            low, high = interval
            return (
                low if np.array_equal(low, high) else self.np_random.uniform(low, high)
            )

        self._done = True
        mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[:3] = sample(position)
        self.data.qvel[:3] = sample(velocity)
        mujoco.mju_euler2Quat(
            self.data.qpos[3:7], np.ascontiguousarray(sample(attitude)), "xyz"
        )
        mujoco.mj_forward(self.model, self.data)
        if self.data.ncon:
            raise ValueError("reset state intersects the pad or ground")
        self._settled = 0.0
        self._support_start = None
        self._steps = 0
        self._first_contact = None
        obs = self._obs()
        self._done = False
        return obs, {
            "outcome": None,
            "time": 0.0,
            "scenario": scenario,
            "first_contact": None,
        }

    def _classify(self):
        # Keep inclusive thresholds in simulator precision, even when the policy
        # observation would round a boundary value such as 0.2 upward.
        obs = self._obs(np.float64) if self.data.ncon else None
        if obs is not None and self._first_contact is None:
            self._first_contact = {
                "time": float(self.data.time),
                "observation": tuple(map(float, obs)),
            }
        leg_pad = False
        support_force = 0.0
        for idx, contact in enumerate(self.data.contact[: self.data.ncon]):
            names = {self.model.geom(i).name for i in (contact.geom1, contact.geom2)}
            if "ground" in names or "rocket_body" in names:
                return "crashed"
            if "pad" in names and any(n.startswith("foot_") for n in names):
                # The pad top is horizontal. Its vertical sides cannot support a landing.
                if abs(contact.frame[2]) < 1 - 1e-8:
                    return "crashed"
                leg_pad = True
                force = np.zeros(6)
                mujoco.mj_contactForce(self.model, self.data, idx, force)
                support_force += max(0.0, float(force[0]))

        task = self._task
        if leg_pad:
            state = self._reward_state(obs)
            limits = (
                (math.hypot(*state.position_m[:2]), task.landing_radius_m),
                (math.hypot(*state.velocity_mps[:2]), task.max_horizontal_speed_m_s),
                (abs(state.velocity_mps[2]), task.max_vertical_speed_m_s),
                (state.tilt_rad, task.max_landing_tilt_rad),
                (
                    math.hypot(*state.angular_velocity_radps),
                    task.max_angular_speed_rad_s,
                ),
            )
            if any(
                value > limit and not math.isclose(value, limit, rel_tol=1e-12)
                for value, limit in limits
            ):
                return "crashed"
        # Start the hold at the first supported sample, without crediting any
        # elapsed time before contact or counting repeated reads of one state.
        if leg_pad and support_force >= self._min_support:
            if self._support_start is None:
                self._support_start = self._steps
            self._settled = (
                self._steps - self._support_start
            ) * self.model.opt.timestep
        else:
            self._support_start = None
            self._settled = 0.0
        if self._settled >= task.stable_contact_s or math.isclose(
            self._settled, task.stable_contact_s, rel_tol=1e-12
        ):
            return "landed"
        xy, zlo, zhi = self.bounds
        x, y, z = self.data.qpos[:3]
        if abs(x) > xy or abs(y) > xy or not zlo <= z <= zhi:
            return "out_of_bounds"
        if self._steps >= self._horizon_steps:
            return "timeout"
        return None

    @staticmethod
    def _reward_state(obs):
        _w, x, y, _z = map(float, obs[6:10])
        tilt = math.acos(max(-1, min(1, 1 - 2 * (x * x + y * y))))
        return LandingState(tuple(obs[:3]), tuple(obs[3:6]), tilt, tuple(obs[10:13]))

    def step(self, action):
        if self._done:
            raise RuntimeError("reset is required before stepping a new episode")
        action = _numbers(action, "action")
        if action.shape != (4,) or np.any(np.abs(action) > 1):
            raise ValueError("action must be four finite values within [-1, 1]")
        previous = self._obs()
        start_time = self.data.time
        # From here on an integration or reward failure requires a fresh reset.
        self._done = True
        self.data.ctrl[:] = [(action[0] + 1) * 90, *(action[1:] * 10)]
        outcome = None
        for _ in range(self.control_substeps):
            mujoco.mj_step(self.model, self.data)
            self._steps += 1
            # Refresh positions and contacts after integration.
            mujoco.mj_forward(self.model, self.data)
            if self.data.warning.number.any():
                raise RuntimeError("MuJoCo warning during integration, reset required")
            outcome = self._classify()
            if outcome:
                break
        obs = self._obs()
        result = compute_reward(
            RewardTransition(
                previous=self._reward_state(previous),
                current=self._reward_state(obs),
                action=tuple(action),
                dt_s=self.data.time - start_time,
                outcome=_OUTCOMES.get(outcome),
            ),
            self._reward_config,
        )
        self._done = outcome is not None
        info = {
            "outcome": outcome,
            "time": float(self.data.time),
            "reward_raw": dict(result.raw),
            "reward_weighted": dict(result.weighted),
            "first_contact": self._first_contact.copy()
            if self._first_contact
            else None,
        }
        return (
            obs,
            result.total,
            outcome in ("landed", "crashed", "out_of_bounds"),
            outcome == "timeout",
            info,
        )
