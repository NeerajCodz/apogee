"""Experimental CPU-only MuJoCo rocket landing environment."""

from importlib.resources import files
from math import acos, isfinite
from numbers import Real
from typing import ClassVar

import gymnasium as gym
import mujoco
import numpy as np
from gymnasium import spaces

from apogee.rewards import (
    LandingOutcome,
    LandingState,
    RewardTransition,
    compute_reward,
)


class RocketLandingEnv(gym.Env):
    """3D landing task with ideal body-axis torques and no rendering."""

    metadata: ClassVar[dict] = {"render_modes": []}

    def __init__(self, max_seconds=30.0):
        real_seconds = isinstance(max_seconds, Real) and not isinstance(
            max_seconds, bool
        )
        if not real_seconds:
            raise ValueError("max_seconds must be a real number")
        try:
            max_seconds = float(max_seconds)
        except OverflowError as exc:
            raise ValueError("max_seconds is too large") from exc
        if not isfinite(max_seconds) or max_seconds <= 0:
            raise ValueError("max_seconds must be positive and finite")
        xml = (
            files("apogee")
            .joinpath("assets/rocket_landing.xml")
            .read_text(encoding="utf-8")
        )
        self.model = mujoco.MjModel.from_xml_string(xml)
        self.data = mujoco.MjData(self.model)
        self.rocket = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "rocket")
        self.action_space = spaces.Box(-1.0, 1.0, (4,), dtype=np.float32)
        limit = np.finfo(np.float32).max
        self.observation_space = spaces.Box(-limit, limit, (13,), dtype=np.float32)
        steps = max_seconds / self.model.opt.timestep
        if not isfinite(steps) or steps < 1 or abs(steps - round(steps)) > 1e-9:
            raise ValueError(
                "max_seconds must be an integer multiple of physics timestep"
            )
        self.max_seconds = max_seconds
        self._settled = 0.0
        self._done = True

    def _obs(self, dtype=np.float32):
        # MuJoCo's object velocity is angular then linear in world coordinates.
        vel = np.zeros(6)
        mujoco.mj_objectVelocity(
            self.model, self.data, mujoco.mjtObj.mjOBJ_BODY, self.rocket, vel, 0
        )
        q = self.data.qpos[3:7].copy()
        # Canonicalize even at w=0 using the first nonzero component.
        for v in q:
            if v != 0:
                if v < 0:
                    q *= -1
                break
        return np.concatenate((self.data.qpos[:3], vel[3:], q, vel[:3])).astype(dtype)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        options = {} if options is None else options
        if set(options) - {"scenario"}:
            raise ValueError("unknown reset options")
        scenario = options.get("scenario", "train")
        if scenario not in ("train", "evaluation", "debug"):
            raise ValueError("scenario must be train, evaluation, or debug")
        mujoco.mj_resetData(self.model, self.data)
        if scenario == "debug":
            position = (0, 0, 3)
        elif scenario == "train":
            position = (
                *self.np_random.uniform(-0.5, 0.5, size=2),
                self.np_random.uniform(3, 4),
            )
        else:
            # Hold out starting heights; this is only a preliminary split, not
            # a substitute for a versioned, fixed-seed benchmark manifest.
            position = (
                *self.np_random.uniform(-0.5, 0.5, size=2),
                self.np_random.uniform(4.5, 5.5),
            )
        self.data.qpos[:3] = position
        self._settled = 0.0
        self._done = False
        mujoco.mj_forward(self.model, self.data)
        return self._obs(), {"outcome": None, "time": 0.0, "scenario": scenario}

    def _classify(self):
        obs = self._obs(np.float64)
        contacts = []
        support_force = 0.0
        for idx, contact in enumerate(self.data.contact[: self.data.ncon]):
            names = [
                mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_GEOM, x)
                for x in (contact.geom1, contact.geom2)
            ]
            pair = set(names)
            contacts.append(pair)
            if "pad" in pair and any(n and n.startswith("foot_") for n in pair):
                force = np.zeros(6)
                mujoco.mj_contactForce(self.model, self.data, idx, force)
                support_force += max(0.0, float(force[0]))
        body_contact = any(
            "rocket_body" in p and ("pad" in p or "ground" in p) for p in contacts
        )
        outside = any(
            "ground" in p and any(n and n.startswith("foot_") for n in p)
            for p in contacts
        )
        leg_pad = any(
            "pad" in p and any(n and n.startswith("foot_") for n in p) for p in contacts
        )
        # World z component of body +Z for quaternion (w,x,y,z).
        _w, x, y, _z = obs[6:10]
        tilt_cos = 1 - 2 * (x * x + y * y)
        safe = (
            np.linalg.norm(obs[:2]) <= 1
            and np.linalg.norm(obs[3:5]) <= 0.5
            and abs(obs[5]) <= 0.5
            and tilt_cos >= np.cos(np.deg2rad(10))
            and np.linalg.norm(obs[10:13]) <= 0.2
        )
        if body_contact or outside or (leg_pad and not safe):
            return "crashed"
        self._settled = (
            self._settled + self.model.opt.timestep
            if leg_pad
            and safe
            and support_force
            >= 0.05
            * self.model.body_mass[self.rocket]
            * np.linalg.norm(self.model.opt.gravity)
            else 0.0
        )
        if self._settled >= 0.25 - 1e-9:
            return "landed"
        if np.any(np.abs(obs[:2]) > 20) or obs[2] > 30 or obs[2] < -2:
            return "out_of_bounds"
        if self.data.time >= self.max_seconds - 1e-9:
            return "timeout"
        return None

    @staticmethod
    def _reward_state(obs):
        _w, x, y, _z = obs[6:10]
        # float32 arccos(-1) rounds above pi, outside LandingState's domain.
        tilt = acos(np.clip(1 - 2 * (float(x) ** 2 + float(y) ** 2), -1, 1))
        return LandingState(tuple(obs[:3]), tuple(obs[3:6]), tilt, tuple(obs[10:13]))

    def step(self, action):
        if self._done:
            raise RuntimeError("reset is required before stepping a new episode")
        action = np.asarray(action)
        if action.dtype.kind not in "iuf":
            raise ValueError("action must contain real numeric values")
        if (
            action.shape != (4,)
            or not np.isfinite(action).all()
            or np.any(action > 1)
            or np.any(action < -1)
        ):
            raise ValueError("action must be four finite values within [-1, 1]")
        action = action.astype(np.float64)
        previous = self._obs()
        start_time = self.data.time
        self.data.ctrl[:] = [(action[0] + 1) * 90, *list(action[1:] * 10)]
        outcome = None
        for _ in range(5):
            mujoco.mj_step(self.model, self.data)
            # Refresh positions and contacts after integration.
            mujoco.mj_forward(self.model, self.data)
            outcome = self._classify()
            if outcome:
                break
        obs = self._obs()
        if not np.isfinite(obs).all():
            raise RuntimeError("simulation produced non-finite state")
        self._done = outcome is not None
        outcomes = {
            "landed": LandingOutcome.SUCCESS,
            "crashed": LandingOutcome.CRASH,
            "out_of_bounds": LandingOutcome.OUT_OF_BOUNDS,
            "timeout": LandingOutcome.TIMEOUT,
        }
        result = compute_reward(
            RewardTransition(
                previous=self._reward_state(previous),
                current=self._reward_state(obs),
                action=tuple(action),
                dt_s=self.data.time - start_time,
                outcome=outcomes.get(outcome),
            )
        )
        info = {
            "outcome": outcome,
            "time": float(self.data.time),
            "reward_raw": dict(result.raw),
            "reward_weighted": dict(result.weighted),
        }
        return (
            obs,
            result.total,
            outcome in ("landed", "crashed", "out_of_bounds"),
            outcome == "timeout",
            info,
        )
