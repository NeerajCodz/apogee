"""Single-environment CPU training diagnostics and independent validation."""

import json
from collections import defaultdict
from time import perf_counter, process_time

from stable_baselines3.common.callbacks import BaseCallback

VALIDATION_SEED = 9040
OUTCOMES = ("landed", "crashed", "out_of_bounds", "timeout")


class Diagnostics(BaseCallback):
    def __init__(self, validation, eval_every, stream, writer):
        super().__init__()
        self.validation = validation
        self.eval_every = eval_every
        self.stream = stream
        self.writer = writer
        self.components = defaultdict(float)
        self.length = self.episodes = self.updated_through = 0
        self.last_validation = None
        self.wall_start = perf_counter()
        self.cpu_start = process_time()

    def timing(self):
        return {
            "cpu_s": process_time() - self.cpu_start,
            "wall_s": perf_counter() - self.wall_start,
        }

    def _log(self, kind, **fields):
        record = dict(event=kind, step=self.num_timesteps, **self.timing(), **fields)
        line = json.dumps(record, allow_nan=False)
        if self.stream is not None:
            print(line, file=self.stream)
        if self.writer is not None:
            for key, value in record.items():
                if isinstance(value, (int, float)):
                    self.writer.add_scalar(f"{kind}/{key}", value, self.num_timesteps)
            if "outcome" in fields:
                for outcome in OUTCOMES:
                    self.writer.add_scalar(
                        f"{kind}/{outcome}",
                        int(fields["outcome"] == outcome),
                        self.num_timesteps,
                    )

    def _validate(self):
        obs, _ = self.validation.reset(
            seed=VALIDATION_SEED, options={"scenario": "evaluation"}
        )
        total = 0.0
        length = 0
        while True:
            action, _ = self.model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, info = self.validation.step(action)
            total += reward
            length += 1
            if terminated or truncated:
                self.last_validation = {
                    "updated_through": self.updated_through,
                    "length": length,
                    "reward": total,
                    "outcome": info["outcome"],
                }
                self._log("validation", **self.last_validation)
                break

    def _on_step(self):
        info = self.locals["infos"][0]
        self.length += 1
        for name, value in info["reward_weighted"].items():
            self.components[f"weighted/{name}"] += value
        if self.locals["dones"][0]:
            self.episodes += 1
            self._log(
                "episode",
                episode=self.episodes,
                length=self.length,
                outcome=info["outcome"],
                reward=sum(self.components.values()),
                **self.components,
            )
            self.components.clear()
            self.length = 0
        # Inside a PPO rollout the policy still reflects the previous update.
        # At rollout boundaries, evaluate after optimization instead.
        if (
            self.eval_every
            and self.num_timesteps % self.eval_every == 0
            and self.num_timesteps % self.model.n_steps
        ):
            self._validate()
        return True

    def _after_update(self, *, final=False):
        # SB3 runs the optimizer after _on_rollout_end. Read its last losses
        # at the start of the next rollout, including the final update on exit.
        losses = {
            name: float(value)
            for name, value in self.logger.name_to_value.items()
            if name.startswith("train/") and "loss" in name
        }
        if losses:
            self.updated_through = self.num_timesteps
            self._log("optimizer", **losses)
            self.logger.dump(step=self.num_timesteps)
        if (
            self.eval_every
            and self.num_timesteps
            and (final or self.num_timesteps % self.eval_every == 0)
        ):
            self._validate()

    def _on_rollout_start(self):
        self._after_update()

    def _on_training_end(self):
        self._after_update(final=True)
