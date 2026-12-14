"""Regenerate the viewer's bundled v1 simulation replay with the sim extra."""

import json
from pathlib import Path

from apogee.envs import RocketLandingEnv
from apogee.evaluation.pid import PIDController
from apogee.telemetry import parse_recording


def record_demo():
    """Capture the reset pose, controls for following intervals and terminal pose."""
    samples = []
    with RocketLandingEnv() as env:
        policy = PIDController(dt_s=env.model.opt.timestep * env.control_substeps)
        observation, info = env.reset(seed=42, options={"scenario": "debug"})
        done = False
        while True:
            action = None if done else policy(observation)
            samples.append(
                {
                    "time_s": float(env.data.time),
                    "rocket": {
                        "position_m": env.data.qpos[:3].tolist(),
                        "orientation_wxyz": env.data.qpos[3:7].tolist(),
                    },
                    "action": None if done else action.tolist(),
                    "outcome": info["outcome"],
                }
            )
            if done:
                break
            observation, _, terminated, truncated, info = env.step(action)
            done = terminated or truncated
    return parse_recording(
        {
            "schema_version": 1,
            "frame": "world_z_up_body_z_thrust_wxyz",
            "units": "SI",
            "pad": {"position_m": [0, 0, 0], "orientation_wxyz": [1, 0, 0, 0]},
            "samples": samples,
        }
    )


if __name__ == "__main__":
    recording = record_demo()
    output = Path(__file__).with_name("pid-debug-v1.json")
    # One line per sample keeps the committed example compact and diffable.
    header = {k: v for k, v in recording.items() if k != "samples"}
    fields = [f'  "{k}": {json.dumps(v, allow_nan=False)}' for k, v in header.items()]
    rows = [json.dumps(s, allow_nan=False) for s in recording["samples"]]
    fields.append('  "samples": [\n    ' + ",\n    ".join(rows) + "\n  ]")
    output.write_text("{\n" + ",\n".join(fields) + "\n}\n", encoding="utf-8")
