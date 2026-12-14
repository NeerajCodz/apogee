"""Small headless checks for the development dependencies, not the rocket model."""

import numpy as np


def test_packages_import_on_cpu():
    import gymnasium
    import mujoco
    import stable_baselines3  # noqa: F401
    import torch

    import apogee  # noqa: F401

    assert gymnasium.__version__
    assert mujoco.__version__
    assert torch.empty(1, device="cpu").device.type == "cpu"


def test_mujoco_steps_without_rendering():
    import mujoco

    model = mujoco.MjModel.from_xml_string(
        """
        <mujoco>
          <option timestep="0.01" gravity="0 0 -9.81"/>
          <worldbody>
            <body pos="0 0 2">
              <freejoint/>
              <geom type="sphere" size="0.1" mass="1"/>
            </body>
          </worldbody>
        </mujoco>
        """
    )
    data = mujoco.MjData(model)
    z_initial = data.qpos[2]
    for _ in range(10):
        mujoco.mj_step(model, data)
    assert np.isfinite(data.qpos).all()
    assert data.qpos[2] < z_initial
    assert np.isclose(data.time, 0.1)
