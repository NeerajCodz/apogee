"""Optional, CPU-only RGB rendering for the APOGEE landing scene.

On Linux, install the sim extra and libosmesa6. In a fresh process, before
importing MuJoCo, PyOpenGL or apogee.envs, call load_osmesa(). Alternatively set
both MUJOCO_GL=osmesa and PYOPENGL_PLATFORM=osmesa before starting Python.
Importing this module alone does not select a graphics backend.

    from apogee.simulation.offscreen import load_osmesa, rgb_frames

    mj = load_osmesa()
    model = mj.MjModel.from_xml_path("assets/mujoco/rocket_landing.xml")
    data = mj.MjData(model)
    mj.mj_forward(model, data)
    with rgb_frames(model, width=320, height=240) as render:
        image = render(data)  # independent uint8 RGB array, shape (240, 320, 3)

The context owns the renderer only. Use matching model/data on one thread,
refreshing the scene state with mj_forward after edits. The fixed camera covers
the pad and initial descent region. It does not track departures. Frame sizes
are deterministic, but exact pixels can vary with Mesa and driver versions.
Run APOGEE_TEST_OSMESA=1 python -m pytest tests/simulation/test_offscreen.py
for the real backend check in addition to the display-independent checks.
"""

import os
import sys
from contextlib import contextmanager

_SETUP = (
    "OSMesa rendering requires the sim extra and libosmesa6 on Linux. "
    "Start a fresh process with MUJOCO_GL=osmesa and PYOPENGL_PLATFORM=osmesa."
)


def load_osmesa():
    """Select software rendering before importing MuJoCo. Never fall back to GLFW."""
    for key, module in (("MUJOCO_GL", "mujoco"), ("PYOPENGL_PLATFORM", "OpenGL")):
        value = os.environ.get(key)
        if value != "osmesa" and (value or module in sys.modules):
            raise RuntimeError(f"Conflicting or late {key} setting. {_SETUP}")
    os.environ.update(MUJOCO_GL="osmesa", PYOPENGL_PLATFORM="osmesa")
    try:
        import mujoco
        from OpenGL import osmesa

        # PyOpenGL can import without loading the native library.
        if not osmesa.OSMesaCreateContextExt:
            raise ImportError("OSMesaCreateContextExt is unavailable")
    except (ImportError, AttributeError, OSError, RuntimeError) as exc:
        raise RuntimeError(f"{_SETUP} {exc}") from exc
    if getattr(mujoco, "GLContext", None) is None or (
        mujoco.GLContext.__module__ != "mujoco.osmesa"
    ):
        raise RuntimeError(_SETUP)
    return mujoco


@contextmanager
def rgb_frames(model, *, width=320, height=240):
    """Yield a callable rendering the current MjData without stepping physics."""
    if any(type(n) is not int or n <= 0 for n in (width, height)):
        raise ValueError("width and height must be positive integer pixels")
    mj = load_osmesa()
    from OpenGL.error import Error as OpenGLError

    camera = mj.MjvCamera()
    camera.lookat[:] = (0, 0, 2.65)
    camera.azimuth, camera.elevation, camera.distance = 115, -15, 10
    try:
        renderer = mj.Renderer(model, width=width, height=height)
    except (
        ImportError,
        AttributeError,
        OSError,
        RuntimeError,
        OpenGLError,
        mj.FatalError,
    ) as exc:
        raise RuntimeError(f"{_SETUP} {exc}") from exc

    with renderer:

        def render(data):
            renderer.update_scene(data, camera=camera)
            # Brighten only the visualization copy of the dim default headlight.
            if renderer.scene.nlight and renderer.scene.lights[0].headlight:
                renderer.scene.lights[0].ambient[:] = (0.48, 0.51, 0.55)
                renderer.scene.lights[0].diffuse[:] = (0.60, 0.59, 0.55)
            return renderer.render()

        yield render
