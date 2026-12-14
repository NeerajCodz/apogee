"""Check the graphics boundary independently of the main process's GL backend."""

import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from apogee.simulation.offscreen import load_osmesa, rgb_frames


@pytest.mark.parametrize("size", [0, -1, 4.5, True, float("nan")])
def test_bad_dimensions_before_gl_setup(size):
    with pytest.raises(ValueError, match="pixels"), rgb_frames(None, width=size):
        pass


@pytest.mark.parametrize("key", ["MUJOCO_GL", "PYOPENGL_PLATFORM"])
def test_do_not_override_backend(monkeypatch, key):
    monkeypatch.setenv("MUJOCO_GL", "osmesa")
    monkeypatch.setenv("PYOPENGL_PLATFORM", "osmesa")
    monkeypatch.setenv(key, "egl")
    with pytest.raises(RuntimeError, match=key):
        load_osmesa()
    assert os.environ[key] == "egl"


def test_unavailable_backend_explains_setup(monkeypatch):
    monkeypatch.setenv("MUJOCO_GL", "osmesa")
    monkeypatch.setenv("PYOPENGL_PLATFORM", "osmesa")
    monkeypatch.setitem(sys.modules, "mujoco", None)
    with pytest.raises(RuntimeError, match="libosmesa6"):
        load_osmesa()


def test_missing_native_library_despite_python_bindings(monkeypatch):
    monkeypatch.setenv("MUJOCO_GL", "osmesa")
    monkeypatch.setenv("PYOPENGL_PLATFORM", "osmesa")
    monkeypatch.setitem(sys.modules, "mujoco", SimpleNamespace())
    bindings = SimpleNamespace(osmesa=SimpleNamespace(OSMesaCreateContextExt=None))
    monkeypatch.setitem(sys.modules, "OpenGL", bindings)
    with pytest.raises(RuntimeError, match="libosmesa6.*OSMesaCreateContextExt"):
        load_osmesa()


@pytest.mark.skipif(os.getenv("APOGEE_TEST_OSMESA") != "1", reason="opt-in OSMesa")
def test_headless_rgb_lifecycle():
    env = os.environ.copy()
    for key in ("DISPLAY", "MUJOCO_GL", "PYOPENGL_PLATFORM"):
        env.pop(key, None)
    subprocess.run(
        [
            sys.executable,
            "-c",
            """
import sys
from apogee.simulation.offscreen import load_osmesa, rgb_frames
assert "mujoco" not in sys.modules
mj = load_osmesa()
model = mj.MjModel.from_xml_path("assets/mujoco/rocket_landing.xml")
data = mj.MjData(model)
mj.mj_forward(model, data)
for _ in range(2):
    with rgb_frames(model, width=160, height=120) as render:
        image = render(data)
        assert image.shape == (120, 160, 3)
        assert image.dtype.name == "uint8" and image.max() > image.min()
        assert data.time == 0
    try:
        render(data)
    except RuntimeError:
        pass
    else:
        raise AssertionError("renderer remained usable outside its context")
""",
        ],
        env=env,
        cwd=Path(__file__).resolve().parents[2],
        check=True,
        timeout=30,
    )
