"""Exercise the real setup script without network, package changes or sudo."""

import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

SETUP = Path(__file__).resolve().parents[1] / "scripts" / "codex-setup.sh"
STUB = r"""#!/bin/bash
set -eu
cmd=${0##*/}
echo "$cmd $*" >> "$LOG"
case "$cmd" in
    node) echo "${NODE_VERSION:-v22.1.0}" ;;
    dpkg-query) echo "${OSMESA_STATUS:-install ok installed}" ;;
    uv)
        if [[ "$1" == --version ]]; then echo "uv 0.13.13 (test)"; fi
        if [[ "$1" == sync ]]; then exit "${SYNC_STATUS:-0}"; fi ;;
    pnpm)
        if [[ "$1" == --version ]]; then echo "${PNPM_VERSION:-10.28.2}"; fi
        if [[ "$*" == *install* ]]; then exit "${INSTALL_STATUS:-0}"; fi ;;
    python3.12|python)
        [[ "$MUJOCO_GL" == osmesa && "$PYOPENGL_PLATFORM" == osmesa ]]
        [[ -z "${DISPLAY+x}" && -z "$CUDA_VISIBLE_DEVICES" && "$PYTHONUNBUFFERED" == 1 ]] ;;
esac
"""


@unittest.skipUnless(sys.platform == "linux", "Linux setup script")
class TestCodexSetup(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.script = self.root / "scripts" / SETUP.name
        self.script.parent.mkdir()
        shutil.copyfile(SETUP, self.script)
        self.bin = self.root / ".venv" / "bin"
        self.bin.mkdir(parents=True)
        for name in ("uname", "dirname"):
            (self.bin / name).symlink_to(shutil.which(name))
        tools = "node corepack pnpm dpkg-query sudo apt-get uv python3.12 python"
        for name in tools.split():
            exe = self.bin / name
            exe.write_text(STUB)
            exe.chmod(0o755)
        self.lock = self.root / "uv.lock"
        self.lock.write_text("fixture")

    def viewer(self):
        folder = self.root / "apps/viewer"
        folder.mkdir(parents=True)
        (folder / "package.json").write_text("{}")
        return folder / "pnpm-lock.yaml"

    def run_setup(self, status=0, *, args=(), **settings):
        log = self.root / "calls"
        log.write_text("")
        env = dict(PATH=str(self.bin), HOME=str(self.root), LOG=str(log), **settings)
        env.update(DISPLAY=":1", CUDA_VISIBLE_DEVICES="0", MUJOCO_GL="egl")
        result = subprocess.run(
            ["/bin/bash", self.script, *args],
            check=False,
            env=env,
            text=True,
            capture_output=True,
        )
        self.assertEqual(result.returncode, status, result.stderr)
        return log.read_text()

    def test_headless_locked_sync_without_frontend(self):
        for tool in ("node", "corepack", "pnpm"):
            (self.bin / tool).unlink()
        calls = self.run_setup()
        self.assertIn(
            "uv sync --locked --python python3.12 --extra sim --extra train --extra dev",
            calls,
        )
        self.assertNotIn("corepack", calls)
        self.assertIn("python -m pytest -q tests/test_tooling_smoke.py", calls)
        self.assertNotIn("apt-get", calls)
        self.assertNotIn("pnpm install", calls)

    def test_missing_library_and_locked_frontend(self):
        (self.root / "pnpm-lock.yaml").touch()
        calls = self.run_setup(OSMESA_STATUS="absent")
        self.assertIn("apt-get install -y --no-install-recommends libosmesa6", calls)
        self.assertIn("pnpm install --frozen-lockfile", calls)

    def test_viewer_and_root_use_their_own_locks(self):
        self.viewer().write_text("fixture")
        calls = self.run_setup()
        self.assertIn("corepack prepare pnpm@10.28.2 --activate", calls)
        self.assertIn("pnpm --dir apps/viewer install --frozen-lockfile", calls)
        self.assertNotIn("pnpm install", calls)
        (self.root / "pnpm-lock.yaml").write_text("fixture")
        self.assertEqual(self.run_setup().count("install --frozen-lockfile"), 2)

    def test_missing_or_empty_viewer_lock_stops_before_setup(self):
        lock = self.viewer()
        self.assertEqual(self.run_setup(1), "")
        lock.touch()
        self.assertEqual(self.run_setup(1), "")

    def test_failed_frozen_install_stops_before_smoke(self):
        self.viewer().write_text("fixture")
        self.assertNotIn("pytest", self.run_setup(9, INSTALL_STATUS="9"))

    def test_skip_frontend_with_viewer_and_root(self):
        self.viewer()
        (self.root / "pnpm-lock.yaml").write_text("fixture")
        for tool in ("node", "corepack", "pnpm"):
            (self.bin / tool).unlink()
        calls = self.run_setup(args=("--no-frontend",))
        self.assertIn("uv sync --locked", calls)
        self.assertIn("python -m pytest", calls)
        self.assertEqual(self.run_setup(1, args=("--wrong",)), "")
        self.assertEqual(self.run_setup(1, args=("--no-frontend", "extra")), "")

    def test_bootstrap_when_uv_is_missing(self):
        tools = self.root / ".local/share/apogee/uv-0.13.13/bin"
        tools.mkdir(parents=True)
        (tools / "python").symlink_to(self.bin / "python")
        (self.bin / "uv").rename(tools / "uv")
        calls = self.run_setup()
        self.assertIn("python -m pip install uv==0.13.13", calls)
        self.assertIn("uv sync --locked", calls)

    def test_failed_sync_stops_before_smoke(self):
        self.assertNotIn("pytest", self.run_setup(7, SYNC_STATUS="7"))

    def test_wrong_tool_versions(self):
        self.viewer().write_text("fixture")
        self.assertNotIn("uv sync", self.run_setup(1, NODE_VERSION="v24.0.0"))
        self.assertNotIn("pytest", self.run_setup(1, PNPM_VERSION="10.28.20"))

    def test_missing_lock_fails_before_installation(self):
        self.lock.unlink()
        self.assertEqual(self.run_setup(1), "")
