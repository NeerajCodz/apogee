# Codex cloud environment

This guide describes a proposed setup. It does not create a Codex cloud environment, and it is not evidence that the configuration has passed in Codex cloud.

## Settings

- Repository: `NeerajCodz/apogee`; environment name: `APOGEE`.
- Universal image, Python 3.12, Node.js 22; enable internet access during setup.
- Use uv for Python and pnpm for the future viewer. Configure the viewer's pinned pnpm version when a Node workspace exists.
- Run `bash scripts/codex-setup.sh` as the setup script. This Debian/Ubuntu script installs the Linux graphics and build libraries and the project Python extras. If a `uv.lock` exists it uses `uv sync --locked`; otherwise the resolution is not reproducible. A root pnpm lockfile triggers a frozen install and requires pnpm to already be available.

Set these environment variables in Codex environment settings, before Python or any graphics library is imported:

```env
MUJOCO_GL=osmesa
PYOPENGL_PLATFORM=osmesa
PYTHONUNBUFFERED=1
CUDA_VISIBLE_DEVICES=
```

OSMesa is for optional offscreen rendering; simulation and CPU training must not depend on a renderer. `CUDA_VISIBLE_DEVICES` hides CUDA devices from compatible runtimes, but the training command must also explicitly choose the CPU. Linux software rendering requires the OSMesa system library.

## Verification

After setup, record the image version, commit, Python/Node/uv/pnpm versions, operating system and CPU. Run the repository's tests and an actual MuJoCo offscreen frame smoke test once those tests exist. A successful import alone is not proof that rendering or training works. Keep cloud setup evidence unverified until run on the actual cloud host.

For local GPU experimentation, use a separate environment and explicitly choose a supported device; do not carry CPU-only settings over unintentionally.
