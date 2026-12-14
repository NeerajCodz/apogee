# Flight replay

Inspect a local [v1 recording](../../docs/telemetry/v1.md) in Three.js. The
viewer reads recorded poses and outcomes. MuJoCo remains the authority for
physics, contact and classification. Training and evaluation can run
independently of this app.

## Run locally

With Node 22 and pnpm 10.28.2, run from the repository root.

```sh
cd apps/viewer
pnpm install --frozen-lockfile
pnpm test
pnpm build
python -m http.server 8080 --bind 127.0.0.1 --directory dist
```

Open [the local viewer](http://127.0.0.1:8080/). Any static HTTP server can
serve `dist/`. The build copies the pinned Three.js modules, license and
[synthetic fixture](../../tests/fixtures/telemetry/landing-v1.json). No
network requests to external services are needed to replay a file.

- **Open JSON** reads the selected file locally. The viewer accepts up to
  16 MiB with position components within ±10,000 m to preserve display
  precision. Invalid input displays an error and keeps the previous replay.
- **Play** advances in recording seconds at the selected speed. The short
  synthetic fixture starts at 0.025× so its 0.1 s span lasts four seconds.
  Local files default to 1×. **Pause** holds the current pose. Drag the
  timeline or use its arrow keys to pause and seek. **Reset** returns to
  the first timestamp. Drag the scene to orbit, scroll to zoom, and use
  **Reset view** to reframe the entire path.
- At the last sample playback stops and shows the recorded outcome or
  `incomplete` for a null outcome. **Replay** starts over. A single sample
  displays a fixed pose with playback disabled.

## Geometry and timing

One scene unit is one metre. The XYZ readout and compass use world axes,
with +Z up. The viewer maps world and local vectors to `(x, z, -y)` and
maps `[w, x, y, z]` rotations to Three.js `(x, z, -y, w)`. The rocket origin
is its centre of mass. The cylinder, four spherical feet and pad match
[the model](../../assets/mujoco/rocket_landing.xml). The pad pose refers to
its top centre. The orange stripe marks local +X. Struts, rings and the
1 m grid are visual guides. The outer grid follows the pad, 5 cm below
its surface. The synthetic fixture's final centre height is 0.5 m, so the
model visibly intersects the pad. The viewer preserves the recorded pose
and outcome even where they disagree with the model geometry.

The turquoise line joins the recorded positions. A binary search locates
the samples bracketing each timestamp. Even across gaps, the display
interpolates positions linearly and unit rotations along the shortest arc.
Commands stay fixed until the next timestamp. All interpolation acts on
copies. No missing physics states or outcomes are inferred. Throttle shows
`(command + 1) / 2` as a percentage when an action is available.

WebGL 2 supplies depth testing. Without it the same Three.js scene uses
software SVG projection, which can be slower on long tracks and approximates
occlusion. Node tests verify the fixture, transforms, geometry, timeline,
interpolation and malformed input without requiring a display. For a visual
smoke check, confirm the initial world position is (1, 0, 3) m, scrub to
0.050 s to see the stripe rotate 90° around world Z and confirm that the
final sample shows `landed` at 0.100 s. Check that replay and reset both
return to the initial pose.
