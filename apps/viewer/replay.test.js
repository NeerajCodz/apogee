import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import test from 'node:test';
import { Vector3 } from 'three';
import { recording, atTime } from './replay.js';
import { createScene } from './scene.js';

const fixture = () => JSON.parse(readFileSync(
  new URL('../../tests/fixtures/telemetry/landing-v1.json', import.meta.url), 'utf8'));

function near(v, expected) {
  assert.ok(v.distanceTo(new Vector3(...expected)) < 1e-8, v.toArray().join(' '));
}

test('fixture poses reach the scene in metres, with body +X rotating toward world +Y', () => {
  const data = fixture();
  const original = structuredClone(data);
  const replay = recording(data);
  const view = createScene();
  view.load(replay);
  view.show(atTime(replay, 0.05));
  near(view.rocket.position, [1, 2.9, 0]);
  near(new Vector3(1, 0, 0).applyQuaternion(view.rocket.quaternion), [0, 0, -1]);
  const body = view.rocket.getObjectByName('rocket_body').geometry.parameters;
  assert.equal(body.height, 2);
  assert.equal(body.radiusTop, 0.25);
  const feet = view.rocket.children.filter(x => x.name === 'foot');
  assert.equal(feet.length, 4);
  for (const foot of feet) {
    assert.equal(foot.position.y, -1.1);
    assert.equal(Math.hypot(foot.position.x, foot.position.z), 0.45);
    assert.equal(foot.geometry.parameters.radius, 0.1);
  }
  const pad = view.pad.getObjectByName('pad');
  const { width, depth, height } = pad.geometry.parameters;
  assert.deepEqual([width, depth, height, pad.position.y], [10, 10, 0.05, -0.025]);
  assert.deepEqual(data, original);
});

test('pad conversion includes signed mixed-axis orientation and translation', () => {
  const data = fixture();
  data.pad.position_m = [1, 2, 3];
  data.pad.orientation_wxyz = [0.5, -0.5, 0.5, -0.5];
  const view = createScene();
  view.load(recording(data));
  near(view.pad.position, [1, 3, -2]);
  assert.deepEqual(view.pad.quaternion.toArray(), [-0.5, -0.5, -0.5, 0.5]);
});

test('nonzero starts, uneven gaps, held commands and clamped endpoints', () => {
  const data = fixture();
  data.samples.forEach((s, i) => { s.time_s = [8, 10, 50][i]; });
  const replay = recording(data);
  assert.equal(atTime(replay, -1).time, 8);
  const mid = atTime(replay, 30);
  assert.equal(mid.index, 1);
  near(mid.position, [0.5, 1.7, 0]);
  assert.deepEqual(mid.action, [0.1, 0, 0, 0]);
  assert.equal(mid.status, 'in progress');
  assert.equal(atTime(replay, 10).index, 1);
  assert.equal(atTime(replay, 50).action, null);
  assert.equal(atTime(replay, 51).status, 'landed');
  assert.equal(atTime(replay, 51).time, 50);
  assert.throws(() => atTime(replay, NaN), /finite/);
});

test('shortest quaternion interpolation and equivalent opposite signs', () => {
  const data = fixture();
  const axis = new Vector3(1, 0, 0);
  const half = Math.SQRT1_2;
  data.samples[1].rocket.orientation_wxyz = [-half, 0, 0, -half];
  const mid = atTime(recording(data), 0.025);
  near(axis.clone().applyQuaternion(mid.rotation), [half, 0, -half]);
  data.samples[1].rocket.orientation_wxyz = [-1, 0, 0, 0];
  near(axis.applyQuaternion(atTime(recording(data), 0.025).rotation), [1, 0, 0]);
});

test('single incomplete sample and independent playback snapshots', () => {
  const data = fixture();
  data.samples.length = 1;
  const replay = recording(data);
  const first = atTime(replay, 0);
  first.action[0] = 1;
  first.position.x = 9;
  first.rotation.w = -1;
  const last = atTime(replay, 1);
  assert.equal(last.status, 'incomplete');
  assert.equal(last.action[0], 0);
  assert.equal(last.rotation.w, 1);
  near(last.position, [1, 3, 0]);
  assert.equal(data.samples[0].action[0], 0);
});

test('reject invalid and unsupported recordings before rendering', () => {
  for (const change of [
    r => { r.schema_version = 2; },
    r => { r.frame = 'unknown'; },
    r => { r.units = 'cm'; },
    r => { r.pad.extra = true; },
    r => { r.samples = []; },
    r => { r.samples[1].time_s = 0; },
    r => { r.samples[1].time_s = -1; },
    r => { r.samples[1].time_s = Infinity; },
    r => { r.samples[1].rocket.position_m = [1, 2, NaN]; },
    r => { r.pad.orientation_wxyz = [1, 0, 0, 1]; },
    r => { r.samples[0].action = [0, 0, 0, false]; },
    r => { r.samples[0].action = [-2, 0, 0, 0]; },
    r => { r.samples[0].outcome = 'landed'; },
    r => { r.samples[2].outcome = 'unknown'; },
    r => { delete r.samples[0].action; }
  ]) {
    const data = fixture();
    change(data);
    assert.throws(() => recording(data), TypeError, change.toString());
  }
});

test('bundled PID episode reaches its recorded touchdown at pad height', () => {
  const data = JSON.parse(readFileSync(new URL('./pid-debug-v1.json', import.meta.url), 'utf8'));
  const replay = recording(data);
  const view = createScene();
  view.load(replay);
  assert.equal(replay.start, 0);
  assert.equal(replay.frames.length, 71);
  assert.ok(Math.abs(replay.end - 3.5) < 1e-8);
  near(replay.frames[0].position, [0, 3, 0]);
  for (const [i, frame] of replay.frames.entries()) {
    assert.ok(Math.abs(frame.time - i * 0.05) < 1e-8);
    assert.equal(frame.action === null, i === replay.frames.length - 1);
  }
  assert.equal(atTime(replay, replay.end - 0.001).status, 'in progress');
  const final = atTime(replay, replay.end);
  assert.equal(final.status, 'landed');
  view.show(final);
  const feet = view.rocket.children.filter(part => part.name === 'foot');
  assert.equal(feet.length, 4);
  for (const foot of feet) {
    // The soft MuJoCo contact model permits a small amount of compression.
    const bottom = foot.getWorldPosition(new Vector3()).y - foot.geometry.parameters.radius;
    assert.ok(Math.abs(bottom - view.pad.position.y) < 0.001);
  }
});
