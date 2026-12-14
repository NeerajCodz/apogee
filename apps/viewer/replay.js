import { Quaternion, Vector3 } from 'three';

const outcomes = ['landed', 'crashed', 'out_of_bounds', 'timeout'];

function check(test, message) {
  if (!test) throw new TypeError(message);
}

function fields(obj, keys, path) {
  check(obj && typeof obj === 'object' && !Array.isArray(obj) &&
    Object.keys(obj).length === keys.length && keys.every(k => Object.hasOwn(obj, k)),
    path + ' must contain exactly ' + keys.join(', '));
}

function vector(v, n, path) {
  check(Array.isArray(v) && v.length === n && Array.from(v).every(Number.isFinite),
    path + ' must have ' + n + ' finite numbers');
}

function pose(value, path) {
  fields(value, ['position_m', 'orientation_wxyz'], path);
  vector(value.position_m, 3, path + '.position_m');
  vector(value.orientation_wxyz, 4, path + '.orientation_wxyz');
  check(Math.abs(Math.hypot(...value.orientation_wxyz) - 1) <= 1e-5,
    path + ' needs a unit quaternion');
  // Retain metre-scale precision in GPU float32 position buffers.
  check(value.position_m.every(v => Math.abs(v) <= 10000),
    path + ' exceeds the viewer limit of 10 km per axis');
  const [x, y, z] = value.position_m;
  const [w, i, j, k] = value.orientation_wxyz;
  // C(q) = C q C^-1 leaves the scalar unchanged and rotates the vector part.
  return {
    position: new Vector3(x, z, -y),
    rotation: new Quaternion(i, k, -j, w).normalize()
  };
}

export function recording(data) {
  fields(data, ['schema_version', 'frame', 'units', 'pad', 'samples'], 'Recording');
  check(data.schema_version === 1 && data.frame === 'world_z_up_body_z_thrust_wxyz' &&
    data.units === 'SI', 'Expected APOGEE v1 telemetry in SI units, Z up and wxyz');
  const pad = pose(data.pad, 'Pad');
  check(Array.isArray(data.samples) && data.samples.length > 0, 'No telemetry samples');
  const frames = Array.from(data.samples, (s, index) => {
    const path = 'Sample ' + (index + 1);
    fields(s, ['time_s', 'rocket', 'action', 'outcome'], path);
    check(Number.isFinite(s.time_s) && s.time_s >= 0 &&
      (!index || s.time_s > data.samples[index - 1].time_s),
      path + ' needs a nonnegative, strictly increasing timestamp');
    if (s.action !== null) {
      vector(s.action, 4, path + '.action');
      check(s.action.every(a => Math.abs(a) <= 1), path + ' action outside [-1, 1]');
    }
    check(s.outcome === null ||
      (index === data.samples.length - 1 && outcomes.includes(s.outcome)),
      path + ' has an invalid or premature outcome');
    return {
      ...pose(s.rocket, path + '.rocket'),
      time: s.time_s,
      action: s.action?.slice() ?? null,
      outcome: s.outcome
    };
  });
  return { pad, frames, start: frames[0].time, end: frames.at(-1).time };
}

// Hold discrete fields until the next timestamp, even across uneven intervals.
export function atTime({ frames, start, end }, time) {
  check(Number.isFinite(time), 'Time must be finite');
  time = Math.max(start, Math.min(end, time));
  let lo = 0;
  let hi = frames.length;
  while (lo + 1 < hi) {
    const mid = Math.floor((lo + hi) / 2);
    if (frames[mid].time <= time) lo = mid;
    else hi = mid;
  }
  const a = frames[lo];
  const b = frames[hi] ?? a;
  const t = a === b ? 0 : (time - a.time) / (b.time - a.time);
  return {
    index: lo, time,
    position: a.position.clone().lerp(b.position, t),
    rotation: a.rotation.clone().slerp(b.rotation, t),
    action: a.action?.slice() ?? null,
    status: time === end ? a.outcome ?? 'incomplete' : 'in progress'
  };
}
