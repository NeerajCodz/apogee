import { Quaternion, Vector3 } from 'three';

const outcomes = ['landed', 'crashed', 'out_of_bounds', 'timeout'];

const V2_PHYSICS_SCALARS = [
  'mass_kg',
  'propellant_kg',
  'propellant_fraction',
  'lox_fraction',
  'fuel_fraction',
  'thrust_n',
  'dynamic_pressure_pa',
  'air_density_kgm3',
  'mach',
  'nozzle_temp_k',
  'leg_deploy',
  'ground_contact_n'
];

const V2_PHYSICS_VECTORS = {
  com_body_m: 3,
  cop_body_m: 3,
  inertia_diag_kgm2: 3,
  thrust_vector_world_n: 3,
  gimbal_rad: 2,
  rcs_torque_body_nm: 3,
  wind_world_mps: 3,
  drag_world_n: 3,
  gravity_world_mps2: 3
};

function check(test, message) {
  if (!test) throw new TypeError(message);
}

function isPlainObject(obj) {
  return Boolean(obj && typeof obj === 'object' && !Array.isArray(obj));
}

function fields(obj, keys, path) {
  check(
    isPlainObject(obj) &&
    Object.keys(obj).length === keys.length &&
    keys.every(k => Object.hasOwn(obj, k)),
    path + ' must contain exactly ' + keys.join(', ')
  );
}

function hasRequiredFields(obj, keys, path) {
  check(
    isPlainObject(obj) && keys.every(k => Object.hasOwn(obj, k)),
    path + ' must contain required fields: ' + keys.join(', ')
  );
}

function vector(v, n, path) {
  check(
    Array.isArray(v) && v.length === n && Array.from(v).every(Number.isFinite),
    path + ' must have ' + n + ' finite numbers'
  );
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

function parsePhysicsV2(phys, path) {
  check(isPlainObject(phys), path + ' must be an object');
  const out = {};
  for (const key of V2_PHYSICS_SCALARS) {
    check(Object.hasOwn(phys, key) && Number.isFinite(phys[key]),
      `${path}.${key} must be a finite number`);
    out[key] = phys[key];
  }
  for (const [key, len] of Object.entries(V2_PHYSICS_VECTORS)) {
    check(Object.hasOwn(phys, key), `${path}.${key} is required`);
    vector(phys[key], len, `${path}.${key}`);
    out[key] = phys[key].slice();
  }
  // Optional Phase 2 engineering telemetry fields (backward compatible)
  for (const optScalar of ['hull_temp_k', 'g_load', 'stress_ratio']) {
    if (Object.hasOwn(phys, optScalar) && Number.isFinite(phys[optScalar])) {
      out[optScalar] = phys[optScalar];
    }
  }
  if (Object.hasOwn(phys, 'slosh_xy_m') && Array.isArray(phys.slosh_xy_m) && phys.slosh_xy_m.length === 2) {
    out.slosh_xy_m = phys.slosh_xy_m.slice();
  }
  if (Object.hasOwn(phys, 'engine_health') && Array.isArray(phys.engine_health)) {
    out.engine_health = phys.engine_health.slice();
  }
  return out;
}

function lerpPhysics(a, b, t) {
  if (!a) return null;
  if (!b || t <= 0) return structuredClone(a);
  if (t >= 1) return structuredClone(b);
  const out = {};
  for (const key of V2_PHYSICS_SCALARS) {
    out[key] = a[key] + (b[key] - a[key]) * t;
  }
  for (const [key, len] of Object.entries(V2_PHYSICS_VECTORS)) {
    const arr = new Array(len);
    for (let i = 0; i < len; i++) {
      arr[i] = a[key][i] + (b[key][i] - a[key][i]) * t;
    }
    out[key] = arr;
  }
  for (const optScalar of ['hull_temp_k', 'g_load', 'stress_ratio']) {
    if (Number.isFinite(a[optScalar])) {
      const bv = Number.isFinite(b[optScalar]) ? b[optScalar] : a[optScalar];
      out[optScalar] = a[optScalar] + (bv - a[optScalar]) * t;
    }
  }
  if (Array.isArray(a.slosh_xy_m)) {
    const bs = Array.isArray(b.slosh_xy_m) ? b.slosh_xy_m : a.slosh_xy_m;
    out.slosh_xy_m = [
      a.slosh_xy_m[0] + (bs[0] - a.slosh_xy_m[0]) * t,
      a.slosh_xy_m[1] + (bs[1] - a.slosh_xy_m[1]) * t
    ];
  }
  if (Array.isArray(a.engine_health)) {
    out.engine_health = a.engine_health.slice();
  }
  return out;
}

export function parseSampleV2(sample, path = 'Sample') {
  hasRequiredFields(sample, ['time_s', 'rocket', 'action', 'outcome', 'physics'], path);
  check(Number.isFinite(sample.time_s) && sample.time_s >= 0,
    path + ' needs a nonnegative finite timestamp');
  if (sample.action !== null) {
    vector(sample.action, 4, path + '.action');
    check(sample.action.every(a => Math.abs(a) <= 1.0001), path + ' action outside [-1, 1]');
  }
  check(sample.outcome === null || outcomes.includes(sample.outcome),
    path + ' has an invalid outcome');
  const parsed = {
    ...pose(sample.rocket, path + '.rocket'),
    time: sample.time_s,
    action: sample.action?.slice() ?? null,
    outcome: sample.outcome,
    status: sample.outcome ?? 'in progress',
    physics: parsePhysicsV2(sample.physics, path + '.physics')
  };
  if (sample.pad && isPlainObject(sample.pad)) {
    parsed.pad = pose(sample.pad, path + '.pad');
  }
  return parsed;
}

export function recording(data) {
  check(isPlainObject(data), 'Recording must be a JSON object');
  if (data.schema_version === 2) {
    hasRequiredFields(
      data,
      ['schema_version', 'frame', 'units', 'pad', 'vehicle', 'environment', 'samples'],
      'Recording v2'
    );
    check(
      data.frame === 'world_z_up_body_z_thrust_wxyz' && data.units === 'SI',
      'Expected APOGEE v2 telemetry in SI units, Z up and wxyz'
    );
    hasRequiredFields(
      data.vehicle,
      ['material_preset', 'hull_length_m', 'hull_radius_m', 'dry_mass_kg', 'max_propellant_kg', 'max_thrust_n'],
      'Recording v2 vehicle'
    );
    hasRequiredFields(data.environment, ['planet'], 'Recording v2 environment');
    const envGrav = data.environment.gravity_surface_mps2 ?? data.environment.gravity_mps2;
    check(Number.isFinite(envGrav) && envGrav > 0, 'Recording v2 environment needs positive gravity');
    const pad = pose(data.pad, 'Pad');
    check(Array.isArray(data.samples) && data.samples.length > 0, 'No telemetry samples');
    const frames = Array.from(data.samples, (s, index) => {
      const path = 'Sample ' + (index + 1);
      check(
        Number.isFinite(s?.time_s) && s.time_s >= 0 && (!index || s.time_s > data.samples[index - 1].time_s),
        path + ' needs a nonnegative, strictly increasing timestamp'
      );
      check(
        s.outcome === null || (index === data.samples.length - 1 && outcomes.includes(s.outcome)),
        path + ' has an invalid or premature outcome'
      );
      return parseSampleV2(s, path);
    });
    return {
      schemaVersion: 2,
      pad,
      vehicle: structuredClone(data.vehicle),
      environment: structuredClone(data.environment),
      frames,
      start: frames[0].time,
      end: frames.at(-1).time
    };
  }

  // Strict APOGEE v1 contract (unchanged)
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
  return { schemaVersion: 1, pad, frames, start: frames[0].time, end: frames.at(-1).time };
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
  const frame = {
    index: lo,
    time,
    position: a.position.clone().lerp(b.position, t),
    rotation: a.rotation.clone().slerp(b.rotation, t),
    action: a.action?.slice() ?? null,
    status: time === end ? a.outcome ?? 'incomplete' : 'in progress'
  };
  if (a.physics) {
    frame.physics = lerpPhysics(a.physics, b.physics ?? a.physics, t);
  }
  if (a.pad) {
    const bp = b.pad ?? a.pad;
    frame.pad = {
      position: a.pad.position.clone().lerp(bp.position, t),
      rotation: a.pad.rotation.clone().slerp(bp.rotation, t)
    };
  }
  return frame;
}
