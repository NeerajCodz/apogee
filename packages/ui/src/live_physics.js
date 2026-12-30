// Standalone realistic 6-DOF Rocket Physics Engine, Material/Mass/CoM/Inertia Solver,
// Aerodynamic Wind-Tunnel Analyzer, and Physics-Aware Autopilot (pure JS, Telemetry v2 compliant).

export const PLANET_PRESETS = {
  earth: {
    id: 'earth',
    label: 'Earth',
    g0: 9.80665,
    radius_m: 6371000,
    rho0: 1.225,
    scale_height_m: 8500,
    temp0_k: 288.15,
    pressure0_pa: 101325,
    gamma: 1.4,
    r_gas: 287.05
  },
  mars: {
    id: 'mars',
    label: 'Mars',
    g0: 3.72076,
    radius_m: 3389500,
    rho0: 0.020,
    scale_height_m: 11100,
    temp0_k: 210.0,
    pressure0_pa: 610,
    gamma: 1.29,
    r_gas: 188.92
  },
  moon: {
    id: 'moon',
    label: 'Moon',
    g0: 1.625,
    radius_m: 1737400,
    rho0: 0.0,
    scale_height_m: 1.0,
    temp0_k: 250.0,
    pressure0_pa: 0.0,
    gamma: 1.4,
    r_gas: 287.05
  }
};

export const MATERIAL_SPECS = {
  al_li_2195: {
    id: 'al_li_2195',
    label: 'Al-Li 2195 Alloy',
    density_kgm3: 2710,
    wall_thickness_m: 0.0055,
    max_thrust_n: 75000
  },
  steel_304l: {
    id: 'steel_304l',
    label: '304L Stainless Steel',
    density_kgm3: 8000,
    wall_thickness_m: 0.0042,
    max_thrust_n: 98000
  },
  carbon_composite: {
    id: 'carbon_composite',
    label: 'Carbon Composite',
    density_kgm3: 1600,
    wall_thickness_m: 0.0062,
    max_thrust_n: 75000
  }
};

export const PROPELLANT_DENSITY = {
  lox: 1141, // kg/m^3
  rp1: 810,  // kg/m^3
  of_ratio: 2.56
};

export const VEHICLE_DEFAULTS = {
  name: 'APOGEE Mk-II',
  hull_length_m: 12.0,
  hull_radius_m: 0.6,
  nozzle_z_m: -6.75,
  foot_z_m: -7.2,
  foot_radius_m: 2.4,
  max_propellant_kg: 1800.0,
  min_throttle: 0.2,
  max_gimbal_rad: (10 * Math.PI) / 180,
  isp_sl_s: 282.0,
  isp_vac_s: 311.0
};

export const SCENARIO_PRESETS = {
  nominal: {
    label: 'Nominal Earth Descent',
    planet: 'earth',
    material_preset: 'al_li_2195',
    propellant_fraction: 0.65,
    wind_speed_mps: 4.0,
    wind_dir_deg: 35,
    turbulence: 0.2,
    initial_pos_m: [6, -4, 62],
    initial_vel_mps: [-1.8, 1.2, -14.0],
    initial_tilt_deg: 4.0
  },
  crosswind: {
    label: 'High Crosswind Gusts',
    planet: 'earth',
    material_preset: 'al_li_2195',
    propellant_fraction: 0.72,
    wind_speed_mps: 13.5,
    wind_dir_deg: 65,
    turbulence: 0.75,
    initial_pos_m: [-10, 8, 72],
    initial_vel_mps: [2.4, -1.6, -15.0],
    initial_tilt_deg: 7.5
  },
  offset_approach: {
    label: 'Heavy 304L Offset Approach',
    planet: 'earth',
    material_preset: 'steel_304l',
    propellant_fraction: 0.78,
    wind_speed_mps: 6.5,
    wind_dir_deg: 120,
    turbulence: 0.35,
    initial_pos_m: [18, 12, 80],
    initial_vel_mps: [-4.2, -2.8, -16.5],
    initial_tilt_deg: 9.0
  },
  mars_landing: {
    label: 'Martian Thin-Air Entry',
    planet: 'mars',
    material_preset: 'carbon_composite',
    propellant_fraction: 0.6,
    wind_speed_mps: 11.0,
    wind_dir_deg: 210,
    turbulence: 0.45,
    initial_pos_m: [12, -10, 75],
    initial_vel_mps: [-2.5, 2.0, -14.5],
    initial_tilt_deg: 6.0
  },
  lunar_hover_slam: {
    label: 'Lunar Vacuum Touchdown',
    planet: 'moon',
    material_preset: 'carbon_composite',
    propellant_fraction: 0.52,
    wind_speed_mps: 0.0,
    wind_dir_deg: 0,
    turbulence: 0.0,
    initial_pos_m: [-14, 9, 68],
    initial_vel_mps: [2.6, -1.8, -10.5],
    initial_tilt_deg: 5.5
  }
};

function mulberry32(seed) {
  let a = (seed >>> 0) || 1;
  return () => {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function randn(rng) {
  const u1 = Math.max(1e-7, rng());
  const u2 = rng();
  return Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
}

export function computeAtmosphere(planetId = 'earth', altitudeM = 0, customGravity = null) {
  const p = PLANET_PRESETS[planetId] ?? PLANET_PRESETS.earth;
  const h = Math.max(0, altitudeM);
  const g0 = Number.isFinite(customGravity) ? customGravity : p.g0;
  const gravity_mps2 = g0 * Math.pow(p.radius_m / (p.radius_m + h), 2);
  if (p.rho0 <= 0) {
    return {
      gravity_mps2,
      density_kgm3: 0,
      pressure_pa: 0,
      temp_k: p.temp0_k,
      speed_of_sound_mps: 340.0
    };
  }
  const expFactor = Math.exp(-h / p.scale_height_m);
  const density_kgm3 = p.rho0 * expFactor;
  const pressure_pa = p.pressure0_pa * expFactor;
  const temp_k = Math.max(150, p.temp0_k - Math.min(h, 11000) * 0.0065);
  const speed_of_sound_mps = Math.sqrt(p.gamma * p.r_gas * temp_k);
  return { gravity_mps2, density_kgm3, pressure_pa, temp_k, speed_of_sound_mps };
}

export function computeMassProperties(materialPreset = 'al_li_2195', propellantFraction = 0.65) {
  const mat = MATERIAL_SPECS[materialPreset] ?? MATERIAL_SPECS.al_li_2195;
  const R = VEHICLE_DEFAULTS.hull_radius_m;
  const L = VEHICLE_DEFAULTS.hull_length_m;
  const propFrac = Math.max(0, Math.min(1, propellantFraction));

  // Cylindrical hull shell + bulkheads computed directly from real material density & geometry
  const shellVol = 2 * Math.PI * R * L * mat.wall_thickness_m;
  const domeVol = 3 * 2 * Math.PI * R * R * mat.wall_thickness_m;
  const hullMass = (shellVol + domeVol) * mat.density_kgm3;

  // Fixed aerospace hardware components with real locations & inertias
  const components = [
    { m: hullMass, z: 0.0, ixx: (hullMass * (6 * R * R + L * L)) / 12, izz: hullMass * R * R },
    { m: 145, z: 5.2, ixx: 18, izz: 24 },     // Avionics + interstage + RCS pods
    { m: 112, z: 4.8, ixx: 22, izz: 36 },     // 4 Ti-6Al-4V grid fins
    { m: 240, z: -5.6, ixx: 26, izz: 48 },    // Ti-6Al-4V octaweb thrust structure
    { m: 320, z: -6.3, ixx: 34, izz: 28 },    // Inconel-718 engine & turbopump
    { m: 260, z: -5.8, ixx: 95, izz: 140 }    // 4 carbon-fiber landing legs + hydraulics
  ];

  const dry_mass_kg = components.reduce((s, c) => s + c.m, 0);

  // Propellant split (LOX upper tank z in [0.2, 4.4], RP-1 lower tank z in [-4.4, -0.2])
  const propKg = VEHICLE_DEFAULTS.max_propellant_kg * propFrac;
  const of = PROPELLANT_DENSITY.of_ratio;
  const lox_kg = (propKg * of) / (1 + of);
  const rp1_kg = propKg / (1 + of);
  const tankArea = Math.PI * (R * 0.92) * (R * 0.92);

  const loxMaxH = 4.2;
  const loxH = Math.min(loxMaxH, lox_kg / (PROPELLANT_DENSITY.lox * tankArea));
  const loxZ = 0.2 + loxH * 0.5;

  const rp1MaxH = 4.2;
  const rp1H = Math.min(rp1MaxH, rp1_kg / (PROPELLANT_DENSITY.rp1 * tankArea));
  const rp1Z = -4.4 + rp1H * 0.5;

  if (lox_kg > 1e-6) {
    const rT = R * 0.92;
    components.push({
      m: lox_kg,
      z: loxZ,
      ixx: (lox_kg * (3 * rT * rT + loxH * loxH)) / 12,
      izz: 0.5 * lox_kg * rT * rT
    });
  }
  if (rp1_kg > 1e-6) {
    const rT = R * 0.92;
    components.push({
      m: rp1_kg,
      z: rp1Z,
      ixx: (rp1_kg * (3 * rT * rT + rp1H * rp1H)) / 12,
      izz: 0.5 * rp1_kg * rT * rT
    });
  }

  const total_mass_kg = components.reduce((s, c) => s + c.m, 0);
  const comZ = components.reduce((s, c) => s + c.m * c.z, 0) / total_mass_kg;

  // Parallel Axis Theorem: I_total = sum(I_local + m * dz^2)
  let Ixx = 0;
  let Izz = 0;
  for (const c of components) {
    const dz = c.z - comZ;
    Ixx += c.ixx + c.m * dz * dz;
    Izz += c.izz;
  }

  // Aerodynamic Center of Pressure (elevated in tail-first retro-descent by upper grid fins!)
  const copZ = 1.65;
  return {
    material_preset: mat.id,
    density_kgm3: mat.density_kgm3,
    dry_mass_kg,
    propellant_kg: propKg,
    lox_kg,
    rp1_kg,
    propellant_fraction: propFrac,
    lox_fraction: propFrac,
    fuel_fraction: propFrac,
    total_mass_kg,
    com_body_m: [0, 0, comZ],
    cop_body_m: [0, 0, copZ],
    static_margin_m: copZ - comZ,
    inertia_diag_kgm2: [Ixx, Ixx, Math.max(120, Izz)],
    max_thrust_n: mat.max_thrust_n
  };
}

export function computeWindTunnelAnalysis({
  material_preset = 'al_li_2195',
  propellant_fraction = 0.45,
  aoa_deg = 8.0,
  airspeed_mps = 48.0,
  altitude_m = 500.0,
  grid_fin_deg = 0.0,
  planet = 'earth'
} = {}) {
  const massProps = computeMassProperties(material_preset, propellant_fraction);
  const atm = computeAtmosphere(planet, altitude_m);
  const R = VEHICLE_DEFAULTS.hull_radius_m;
  const L = VEHICLE_DEFAULTS.hull_length_m;
  const areaRef = Math.PI * R * R;
  const areaSide = 2 * R * L;

  const evalAero = (deg, finDeg) => {
    const aoa = (deg * Math.PI) / 180;
    const finRad = (finDeg * Math.PI) / 180;
    const s = Math.sin(aoa);
    const c = Math.cos(aoa);
    const q = 0.5 * atm.density_kgm3 * airspeed_mps * airspeed_mps;
    const mach = airspeed_mps / Math.max(1, atm.speed_of_sound_mps);
    // Transonic wave drag bump near Mach 1
    const transonic = 1 + 0.55 * Math.exp(-Math.pow((mach - 1.05) / 0.24, 2));

    const cdAxial = (0.72 + 0.22 * Math.abs(Math.sin(finRad))) * transonic;
    const cnBody = 1.18 * (areaSide / areaRef) * Math.sin(aoa) * Math.abs(Math.sin(aoa));
    const cnFins = 2.6 * (Math.sin(aoa) + 0.65 * Math.sin(finRad));
    const cn = cnBody + cnFins;

    const dragCoeff = cdAxial * Math.abs(c) + Math.abs(cn * s) * 0.65;
    const liftCoeff = cn * c - cdAxial * s * 0.35;

    const drag_n = q * areaRef * dragCoeff;
    const lift_n = q * areaRef * liftCoeff;

    // Aerodynamic CoP shifts slightly with AoA & grid fin effectiveness
    const cop_z_m = 1.45 + 0.55 * Math.cos(aoa) + 0.35 * Math.min(1, Math.abs(finRad) * 2);
    const static_margin_m = cop_z_m - massProps.com_body_m[2];
    const normalForce = q * areaRef * cn;
    const pitching_moment_nm = -normalForce * static_margin_m;

    return { q, mach, cd: dragCoeff, cl: liftCoeff, drag_n, lift_n, cop_z_m, static_margin_m, pitching_moment_nm };
  };

  const current = evalAero(aoa_deg, grid_fin_deg);
  const polar_sweep = [];
  for (let d = -30; d <= 30; d += 3) {
    const pt = evalAero(d, grid_fin_deg);
    polar_sweep.push({
      aoa_deg: d,
      cd: pt.cd,
      cl: pt.cl,
      drag_n: pt.drag_n,
      lift_n: pt.lift_n,
      pitching_moment_nm: pt.pitching_moment_nm
    });
  }

  return {
    mass_kg: massProps.total_mass_kg,
    dry_mass_kg: massProps.dry_mass_kg,
    com_z_m: massProps.com_body_m[2],
    cop_z_m: current.cop_z_m,
    static_margin_m: current.static_margin_m,
    inertia_diag_kgm2: massProps.inertia_diag_kgm2,
    air_density_kgm3: atm.density_kgm3,
    dynamic_pressure_pa: current.q,
    mach: current.mach,
    cd: current.cd,
    cl: current.cl,
    drag_n: current.drag_n,
    lift_n: current.lift_n,
    pitching_moment_nm: current.pitching_moment_nm,
    polar_sweep
  };
}

// Quaternion helpers (w, x, y, z) in simulation frame (Z up)
function quatNorm(q) {
  const n = Math.hypot(q[0], q[1], q[2], q[3]) || 1;
  return [q[0] / n, q[1] / n, q[2] / n, q[3] / n];
}

function quatFromEulerXYZ(rx, ry, rz) {
  const cx = Math.cos(rx * 0.5), sx = Math.sin(rx * 0.5);
  const cy = Math.cos(ry * 0.5), sy = Math.sin(ry * 0.5);
  const cz = Math.cos(rz * 0.5), sz = Math.sin(rz * 0.5);
  return quatNorm([
    cx * cy * cz + sx * sy * sz,
    sx * cy * cz - cx * sy * sz,
    cx * sy * cz + sx * cy * sz,
    cx * cy * sz - sx * sy * cz
  ]);
}

function quatRotateVec(q, v) {
  const [w, qx, qy, qz] = q;
  const [vx, vy, vz] = v;
  const tx = 2 * (qy * vz - qz * vy);
  const ty = 2 * (qz * vx - qx * vz);
  const tz = 2 * (qx * vy - qy * vx);
  return [
    vx + w * tx + (qy * tz - qz * ty),
    vy + w * ty + (qz * tx - qx * tz),
    vz + w * tz + (qx * ty - qy * tx)
  ];
}

function quatInvRotateVec(q, v) {
  return quatRotateVec([q[0], -q[1], -q[2], -q[3]], v);
}

function cross3(a, b) {
  return [
    a[1] * b[2] - a[2] * b[1],
    a[2] * b[0] - a[0] * b[2],
    a[0] * b[1] - a[1] * b[0]
  ];
}

function clamp(v, lo, hi) {
  return Math.max(lo, Math.min(hi, v));
}

export function createLiveSimulation(initialConfig = {}) {
  let cfg = {
    planet: 'earth',
    gravity_mps2: null,
    material_preset: 'al_li_2195',
    propellant_fraction: 0.65,
    wind_speed_mps: 4.5,
    wind_dir_deg: 35,
    turbulence: 0.25,
    initial_pos_m: [6, -4, 62],
    initial_vel_mps: [-1.8, 1.2, -14.0],
    initial_tilt_deg: 4.5,
    seed: 42,
    policy: 'autopilot',
    ...initialConfig
  };

  let rng = mulberry32(cfg.seed);
  let state = null;
  let history = [];

  function buildVehicleMeta(massProps) {
    return {
      name: VEHICLE_DEFAULTS.name,
      material_preset: massProps.material_preset,
      hull_length_m: VEHICLE_DEFAULTS.hull_length_m,
      hull_radius_m: VEHICLE_DEFAULTS.hull_radius_m,
      nozzle_z_m: VEHICLE_DEFAULTS.nozzle_z_m,
      foot_z_m: VEHICLE_DEFAULTS.foot_z_m,
      foot_radius_m: VEHICLE_DEFAULTS.foot_radius_m,
      dry_mass_kg: massProps.dry_mass_kg,
      max_propellant_kg: VEHICLE_DEFAULTS.max_propellant_kg,
      max_thrust_n: massProps.max_thrust_n
    };
  }

  function buildEnvMeta() {
    const p = PLANET_PRESETS[cfg.planet] ?? PLANET_PRESETS.earth;
    const rad = (cfg.wind_dir_deg * Math.PI) / 180;
    const gSurf = Number.isFinite(cfg.gravity_mps2) ? cfg.gravity_mps2 : p.g0;
    return {
      planet: p.id,
      gravity_surface_mps2: gSurf,
      gravity_mps2: gSurf,
      air_density_sl_kgm3: p.rho0,
      mean_wind_mps: [Math.cos(rad) * cfg.wind_speed_mps, Math.sin(rad) * cfg.wind_speed_mps, 0],
      turbulence_intensity: cfg.turbulence
    };
  }

  function snapshotSample(action, outcome) {
    return {
      time_s: state.time,
      rocket: {
        position_m: state.pos.slice(),
        orientation_wxyz: state.quat.slice()
      },
      action: action ? action.slice() : null,
      outcome,
      physics: {
        mass_kg: state.massProps.total_mass_kg,
        propellant_kg: state.propKg,
        propellant_fraction: state.propKg / VEHICLE_DEFAULTS.max_propellant_kg,
        lox_fraction: state.propKg / VEHICLE_DEFAULTS.max_propellant_kg,
        fuel_fraction: state.propKg / VEHICLE_DEFAULTS.max_propellant_kg,
        com_body_m: state.massProps.com_body_m.slice(),
        cop_body_m: state.massProps.cop_body_m.slice(),
        inertia_diag_kgm2: state.massProps.inertia_diag_kgm2.slice(),
        thrust_n: state.thrustN,
        thrust_vector_world_n: state.thrustWorld.slice(),
        gimbal_rad: [state.gimbalPitch, state.gimbalYaw],
        rcs_torque_body_nm: state.rcsTorque.slice(),
        wind_world_mps: state.windWorld.slice(),
        drag_world_n: state.dragWorld.slice(),
        gravity_world_mps2: [0, 0, -state.gravityMag],
        dynamic_pressure_pa: state.dynPressure,
        air_density_kgm3: state.airDensity,
        mach: state.mach,
        nozzle_temp_k: state.nozzleTempK,
        leg_deploy: state.legDeploy,
        ground_contact_n: state.groundContactN
      }
    };
  }

  function reset(nextCfg = {}) {
    cfg = { ...cfg, ...nextCfg };
    rng = mulberry32(cfg.seed);
    const propFrac = clamp(cfg.propellant_fraction, 0.05, 1.0);
    const massProps = computeMassProperties(cfg.material_preset, propFrac);
    const atm = computeAtmosphere(cfg.planet, cfg.initial_pos_m[2], cfg.gravity_mps2);
    const tiltRad = ((cfg.initial_tilt_deg || 0) * Math.PI) / 180;
    const rad = (cfg.wind_dir_deg * Math.PI) / 180;

    state = {
      time: 0,
      pos: cfg.initial_pos_m.slice(),
      vel: cfg.initial_vel_mps.slice(),
      quat: quatFromEulerXYZ(tiltRad * 0.72, -tiltRad * 0.68, 0),
      angVel: [0, 0, 0],
      propKg: massProps.propellant_kg,
      massProps,
      throttle: 0.35,
      gimbalPitch: 0,
      gimbalYaw: 0,
      nozzleTempK: 520,
      legDeploy: cfg.initial_pos_m[2] < 28 ? 1 : 0,
      gust: [0, 0, 0],
      windWorld: [Math.cos(rad) * cfg.wind_speed_mps, Math.sin(rad) * cfg.wind_speed_mps, 0],
      thrustN: 0,
      thrustWorld: [0, 0, 0],
      dragWorld: [0, 0, 0],
      rcsTorque: [0, 0, 0],
      gravityMag: atm.gravity_mps2,
      airDensity: atm.density_kgm3,
      dynPressure: 0,
      mach: 0,
      groundContactN: 0,
      landedTimer: 0,
      done: false,
      outcome: null
    };

    const sample = snapshotSample([0, 0, 0, 0], null);
    history = [sample];
    return {
      vehicle: buildVehicleMeta(massProps),
      environment: buildEnvMeta(),
      sample
    };
  }

  function computeAutopilotAction() {
    const { pos, vel, quat, angVel, massProps, gravityMag, propKg } = state;
    if (propKg <= 0.1) return [-1, 0, 0, 0];

    const footClearance = Math.max(0, pos[2] + VEHICLE_DEFAULTS.foot_z_m);
    const mass = massProps.total_mass_kg;
    const maxThrust = massProps.max_thrust_n;
    const hoverThrust = mass * gravityMag;

    // Smooth vertical velocity glideslope slowing to soft -0.65 m/s at touchdown
    const decelBudget = Math.max(0.55, Math.min(gravityMag * 0.35, 3.5));
    const targetVz = footClearance > 3.5
      ? -clamp(Math.sqrt(2 * decelBudget * footClearance), 1.4, 15.0)
      : -clamp(0.45 + footClearance * 0.35, 0.35, 1.8);

    // Lateral guidance -> desired horizontal acceleration toward pad (0, 0)
    const horizDist = Math.hypot(pos[0], pos[1]);
    const gainP = footClearance < 6 ? 0.38 : 0.26;
    const gainD = 1.15;
    const maxLatA = Math.min(3.8, Math.max(1.2, gravityMag * 0.45));
    const desiredAx = clamp(-gainP * pos[0] - gainD * vel[0], -maxLatA, maxLatA);
    const desiredAy = clamp(-gainP * pos[1] - gainD * vel[1], -maxLatA, maxLatA);

    // Desired thrust vector in world frame
    const vzErr = targetVz - vel[2];
    const azCmd = clamp(2.1 * vzErr, -gravityMag * 0.95, maxThrust / mass - gravityMag);
    const desiredAz = gravityMag + azCmd;

    // Low-gravity pulse-width modulation (Moon / Mars where hoverThrust < minThrottle * maxThrust)
    const minThrustN = VEHICLE_DEFAULTS.min_throttle * maxThrust;
    const isLowGCoast = desiredAz <= 0.05 || (hoverThrust < minThrustN && vzErr < -0.15);
    const effAz = Math.max(0.2 * gravityMag, desiredAz);

    // Limit maximum tilt near ground so legs touch down upright
    const maxTilt = footClearance < 5 ? 0.06 : horizDist < 2 ? 0.14 : 0.28;
    const horizNorm = Math.hypot(desiredAx, desiredAy);
    const maxHoriz = Math.tan(maxTilt) * Math.max(effAz, hoverThrust / mass);
    const scaleH = horizNorm > maxHoriz && horizNorm > 1e-6 ? maxHoriz / horizNorm : 1;
    const fxW = mass * desiredAx * scaleH;
    const fyW = mass * desiredAy * scaleH;
    const fzW = mass * effAz;

    const thrustMag = Math.hypot(fxW, fyW, fzW);
    const thrustFrac = clamp(thrustMag / maxThrust, 0, 1);

    // Desired body +Z axis aligned with desired thrust direction
    const desDirW = [fxW / Math.max(1, thrustMag), fyW / Math.max(1, thrustMag), fzW / Math.max(1, thrustMag)];
    const desDirBody = quatInvRotateVec(quat, desDirW);

    // Attitude error in body frame: body +Z should align with desDirBody
    const errPitch = -Math.atan2(desDirBody[1], Math.max(0.1, desDirBody[2]));
    const errYaw = Math.atan2(desDirBody[0], Math.max(0.1, desDirBody[2]));

    // Desired angular acceleration scaled by inertia & TVC lever arm
    const lever = Math.max(1.5, massProps.com_body_m[2] - VEHICLE_DEFAULTS.nozzle_z_m);
    const tauX = massProps.inertia_diag_kgm2[0] * (5.2 * errPitch - 3.8 * angVel[0]);
    const tauY = massProps.inertia_diag_kgm2[1] * (5.2 * errYaw - 3.8 * angVel[1]);

    // Match apogee_physics/propulsion.py: +gp (action[1]) -> +tau_y, +gy (action[2]) -> +tau_x
    const effThrust = Math.max(minThrustN, thrustMag);
    const gimbalPitchCmd = clamp(tauY / (effThrust * lever * VEHICLE_DEFAULTS.max_gimbal_rad), -1, 1);
    const gimbalYawCmd = clamp(tauX / (effThrust * lever * VEHICLE_DEFAULTS.max_gimbal_rad), -1, 1);
    const rcsRollCmd = clamp(-2.2 * angVel[2], -1, 1);

    // Cut engine cleanly right on settled touchdown
    if (footClearance < 0.08 && Math.abs(vel[2]) < 1.1 && horizDist < 12.0) {
      return [-1, 0, 0, 0];
    }

    if (isLowGCoast) {
      // Engine off during low-g coast, but keep sending attitude commands for cold-gas RCS pods!
      return [-1, gimbalPitchCmd, gimbalYawCmd, rcsRollCmd];
    }

    const throttleCmd = clamp(thrustFrac * 2 - 1, -1, 1);
    return [throttleCmd, gimbalPitchCmd, gimbalYawCmd, rcsRollCmd];
  }

  function step(dt = 0.05, policy = cfg.policy, manualAction = null) {
    if (state.done) {
      return { sample: history.at(-1), done: true, outcome: state.outcome };
    }

    let action;
    if (policy === 'manual' && Array.isArray(manualAction)) {
      action = manualAction.map(v => clamp(Number(v) || 0, -1, 1));
    } else if (policy === 'random') {
      action = [rng() * 2 - 1, (rng() * 2 - 1) * 0.5, (rng() * 2 - 1) * 0.5, (rng() * 2 - 1) * 0.4];
    } else {
      action = computeAutopilotAction();
    }

    const substeps = 4;
    const h = dt / substeps;
    const maxThrust = state.massProps.max_thrust_n;
    const maxGimbal = VEHICLE_DEFAULTS.max_gimbal_rad;

    for (let s = 0; s < substeps; s++) {
      const altAgl = Math.max(0, state.pos[2] + VEHICLE_DEFAULTS.foot_z_m);
      const atm = computeAtmosphere(cfg.planet, altAgl, cfg.gravity_mps2);
      state.gravityMag = atm.gravity_mps2;
      state.airDensity = atm.density_kgm3;

      // Update 3D Ornstein-Uhlenbeck wind gusts + altitude boundary-layer shear
      const tauWind = 2.6;
      const sigma = cfg.turbulence * 4.2 * (atm.density_kgm3 > 0 ? 1 : 0);
      const decay = Math.exp(-h / tauWind);
      const noiseAmp = sigma * Math.sqrt(1 - decay * decay);
      state.gust[0] = state.gust[0] * decay + randn(rng) * noiseAmp;
      state.gust[1] = state.gust[1] * decay + randn(rng) * noiseAmp;
      state.gust[2] = state.gust[2] * decay + randn(rng) * noiseAmp * 0.25;

      const windRad = (cfg.wind_dir_deg * Math.PI) / 180;
      const shear = 0.55 + 0.45 * clamp(altAgl / 35, 0, 1);
      const windScale = atm.density_kgm3 > 0 ? 1 : 0;
      state.windWorld = [
        (Math.cos(windRad) * cfg.wind_speed_mps * shear + state.gust[0]) * windScale,
        (Math.sin(windRad) * cfg.wind_speed_mps * shear + state.gust[1]) * windScale,
        state.gust[2] * windScale
      ];

      // Automatic hydraulic landing leg deployment below 28m AGL
      if (altAgl < 28 && state.legDeploy < 1) {
        state.legDeploy = Math.min(1, state.legDeploy + h * 0.75);
      }

      // First-order throttle & gimbal actuator lag
      const cmdThrottle01 = (action[0] + 1) * 0.5;
      const targetThrottle = state.propKg > 0.05 && cmdThrottle01 > 0.04
        ? clamp(cmdThrottle01, VEHICLE_DEFAULTS.min_throttle, 1.0)
        : 0.0;
      state.throttle += (targetThrottle - state.throttle) * (1 - Math.exp(-h / 0.075));

      const targetGP = clamp(action[1], -1, 1) * maxGimbal;
      const targetGY = clamp(action[2], -1, 1) * maxGimbal;
      const maxSlew = 3.2 * h;
      state.gimbalPitch += clamp(targetGP - state.gimbalPitch, -maxSlew, maxSlew);
      state.gimbalYaw += clamp(targetGY - state.gimbalYaw, -maxSlew, maxSlew);

      // Propulsion & Tsiolkovsky propellant burn
      const pRatio = clamp(atm.pressure_pa / 101325, 0, 1);
      const isp = VEHICLE_DEFAULTS.isp_vac_s - (VEHICLE_DEFAULTS.isp_vac_s - VEHICLE_DEFAULTS.isp_sl_s) * pRatio;
      const groundEffect = altAgl < 10 ? 1 + 0.08 * Math.pow(1 - altAgl / 10, 2) : 1.0;

      if (state.propKg > 0 && state.throttle > 0.01) {
        state.thrustN = state.throttle * maxThrust * groundEffect;
        const mdot = state.thrustN / (isp * 9.80665);
        state.propKg = Math.max(0, state.propKg - mdot * h);
        if (state.propKg <= 0) {
          state.thrustN = 0;
          state.throttle = 0;
        }
      } else {
        state.thrustN = 0;
      }

      // Update dynamic mass, CoM, and Parallel-Axis-Theorem inertia!
      state.massProps = computeMassProperties(
        cfg.material_preset,
        state.propKg / VEHICLE_DEFAULTS.max_propellant_kg
      );
      const mass = state.massProps.total_mass_kg;
      const inertia = state.massProps.inertia_diag_kgm2;

      // Nozzle thermal balance
      const targetTemp = 310 + state.throttle * 1880;
      state.nozzleTempK += (targetTemp - state.nozzleTempK) * (1 - Math.exp(-h / (state.throttle > 0.05 ? 0.65 : 2.8)));

      // Thrust force in body frame matching apogee_physics/propulsion.py
      // thrust_dir_body = [-sin(gp)*cos(gy), +sin(gy), cos(gp)*cos(gy)]
      const gp = state.gimbalPitch;
      const gy = state.gimbalYaw;
      const fThrustBody = [
        -state.thrustN * Math.sin(gp) * Math.cos(gy),
        state.thrustN * Math.sin(gy),
        state.thrustN * Math.cos(gp) * Math.cos(gy)
      ];
      state.thrustWorld = quatRotateVec(state.quat, fThrustBody);

      // TVC torque about live CoM: r_(nozzle - com) x F_thrust
      const rNozzle = [0, 0, VEHICLE_DEFAULTS.nozzle_z_m - state.massProps.com_body_m[2]];
      const tvcTorque = cross3(rNozzle, fThrustBody);

      // Top-mounted cold-gas RCS thrusters (roll always + pitch/yaw attitude authority during coast!)
      const rcsAttGain = state.thrustN < 2500 ? 18000 : 1200;
      state.rcsTorque = [
        clamp(action[2], -1, 1) * rcsAttGain,
        clamp(action[1], -1, 1) * rcsAttGain,
        clamp(action[3], -1, 1) * 520 - state.angVel[2] * 95
      ];

      // Aerodynamic drag & normal lift acting at CoP -> genuine CoP-CoM pitching moment!
      const vRelWorld = [
        state.vel[0] - state.windWorld[0],
        state.vel[1] - state.windWorld[1],
        state.vel[2] - state.windWorld[2]
      ];
      const vRelBody = quatInvRotateVec(state.quat, vRelWorld);
      const speedRel = Math.hypot(vRelBody[0], vRelBody[1], vRelBody[2]);
      state.dynPressure = 0.5 * atm.density_kgm3 * speedRel * speedRel;
      state.mach = speedRel / Math.max(1, atm.speed_of_sound_mps);

      const R = VEHICLE_DEFAULTS.hull_radius_m;
      const L = VEHICLE_DEFAULTS.hull_length_m;
      const areaRef = Math.PI * R * R;
      const areaSide = 2 * R * L;

      let fAeroBody = [0, 0, 0];
      if (speedRel > 1e-4 && atm.density_kgm3 > 0) {
        fAeroBody = [
          -0.5 * atm.density_kgm3 * areaSide * 0.92 * Math.abs(vRelBody[0]) * vRelBody[0],
          -0.5 * atm.density_kgm3 * areaSide * 0.92 * Math.abs(vRelBody[1]) * vRelBody[1],
          -0.5 * atm.density_kgm3 * areaRef * 0.78 * Math.abs(vRelBody[2]) * vRelBody[2]
        ];
      }
      state.dragWorld = quatRotateVec(state.quat, fAeroBody);
      const rCop = [0, 0, state.massProps.cop_body_m[2] - state.massProps.com_body_m[2]];
      const aeroTorque = cross3(rCop, fAeroBody);

      // Aerodynamic rotational damping from hull & grid fins
      const dampScale = 0.2 + 0.8 * clamp(atm.density_kgm3 / 1.225, 0, 1);
      const aeroDamp = [
        -state.angVel[0] * (320 + 65 * speedRel) * dampScale,
        -state.angVel[1] * (320 + 65 * speedRel) * dampScale,
        -state.angVel[2] * (80 + 18 * speedRel) * dampScale
      ];

      // 4-Footpad Spring-Damper Pad Contact Model
      let fContactWorld = [0, 0, 0];
      let tContactBody = [0, 0, 0];
      let totalContactN = 0;

      const footR = VEHICLE_DEFAULTS.foot_radius_m * (0.25 + 0.75 * state.legDeploy);
      const footZ = VEHICLE_DEFAULTS.foot_z_m * (0.86 + 0.14 * state.legDeploy);
      const footLocals = [
        [footR, 0, footZ],
        [-footR, 0, footZ],
        [0, footR, footZ],
        [0, -footR, footZ]
      ];
      for (const fl of footLocals) {
        const footWorldOffset = quatRotateVec(state.quat, fl);
        const footWorldZ = state.pos[2] + footWorldOffset[2];
        if (footWorldZ < 0) {
          const pen = -footWorldZ;
          const rLocal = [fl[0], fl[1], fl[2] - state.massProps.com_body_m[2]];
          const vRotBody = cross3(state.angVel, rLocal);
          const vRotWorld = quatRotateVec(state.quat, vRotBody);
          const fVel = [
            state.vel[0] + vRotWorld[0],
            state.vel[1] + vRotWorld[1],
            state.vel[2] + vRotWorld[2]
          ];
          const fn = Math.max(0, pen * 95000 - fVel[2] * 14500);
          const fx = clamp(-fVel[0] * 12000, -fn * 0.85, fn * 0.85);
          const fy = clamp(-fVel[1] * 12000, -fn * 0.85, fn * 0.85);
          fContactWorld[0] += fx;
          fContactWorld[1] += fy;
          fContactWorld[2] += fn;
          totalContactN += fn;

          const fLoc = quatInvRotateVec(state.quat, [fx, fy, fn]);
          const tc = cross3(rLocal, fLoc);
          tContactBody[0] += tc[0];
          tContactBody[1] += tc[1];
          tContactBody[2] += tc[2];
        }
      }
      state.groundContactN = totalContactN;

      // Sum forces & integrate translational dynamics
      const ax = (state.thrustWorld[0] + state.dragWorld[0] + fContactWorld[0]) / mass;
      const ay = (state.thrustWorld[1] + state.dragWorld[1] + fContactWorld[1]) / mass;
      const az = (state.thrustWorld[2] + state.dragWorld[2] + fContactWorld[2]) / mass - state.gravityMag;

      state.vel[0] += ax * h;
      state.vel[1] += ay * h;
      state.vel[2] += az * h;
      state.pos[0] += state.vel[0] * h;
      state.pos[1] += state.vel[1] * h;
      state.pos[2] += state.vel[2] * h;

      // Sum torques & integrate rotational dynamics (Euler's equations)
      const w = state.angVel;
      const tx = tvcTorque[0] + state.rcsTorque[0] + aeroTorque[0] + aeroDamp[0] + tContactBody[0] - (inertia[2] - inertia[1]) * w[1] * w[2];
      const ty = tvcTorque[1] + state.rcsTorque[1] + aeroTorque[1] + aeroDamp[1] + tContactBody[1] - (inertia[0] - inertia[2]) * w[2] * w[0];
      const tz = tvcTorque[2] + state.rcsTorque[2] + aeroTorque[2] + aeroDamp[2] + tContactBody[2] - (inertia[1] - inertia[0]) * w[0] * w[1];

      state.angVel[0] += (tx / inertia[0]) * h;
      state.angVel[1] += (ty / inertia[1]) * h;
      state.angVel[2] += (tz / inertia[2]) * h;

      // Quaternion kinematic integration q_dot = 0.5 * q * (0, omega)
      const [qw, qx, qy, qz] = state.quat;
      const [ox, oy, oz] = state.angVel;
      state.quat = quatNorm([
        qw + 0.5 * (-qx * ox - qy * oy - qz * oz) * h,
        qx + 0.5 * (qw * ox + qy * oz - qz * oy) * h,
        qy + 0.5 * (qw * oy - qx * oz + qz * ox) * h,
        qz + 0.5 * (qw * oz + qx * oy - qy * ox) * h
      ]);

      state.time += h;

      // Check landing / crash / out-of-bounds termination
      const bodyUp = quatRotateVec(state.quat, [0, 0, 1]);
      const tiltDeg = (Math.acos(clamp(bodyUp[2], -1, 1)) * 180) / Math.PI;
      const horizSpeed = Math.hypot(state.vel[0], state.vel[1]);
      const vertSpeed = Math.abs(state.vel[2]);
      const radialOffset = Math.hypot(state.pos[0], state.pos[1]);

      // Hull or nose hit ground or hard impact
      if (state.pos[2] < 3.0 && tiltDeg > 42) {
        state.done = true;
        state.outcome = 'crashed';
        break;
      }
      if (totalContactN > 500) {
        if (vertSpeed > 4.6 || horizSpeed > 3.2 || tiltDeg > 20 || state.legDeploy < 0.65) {
          state.done = true;
          state.outcome = 'crashed';
          break;
        }
        if (vertSpeed < 0.65 && horizSpeed < 0.55 && tiltDeg < 8.5 && radialOffset < 15.0) {
          state.landedTimer += h;
          if (state.landedTimer >= 0.45) {
            state.done = true;
            state.outcome = 'landed';
            state.thrustN = 0;
            state.throttle = 0;
            break;
          }
        }
      } else {
        state.landedTimer = 0;
      }

      if (radialOffset > 160 || state.pos[2] > 300 || state.pos[2] < -10) {
        state.done = true;
        state.outcome = 'out_of_bounds';
        break;
      }
      if (state.time >= 45.0) {
        state.done = true;
        state.outcome = 'timeout';
        break;
      }
    }

    const sample = snapshotSample(state.done ? null : action, state.outcome);
    history.push(sample);
    return { sample, done: state.done, outcome: state.outcome };
  }

  function exportRecordingV2() {
    return {
      schema_version: 2,
      frame: 'world_z_up_body_z_thrust_wxyz',
      units: 'SI',
      pad: { position_m: [0, 0, 0], orientation_wxyz: [1, 0, 0, 0] },
      vehicle: buildVehicleMeta(state.massProps),
      environment: buildEnvMeta(),
      samples: history.slice()
    };
  }

  const init = reset(cfg);
  return {
    reset,
    step,
    getState: () => state,
    getConfig: () => ({ ...cfg }),
    getVehicle: () => init.vehicle,
    exportRecordingV2
  };
}
