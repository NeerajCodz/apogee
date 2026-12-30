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
    yield_mpa: 455,
    max_thrust_n: 75000
  },
  steel_304l: {
    id: 'steel_304l',
    label: '304L Stainless Steel',
    density_kgm3: 8000,
    wall_thickness_m: 0.0042,
    yield_mpa: 520,
    max_thrust_n: 98000
  },
  carbon_composite: {
    id: 'carbon_composite',
    label: 'Carbon Composite',
    density_kgm3: 1600,
    wall_thickness_m: 0.0062,
    yield_mpa: 600,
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
    pad_mode: 'fixed',
    material_preset: 'carbon_composite',
    propellant_fraction: 0.52,
    wind_speed_mps: 0.0,
    wind_dir_deg: 0,
    turbulence: 0.0,
    initial_pos_m: [-14, 9, 68],
    initial_vel_mps: [2.6, -1.8, -10.5],
    initial_tilt_deg: 5.5
  },
  droneship: {
    label: 'Offshore Drone Ship (ASDS)',
    planet: 'earth',
    pad_mode: 'droneship',
    material_preset: 'al_li_2195',
    propellant_fraction: 0.72,
    wind_speed_mps: 9.5,
    wind_dir_deg: 48,
    turbulence: 0.45,
    initial_pos_m: [14, -10, 74],
    initial_vel_mps: [-3.1, 2.0, -15.2],
    initial_tilt_deg: 6.5,
    engine_count: 3
  },
  engine_out: {
    label: 'Mid-Flight Engine-Out Recovery',
    planet: 'earth',
    pad_mode: 'fixed',
    material_preset: 'al_li_2195',
    propellant_fraction: 0.75,
    wind_speed_mps: 5.5,
    wind_dir_deg: 75,
    turbulence: 0.30,
    initial_pos_m: [9, -6, 70],
    initial_vel_mps: [-2.1, 1.4, -14.5],
    initial_tilt_deg: 5.0,
    engine_count: 3,
    auto_engine_out_time_s: 1.6
  },
  reentry_burn: {
    label: 'High-Altitude Reentry Burn',
    planet: 'earth',
    pad_mode: 'droneship',
    material_preset: 'steel_304l',
    propellant_fraction: 0.85,
    wind_speed_mps: 11.0,
    wind_dir_deg: 115,
    turbulence: 0.55,
    initial_pos_m: [24, -16, 128],
    initial_vel_mps: [-7.5, 4.8, -32.0],
    initial_tilt_deg: 11.0,
    engine_count: 9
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
    pad_mode: 'fixed',
    gravity_mps2: null,
    material_preset: 'al_li_2195',
    propellant_fraction: 0.65,
    wind_speed_mps: 4.5,
    wind_dir_deg: 35,
    turbulence: 0.25,
    initial_pos_m: [6, -4, 62],
    initial_vel_mps: [-1.8, 1.2, -14.0],
    initial_tilt_deg: 4.5,
    engine_count: 1,
    auto_engine_out_time_s: null,
    seed: 42,
    policy: 'autopilot',
    ...initialConfig
  };

  let rng = mulberry32(cfg.seed);
  let state = null;
  let history = [];

  function computePadPose(timeS) {
    if (cfg.pad_mode !== 'droneship') {
      return {
        position_m: [0, 0, 0],
        orientation_wxyz: [1, 0, 0, 0],
        heave_vel_mps: 0,
        pitch_rad: 0,
        roll_rad: 0
      };
    }
    const heave = Math.sin(timeS * 0.95) * 0.42 + Math.cos(timeS * 1.45) * 0.18;
    const heaveVel = Math.cos(timeS * 0.95) * 0.42 * 0.95 - Math.sin(timeS * 1.45) * 0.18 * 1.45;
    const pitch = Math.sin(timeS * 0.78 + 0.4) * 0.032;
    const roll = Math.cos(timeS * 0.64) * 0.042;
    return {
      position_m: [0, 0, heave],
      orientation_wxyz: quatFromEulerXYZ(roll, pitch, 0),
      heave_vel_mps: heaveVel,
      pitch_rad: pitch,
      roll_rad: roll
    };
  }

  function engineOffsetsForCount(count) {
    const R = VEHICLE_DEFAULTS.hull_radius_m;
    if (count === 9) {
      const ring = R * 0.58;
      const out = [[0, 0]];
      for (let i = 0; i < 8; i++) {
        const a = (i / 8) * Math.PI * 2;
        out.push([Math.cos(a) * ring, Math.sin(a) * ring]);
      }
      return out;
    }
    if (count === 3) {
      const ring = R * 0.42;
      const out = [];
      for (let i = 0; i < 3; i++) {
        const a = (i / 3) * Math.PI * 2 - Math.PI / 2;
        out.push([Math.cos(a) * ring, Math.sin(a) * ring]);
      }
      return out;
    }
    return [[0, 0]];
  }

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
      max_thrust_n: massProps.max_thrust_n,
      engine_count: state ? state.engineHealth.length : (cfg.engine_count || 1)
    };
  }

  function buildEnvMeta() {
    const p = PLANET_PRESETS[cfg.planet] ?? PLANET_PRESETS.earth;
    const rad = (cfg.wind_dir_deg * Math.PI) / 180;
    const gSurf = Number.isFinite(cfg.gravity_mps2) ? cfg.gravity_mps2 : p.g0;
    return {
      planet: p.id,
      pad_mode: cfg.pad_mode || 'fixed',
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
      pad: {
        position_m: state.padPose.position_m.slice(),
        orientation_wxyz: state.padPose.orientation_wxyz.slice()
      },
      action: action ? action.slice() : null,
      outcome,
      physics: {
        mass_kg: state.massProps.total_mass_kg,
        propellant_kg: state.propKg,
        propellant_fraction: state.propKg / VEHICLE_DEFAULTS.max_propellant_kg,
        lox_fraction: state.propKg / VEHICLE_DEFAULTS.max_propellant_kg,
        fuel_fraction: state.propKg / VEHICLE_DEFAULTS.max_propellant_kg,
        com_body_m: [
          state.sloshXY[0] * 0.35,
          state.sloshXY[1] * 0.35,
          state.massProps.com_body_m[2]
        ],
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
        hull_temp_k: state.hullTempK,
        slosh_xy_m: state.sloshXY.slice(),
        g_load: state.gLoad,
        stress_ratio: state.stressRatio,
        engine_health: state.engineHealth.slice(),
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
    const engineCount = cfg.engine_count === 9 ? 9 : cfg.engine_count === 3 ? 3 : 1;
    const padPose = computePadPose(0);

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
      hullTempK: Math.hypot(...cfg.initial_vel_mps) > 25 ? 520 : 310,
      sloshXY: [0, 0],
      sloshVel: [0, 0],
      gLoad: 1.0,
      stressRatio: 0.12,
      engineHealth: new Array(engineCount).fill(1.0),
      autoFaultTriggered: false,
      extraWindGust: [0, 0, 0],
      padPose,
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

  function injectFault(faultType = 'engine_out', opts = {}) {
    if (!state) return { ok: false };
    if (faultType === 'engine_out') {
      const aliveIdx = [];
      for (let i = 0; i < state.engineHealth.length; i++) {
        if (state.engineHealth[i] > 0.1) aliveIdx.push(i);
      }
      if (aliveIdx.length <= 1 && state.engineHealth.length > 1) {
        return { ok: false, reason: 'only_one_engine_left', engine_health: state.engineHealth.slice() };
      }
      // Prefer killing an outer engine so asymmetric torque is realistic & visible
      const idx = Number.isInteger(opts.engineIndex) && opts.engineIndex < state.engineHealth.length
        ? opts.engineIndex
        : aliveIdx[aliveIdx.length - 1];
      if (state.engineHealth.length === 1) {
        state.engineHealth[0] = 0.65; // degraded single engine (still recoverable!)
      } else {
        state.engineHealth[idx] = 0.0;
      }
      return { ok: true, fault: 'engine_out', engineIndex: idx, engine_health: state.engineHealth.slice() };
    }
    if (faultType === 'wind_gust') {
      const mag = Number.isFinite(opts.magnitudeMps) ? opts.magnitudeMps : 14.0;
      const angle = Number.isFinite(opts.angleRad) ? opts.angleRad : rng() * Math.PI * 2;
      state.extraWindGust = [Math.cos(angle) * mag, Math.sin(angle) * mag, 0];
      return { ok: true, fault: 'wind_gust', gust_mps: state.extraWindGust.slice() };
    }
    return { ok: false, reason: 'unknown_fault' };
  }

  function computeGuidanceAction(policyName = 'autopilot') {
    const { pos, vel, quat, angVel, massProps, gravityMag, propKg, padPose, engineHealth } = state;
    if (propKg <= 0.1) return [-1, 0, 0, 0];

    const activeRatio = engineHealth.reduce((s, h) => s + h, 0) / Math.max(1, engineHealth.length);
    const padZ = padPose.position_m[2];
    const footClearance = Math.max(0, (pos[2] - padZ) + VEHICLE_DEFAULTS.foot_z_m);
    const mass = massProps.total_mass_kg;
    const maxThrust = massProps.max_thrust_n * Math.max(0.25, activeRatio);
    const hoverThrust = mass * gravityMag;

    // Policy-specific guidance laws
    const isGFOLD = policyName === 'gfold';
    const isMPC = policyName === 'mpc';
    const isRL = policyName === 'rl';

    // Target vertical velocity profile:
    // G-FOLD uses minimum-fuel late hover-slam deceleration; RL uses smooth aggressive precision; Autopilot uses conservative glideslope
    const maxNetDecel = Math.max(0.65, (maxThrust / mass - gravityMag) * 0.72);
    const decelBudget = isGFOLD
      ? Math.min(maxNetDecel * 0.72, Math.max(0.95, gravityMag * 0.46))
      : isRL
        ? Math.min(maxNetDecel * 0.64, Math.max(0.8, gravityMag * 0.42))
        : Math.min(maxNetDecel * 0.55, Math.max(0.55, gravityMag * 0.35));

    const targetVz = footClearance > 3.5
      ? -clamp(Math.sqrt(2 * decelBudget * footClearance), 1.4, isGFOLD ? 18.5 : 15.0)
      : -clamp((isRL || isGFOLD ? 0.38 : 0.45) + footClearance * 0.34, 0.32, 1.7);

    // Account for moving drone ship vertical velocity
    const relVz = vel[2] - (padPose.heave_vel_mps || 0);
    const horizDist = Math.hypot(pos[0], pos[1]);

    // Lateral guidance -> desired horizontal acceleration toward pad (0, 0)
    const tGo = Math.max(3.2, footClearance / Math.max(4.5, Math.abs(relVz)));
    let desiredAx;
    let desiredAy;
    if (isGFOLD && footClearance > 10.0) {
      // Fuel-optimal ZEM/ZEV (Zero-Effort-Miss / Zero-Effort-Velocity) powered-descent guidance
      const zemX = -(pos[0] + vel[0] * tGo);
      const zemY = -(pos[1] + vel[1] * tGo);
      const zevX = -vel[0];
      const zevY = -vel[1];
      desiredAx = (6 * zemX) / (tGo * tGo) - (2 * zevX) / tGo;
      desiredAy = (6 * zemY) / (tGo * tGo) - (2 * zevY) / tGo;
    } else {
      const gainP = isRL ? (footClearance < 8 ? 0.52 : 0.34) : (isMPC || isGFOLD) ? 0.44 : (footClearance < 6 ? 0.38 : 0.26);
      const gainD = isRL ? 1.38 : (isMPC || isGFOLD) ? 1.32 : 1.15;
      // MPC, G-FOLD & RL actively feed forward wind drag cancellation
      const dragCompX = (isMPC || isRL || isGFOLD) ? -state.dragWorld[0] / mass * 0.65 : 0;
      const dragCompY = (isMPC || isRL || isGFOLD) ? -state.dragWorld[1] / mass * 0.65 : 0;
      desiredAx = -gainP * pos[0] - gainD * vel[0] + dragCompX;
      desiredAy = -gainP * pos[1] - gainD * vel[1] + dragCompY;
    }

    const maxLatA = Math.min(isGFOLD ? 4.4 : 3.8, Math.max(1.2, gravityMag * (isGFOLD ? 0.52 : 0.45)));
    desiredAx = clamp(desiredAx, -maxLatA, maxLatA);
    desiredAy = clamp(desiredAy, -maxLatA, maxLatA);

    const vzErr = targetVz - relVz;
    const vzGain = isGFOLD ? 2.5 : isRL ? 2.4 : 2.1;
    const azCmd = clamp(vzGain * vzErr, -gravityMag * 0.95, maxThrust / mass - gravityMag);
    const desiredAz = gravityMag + azCmd;

    const minThrustN = VEHICLE_DEFAULTS.min_throttle * maxThrust;
    const isGfoldCoast = isGFOLD && footClearance > 42 && vzErr < -3.0 && horizDist < footClearance * 0.35;
    const isLowGCoast = isGfoldCoast || desiredAz <= 0.05 || (hoverThrust < minThrustN && vzErr < -0.15);
    const effAz = Math.max(0.2 * gravityMag, desiredAz);

    // Limit maximum tilt near ground so legs touch down upright
    const maxTilt = footClearance < 6 ? 0.055 : horizDist < 2 ? 0.14 : (isGFOLD ? 0.28 : 0.28);
    const horizNorm = Math.hypot(desiredAx, desiredAy);
    const maxHoriz = Math.tan(maxTilt) * Math.max(effAz, hoverThrust / mass);
    const scaleH = horizNorm > maxHoriz && horizNorm > 1e-6 ? maxHoriz / horizNorm : 1;
    const fxW = mass * desiredAx * scaleH;
    const fyW = mass * desiredAy * scaleH;
    const fzW = mass * effAz;

    const thrustMag = Math.hypot(fxW, fyW, fzW);
    const thrustFrac = clamp(thrustMag / maxThrust, 0, 1);

    const desDirW = [fxW / Math.max(1, thrustMag), fyW / Math.max(1, thrustMag), fzW / Math.max(1, thrustMag)];
    const desDirBody = quatInvRotateVec(quat, desDirW);

    const errPitch = -Math.atan2(desDirBody[1], Math.max(0.1, desDirBody[2]));
    const errYaw = Math.atan2(desDirBody[0], Math.max(0.1, desDirBody[2]));

    // Attitude feedback (MPC/RL tighten gains during engine-out to arrest asymmetric torque)
    const kpAtt = (isMPC || isRL) ? 6.4 : 5.2;
    const kdAtt = (isMPC || isRL) ? 4.4 : 3.8;
    const lever = Math.max(1.5, massProps.com_body_m[2] - VEHICLE_DEFAULTS.nozzle_z_m);
    const tauX = massProps.inertia_diag_kgm2[0] * (kpAtt * errPitch - kdAtt * angVel[0]);
    const tauY = massProps.inertia_diag_kgm2[1] * (kpAtt * errYaw - kdAtt * angVel[1]);

    const effThrust = Math.max(minThrustN, thrustMag);
    const gimbalPitchCmd = clamp(tauY / (effThrust * lever * VEHICLE_DEFAULTS.max_gimbal_rad), -1, 1);
    const gimbalYawCmd = clamp(tauX / (effThrust * lever * VEHICLE_DEFAULTS.max_gimbal_rad), -1, 1);
    const rcsRollCmd = clamp(-2.2 * angVel[2], -1, 1);

    if (footClearance < 0.08 && Math.abs(relVz) < 1.15 && horizDist < 12.0) {
      return [-1, 0, 0, 0];
    }

    if (isLowGCoast) {
      return [-1, gimbalPitchCmd, gimbalYawCmd, rcsRollCmd];
    }

    const throttleCmd = clamp(thrustFrac * 2 - 1, -1, 1);
    return [throttleCmd, gimbalPitchCmd, gimbalYawCmd, rcsRollCmd];
  }

  function step(dt = 0.05, policy = cfg.policy, manualAction = null) {
    if (state.done) {
      return { sample: history.at(-1), done: true, outcome: state.outcome };
    }

    // Scheduled scenario engine-out fault (if configured)
    if (
      Number.isFinite(cfg.auto_engine_out_time_s) &&
      !state.autoFaultTriggered &&
      state.time >= cfg.auto_engine_out_time_s
    ) {
      state.autoFaultTriggered = true;
      injectFault('engine_out');
    }

    let action;
    if (policy === 'manual' && Array.isArray(manualAction)) {
      action = manualAction.map(v => clamp(Number(v) || 0, -1, 1));
    } else if (policy === 'random') {
      action = [rng() * 2 - 1, (rng() * 2 - 1) * 0.5, (rng() * 2 - 1) * 0.5, (rng() * 2 - 1) * 0.4];
    } else {
      action = computeGuidanceAction(policy || 'autopilot');
    }

    const substeps = 4;
    const h = dt / substeps;
    const baseMaxThrust = state.massProps.max_thrust_n;
    const maxGimbal = VEHICLE_DEFAULTS.max_gimbal_rad;
    const matSpec = MATERIAL_SPECS[cfg.material_preset] ?? MATERIAL_SPECS.al_li_2195;
    const offsets = engineOffsetsForCount(state.engineHealth.length);

    for (let s = 0; s < substeps; s++) {
      state.padPose = computePadPose(state.time);
      const padZ = state.padPose.position_m[2];
      const altAgl = Math.max(0, (state.pos[2] - padZ) + VEHICLE_DEFAULTS.foot_z_m);
      const atm = computeAtmosphere(cfg.planet, altAgl, cfg.gravity_mps2);
      state.gravityMag = atm.gravity_mps2;
      state.airDensity = atm.density_kgm3;

      // Update 3D Ornstein-Uhlenbeck wind gusts + decaying injected gust + altitude boundary-layer shear
      const tauWind = 2.6;
      const sigma = cfg.turbulence * 4.2 * (atm.density_kgm3 > 0 ? 1 : 0);
      const decay = Math.exp(-h / tauWind);
      const noiseAmp = sigma * Math.sqrt(1 - decay * decay);
      state.gust[0] = state.gust[0] * decay + randn(rng) * noiseAmp;
      state.gust[1] = state.gust[1] * decay + randn(rng) * noiseAmp;
      state.gust[2] = state.gust[2] * decay + randn(rng) * noiseAmp * 0.25;

      const gustDecay = Math.exp(-h / 2.2);
      state.extraWindGust[0] *= gustDecay;
      state.extraWindGust[1] *= gustDecay;

      const windRad = (cfg.wind_dir_deg * Math.PI) / 180;
      const shear = 0.55 + 0.45 * clamp(altAgl / 35, 0, 1);
      const windScale = atm.density_kgm3 > 0 ? 1 : 0;
      state.windWorld = [
        (Math.cos(windRad) * cfg.wind_speed_mps * shear + state.gust[0] + state.extraWindGust[0]) * windScale,
        (Math.sin(windRad) * cfg.wind_speed_mps * shear + state.gust[1] + state.extraWindGust[1]) * windScale,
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

      // Multi-engine cluster thrust & asymmetric engine-out torque!
      const nEng = state.engineHealth.length;
      const activeRatio = state.engineHealth.reduce((acc, v) => acc + v, 0) / Math.max(1, nEng);
      const pRatio = clamp(atm.pressure_pa / 101325, 0, 1);
      const isp = VEHICLE_DEFAULTS.isp_vac_s - (VEHICLE_DEFAULTS.isp_vac_s - VEHICLE_DEFAULTS.isp_sl_s) * pRatio;
      const groundEffect = altAgl < 10 ? 1 + 0.08 * Math.pow(1 - altAgl / 10, 2) : 1.0;

      if (state.propKg > 0 && state.throttle > 0.01 && activeRatio > 0.01) {
        state.thrustN = state.throttle * baseMaxThrust * activeRatio * groundEffect;
        const mdot = state.thrustN / (isp * 9.80665);
        state.propKg = Math.max(0, state.propKg - mdot * h);
        if (state.propKg <= 0) {
          state.thrustN = 0;
          state.throttle = 0;
        }
      } else {
        state.thrustN = 0;
      }

      // Update dynamic mass, CoM, and Parallel-Axis-Theorem inertia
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
      const gp = state.gimbalPitch;
      const gy = state.gimbalYaw;
      const fThrustBody = [
        -state.thrustN * Math.sin(gp) * Math.cos(gy),
        state.thrustN * Math.sin(gy),
        state.thrustN * Math.cos(gp) * Math.cos(gy)
      ];
      state.thrustWorld = quatRotateVec(state.quat, fThrustBody);

      // Sum TVC torque + asymmetric engine-out torque across individual nozzles: sum(r_i x F_i)
      const tvcTorque = [0, 0, 0];
      const perEngineScale = state.thrustN > 0 ? 1 / Math.max(1e-6, state.engineHealth.reduce((a, b) => a + b, 0)) : 0;
      for (let i = 0; i < nEng; i++) {
        const w_i = state.engineHealth[i] * perEngineScale;
        if (w_i <= 0) continue;
        const r_i = [
          offsets[i][0] - state.sloshXY[0] * 0.35,
          offsets[i][1] - state.sloshXY[1] * 0.35,
          VEHICLE_DEFAULTS.nozzle_z_m - state.massProps.com_body_m[2]
        ];
        const f_i = [fThrustBody[0] * w_i, fThrustBody[1] * w_i, fThrustBody[2] * w_i];
        const ti = cross3(r_i, f_i);
        tvcTorque[0] += ti[0];
        tvcTorque[1] += ti[1];
        tvcTorque[2] += ti[2];
      }

      // Top-mounted cold-gas RCS thrusters
      const rcsAttGain = state.thrustN < 2500 ? 18000 : 1200;
      state.rcsTorque = [
        clamp(action[2], -1, 1) * rcsAttGain,
        clamp(action[1], -1, 1) * rcsAttGain,
        clamp(action[3], -1, 1) * 520 - state.angVel[2] * 95
      ];

      // Aerodynamic drag & normal lift acting at CoP
      const vRelWorld = [
        state.vel[0] - state.windWorld[0],
        state.vel[1] - state.windWorld[1],
        state.vel[2] - state.windWorld[2]
      ];
      const vRelBody = quatInvRotateVec(state.quat, vRelWorld);
      const speedRel = Math.hypot(vRelBody[0], vRelBody[1], vRelBody[2]);
      state.dynPressure = 0.5 * atm.density_kgm3 * speedRel * speedRel;
      state.mach = speedRel / Math.max(1, atm.speed_of_sound_mps);

      // Sutton-Graves inspired convective aero-heating + radiative cooling
      const qDotHeat = 1.74e-4 * Math.sqrt(Math.max(0, atm.density_kgm3) / 0.6) * Math.pow(speedRel, 3);
      const hullTargetT = Math.min(1850, atm.temp_k + qDotHeat * 0.042 + (state.dynPressure > 1500 ? state.dynPressure * 0.038 : 0));
      state.hullTempK += (hullTargetT - state.hullTempK) * (1 - Math.exp(-h / 1.4));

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

      // Propellant slosh pendulum dynamics driven by lateral body acceleration
      const latAccX = (fThrustBody[0] + fAeroBody[0]) / mass;
      const latAccY = (fThrustBody[1] + fAeroBody[1]) / mass;
      const omegaSlosh = 2.6;
      const zetaSlosh = 0.28;
      state.sloshVel[0] += (-omegaSlosh * omegaSlosh * state.sloshXY[0] - 2 * zetaSlosh * omegaSlosh * state.sloshVel[0] - latAccX * 0.14) * h;
      state.sloshVel[1] += (-omegaSlosh * omegaSlosh * state.sloshXY[1] - 2 * zetaSlosh * omegaSlosh * state.sloshVel[1] - latAccY * 0.14) * h;
      state.sloshXY[0] = clamp(state.sloshXY[0] + state.sloshVel[0] * h, -0.35, 0.35);
      state.sloshXY[1] = clamp(state.sloshXY[1] + state.sloshVel[1] * h, -0.35, 0.35);

      // Aerodynamic rotational damping from hull & grid fins
      const dampScale = 0.2 + 0.8 * clamp(atm.density_kgm3 / 1.225, 0, 1);
      const aeroDamp = [
        -state.angVel[0] * (320 + 65 * speedRel) * dampScale,
        -state.angVel[1] * (320 + 65 * speedRel) * dampScale,
        -state.angVel[2] * (80 + 18 * speedRel) * dampScale
      ];

      // 4-Footpad Spring-Damper Contact Model (supports fixed pad AND heaving/pitching offshore drone ship!)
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
        const fxW = state.pos[0] + footWorldOffset[0];
        const fyW = state.pos[1] + footWorldOffset[1];
        const footWorldZ = state.pos[2] + footWorldOffset[2];

        // Deck height at (fxW, fyW) on tilted droneship
        const onDeck = cfg.pad_mode !== 'droneship' || (Math.abs(fxW) <= 18.5 && Math.abs(fyW) <= 11.5);
        const surfaceZ = onDeck
          ? padZ - Math.sin(state.padPose.pitch_rad) * fxW + Math.sin(state.padPose.roll_rad) * fyW
          : -1.65;

        if (footWorldZ < surfaceZ) {
          const pen = surfaceZ - footWorldZ;
          const rLocal = [fl[0], fl[1], fl[2] - state.massProps.com_body_m[2]];
          const vRotBody = cross3(state.angVel, rLocal);
          const vRotWorld = quatRotateVec(state.quat, vRotBody);
          const fVel = [
            state.vel[0] + vRotWorld[0],
            state.vel[1] + vRotWorld[1],
            state.vel[2] + vRotWorld[2] - (onDeck ? state.padPose.heave_vel_mps : 0)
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

      // Proper acceleration (G-load) and structural stress ratio vs material yield strength
      const nonGravFx = state.thrustWorld[0] + state.dragWorld[0] + fContactWorld[0];
      const nonGravFy = state.thrustWorld[1] + state.dragWorld[1] + fContactWorld[1];
      const nonGravFz = state.thrustWorld[2] + state.dragWorld[2] + fContactWorld[2];
      state.gLoad = Math.hypot(nonGravFx, nonGravFy, nonGravFz) / (mass * 9.80665);
      const hullAreaM2 = 2 * Math.PI * R * matSpec.wall_thickness_m;
      const axialStressMpa = (state.thrustN + totalContactN + Math.hypot(...state.dragWorld)) / (hullAreaM2 * 1e6);
      const bendingStressMpa = (Math.hypot(aeroTorque[0], aeroTorque[1]) * R) / (Math.PI * Math.pow(R, 3) * matSpec.wall_thickness_m * 1e6);
      state.stressRatio = clamp((axialStressMpa + bendingStressMpa) / (matSpec.yield_mpa * 0.12), 0, 1.5);

      // Sum forces & integrate translational dynamics
      const ax = nonGravFx / mass;
      const ay = nonGravFy / mass;
      const az = nonGravFz / mass - state.gravityMag;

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
      const vertSpeed = Math.abs(state.vel[2] - state.padPose.heave_vel_mps);
      const radialOffset = Math.hypot(state.pos[0], state.pos[1]);

      if ((state.pos[2] - padZ) < 3.0 && tiltDeg > 42) {
        state.done = true;
        state.outcome = 'crashed';
        break;
      }
      if (totalContactN > 500) {
        const offBarge = cfg.pad_mode === 'droneship' && (Math.abs(state.pos[0]) > 17.5 || Math.abs(state.pos[1]) > 10.5);
        if (offBarge || vertSpeed > 4.6 || horizSpeed > 3.2 || tiltDeg > 20 || state.legDeploy < 0.65) {
          state.done = true;
          state.outcome = 'crashed';
          break;
        }
        if (vertSpeed < 0.72 && horizSpeed < 0.60 && tiltDeg < 9.5 && radialOffset < 15.0) {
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
      pad: {
        position_m: state.padPose.position_m.slice(),
        orientation_wxyz: state.padPose.orientation_wxyz.slice()
      },
      vehicle: buildVehicleMeta(state.massProps),
      environment: buildEnvMeta(),
      samples: history.slice()
    };
  }

  const init = reset(cfg);
  return {
    reset,
    step,
    injectFault,
    getState: () => state,
    getConfig: () => ({ ...cfg }),
    getVehicle: () => init.vehicle,
    exportRecordingV2
  };
}

// Offline G-FOLD Powered-Descent Trajectory Planner (used by Mission Planner & APOGEE Sim)
export function planTrajectory(config = {}) {
  const glideSlopeDeg = Number.isFinite(config.glide_slope_deg) ? config.glide_slope_deg : 62;
  const initPos = Array.isArray(config.initial_pos_m)
    ? config.initial_pos_m.slice()
    : [config.downrange_m ?? 18, config.crossrange_m ?? -10, config.altitude_m ?? 82];
  const initVel = Array.isArray(config.initial_vel_mps)
    ? config.initial_vel_mps.slice()
    : [
      config.vx_mps ?? -initPos[0] * 0.22,
      config.vy_mps ?? -initPos[1] * 0.22,
      config.vz_mps ?? -(Math.abs(config.entry_speed_mps ?? 16.0))
    ];

  const sim = createLiveSimulation({
    planet: config.planet ?? 'earth',
    pad_mode: config.pad_mode ?? 'fixed',
    material_preset: config.material_preset ?? 'al_li_2195',
    propellant_fraction: config.propellant_fraction ?? 0.72,
    engine_count: config.engine_count ?? 1,
    wind_speed_mps: config.wind_speed_mps ?? 4.0,
    wind_dir_deg: config.wind_dir_deg ?? 35,
    turbulence: config.turbulence ?? 0.15,
    initial_pos_m: initPos,
    initial_vel_mps: initVel,
    initial_tilt_deg: config.initial_tilt_deg ?? 5.0,
    seed: config.seed ?? 42,
    policy: config.policy ?? 'gfold'
  });

  const initialMass = sim.getState().massProps.total_mass_kg;
  const initialProp = sim.getState().propKg;

  const points_sim = [];
  const points_three = [];
  const profile = [];
  const samples = [];
  let maxQ = 0;
  let peakG = 0;
  let deltaV = 0;

  let prevSample = sim.exportRecordingV2().samples[0];
  samples.push(prevSample);

  const pushPoint = (s, dtStep) => {
    const [x, y, z] = s.rocket.position_m;
    const alt = Math.max(0, z + VEHICLE_DEFAULTS.foot_z_m);
    const downrange = Math.hypot(x, y);
    const p = s.physics;
    const g = p.g_load ?? 1.0;
    const q = p.dynamic_pressure_pa ?? 0;
    if (q > maxQ) maxQ = q;
    if (g > peakG) peakG = g;
    if (dtStep > 0 && p.mass_kg > 1) {
      deltaV += (p.thrust_n / p.mass_kg) * dtStep;
    }
    points_sim.push([x, y, z]);
    points_three.push([x, z, -y]);
    profile.push({
      time_s: s.time_s,
      alt_m: alt,
      downrange_m: downrange,
      thrust_kn: p.thrust_n / 1000,
      g_load: g,
      dynamic_pressure_pa: q,
      mass_kg: p.mass_kg,
      propellant_kg: p.propellant_kg
    });
  };

  pushPoint(prevSample, 0);

  let res = { done: false, outcome: null, sample: prevSample };
  const dt = 0.05;
  for (let i = 0; i < 900; i++) {
    res = sim.step(dt, config.policy ?? 'gfold');
    samples.push(res.sample);
    if (i % 2 === 0 || res.done) {
      pushPoint(res.sample, dt * (i % 2 === 0 ? 2 : 1));
    }
    if (res.done) break;
  }

  // Enrich profile with velocity magnitude from finite differences
  for (let i = 0; i < profile.length; i++) {
    const i0 = Math.max(0, i - 1);
    const i1 = Math.min(profile.length - 1, i + 1);
    const dTime = Math.max(1e-4, profile[i1].time_s - profile[i0].time_s);
    const p0 = points_sim[i0];
    const p1 = points_sim[i1];
    const vx = (p1[0] - p0[0]) / dTime;
    const vy = (p1[1] - p0[1]) / dTime;
    const vz = (p1[2] - p0[2]) / dTime;
    profile[i].speed_mps = Math.hypot(vx, vy, vz);
    profile[i].vz_mps = vz;
  }

  const finalState = sim.getState();
  const propBurned = Math.max(0, initialProp - finalState.propKg);
  const fuelMarginPct = initialProp > 0 ? (finalState.propKg / initialProp) * 100 : 0;
  const tdError = Math.hypot(finalState.pos[0], finalState.pos[1]);
  const tdSpeed = Math.hypot(finalState.vel[0], finalState.vel[1], finalState.vel[2]);
  const coneHeight = Math.max(60, initPos[2] + 10);
  const coneRadius = coneHeight / Math.tan((clamp(glideSlopeDeg, 25, 85) * Math.PI) / 180);

  return {
    points_sim,
    points_three,
    profile,
    samples,
    glide_slope_cone: {
      radius_m: coneRadius,
      height_m: coneHeight,
      angle_deg: glideSlopeDeg
    },
    summary: {
      feasible: res.outcome === 'landed',
      outcome: res.outcome ?? 'timeout',
      flight_time_s: finalState.time,
      initial_mass_kg: initialMass,
      final_mass_kg: finalState.massProps.total_mass_kg,
      delta_v_mps: deltaV,
      propellant_burned_kg: propBurned,
      remaining_propellant_kg: finalState.propKg,
      fuel_margin_pct: fuelMarginPct,
      max_q_pa: maxQ,
      peak_g: peakG,
      touchdown_error_m: tdError,
      touchdown_speed_mps: tdSpeed,
      glide_slope_deg: glideSlopeDeg
    }
  };
}

// Offline Multi-Policy Head-to-Head Arena Comparison (used by Fleet Arena when server offline)
export function runArenaComparison(config = {}) {
  const scenarioId = config.scenario ?? 'nominal';
  const baseScenario = SCENARIO_PRESETS[scenarioId] ?? SCENARIO_PRESETS.nominal;
  const policies = Array.isArray(config.policies) && config.policies.length > 0
    ? config.policies
    : ['rl', 'gfold', 'autopilot'];
  const seed = Number.isFinite(config.seed) ? config.seed : 42;

  const results = {};
  let bestPolicy = null;
  let bestScore = -Infinity;

  for (const pol of policies) {
    const sim = createLiveSimulation({
      ...baseScenario,
      ...config,
      seed,
      policy: pol
    });
    const initProp = sim.getState().propKg;
    let maxTiltDeg = 0;
    let peakG = 0;
    let res = { done: false, outcome: null };
    for (let i = 0; i < 900; i++) {
      res = sim.step(0.05, pol);
      const st = sim.getState();
      const up = quatRotateVec(st.quat, [0, 0, 1]);
      const tilt = (Math.acos(clamp(up[2], -1, 1)) * 180) / Math.PI;
      if (tilt > maxTiltDeg) maxTiltDeg = tilt;
      if (st.gLoad > peakG) peakG = st.gLoad;
      if (res.done) break;
    }
    const st = sim.getState();
    const rec = sim.exportRecordingV2();
    const tdError = Math.hypot(st.pos[0], st.pos[1]);
    const tdSpeed = Math.hypot(st.vel[0], st.vel[1], st.vel[2]);
    const propBurned = Math.max(0, initProp - st.propKg);
    const landedBonus = res.outcome === 'landed' ? 100 : 0;
    const score = Math.max(
      0,
      landedBonus - tdError * 4.5 - tdSpeed * 6.0 - (propBurned / 30) - Math.max(0, peakG - 2.5) * 4
    );
    results[pol] = {
      policy: pol,
      outcome: res.outcome ?? 'timeout',
      samples: rec.samples,
      vehicle: rec.vehicle,
      environment: rec.environment,
      metrics: {
        touchdown_error_m: tdError,
        propellant_burned_kg: propBurned,
        touchdown_speed_mps: tdSpeed,
        peak_g: peakG,
        max_tilt_deg: maxTiltDeg,
        flight_time_s: st.time,
        mission_score: score
      }
    };
    if (score > bestScore) {
      bestScore = score;
      bestPolicy = pol;
    }
  }

  return {
    scenario: scenarioId,
    seed,
    winner: bestPolicy,
    policies: results
  };
}
