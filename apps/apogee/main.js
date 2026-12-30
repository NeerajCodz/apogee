import * as THREE from 'three';
import { OrbitControls } from './OrbitControls.js';

// ---------------------------------------------------------------------------
// App Switcher Link Adaptation (works both on apogee.server & static dist/)
// ---------------------------------------------------------------------------
function configureAppSwitcher() {
  const isDistStatic = window.location.pathname.includes('/dist/') || window.location.protocol === 'file:';
  document.querySelectorAll('.app-switcher a[data-app]').forEach((a) => {
    const app = a.dataset.app;
    a.href = isDistStatic ? `../${app}/dist/index.html` : `/${app}/`;
  });
}

// ---------------------------------------------------------------------------
// Dynamic @apogee/ui Loader (seamlessly uses packages/ui when present)
// ---------------------------------------------------------------------------
async function loadSharedUI() {
  try {
    const mod = await import('@apogee/ui');
    return mod;
  } catch {
    return null;
  }
}

// ---------------------------------------------------------------------------
// Physical Material & Planet Presets (mirrors packages/material & physics)
// ---------------------------------------------------------------------------
const PLANETS = {
  earth: { name: 'Earth', gravity: 9.80665, rho0: 1.225, scaleHeight: 8500, skyTop: 0x0b223d, skyHorizon: 0x5c89b0, ground: 0x2a353d },
  mars:  { name: 'Mars',  gravity: 3.72076, rho0: 0.020, scaleHeight: 11100, skyTop: 0x2b1712, skyHorizon: 0xa66647, ground: 0x6b3a28 },
  moon:  { name: 'Moon',  gravity: 1.625,   rho0: 0.0,   scaleHeight: 10000, skyTop: 0x020408, skyHorizon: 0x090d14, ground: 0x454950 },
  custom:{ name: 'Custom',gravity: 9.80665, rho0: 1.225, scaleHeight: 8500, skyTop: 0x0b223d, skyHorizon: 0x5c89b0, ground: 0x2a353d },
};

const MATERIALS = {
  al_li_2195:       { label: 'AL-LI 2195',       density: 2700, dryMass: 4200, color: 0xdce4ea, metalness: 0.55, roughness: 0.34 },
  steel_304l:       { label: '304L STAINLESS',   density: 8000, dryMass: 6900, color: 0xc8d2da, metalness: 0.88, roughness: 0.18 },
  carbon_composite: { label: 'CARBON-EPOXY',     density: 1580, dryMass: 3150, color: 0x252c34, metalness: 0.25, roughness: 0.58 },
};

// ---------------------------------------------------------------------------
// Standalone 6-DOF Client Physics Engine (fallback when server/ui offline)
// ---------------------------------------------------------------------------
class LocalRocketSim {
  constructor() {
    this.rocketHeight = 12.0;
    this.rocketRadius = 0.6;
    this.maxPropellantKg = 11000;
    this.maxThrustN = 260000;
    this.ispS = 292;
    this.g0 = 9.80665;
    this.maxGimbalRad = THREE.MathUtils.degToRad(12);
    this.reset({});
  }

  reset(cfg = {}) {
    const planetKey = cfg.planet ?? 'earth';
    const planet = PLANETS[planetKey] ?? PLANETS.earth;
    const matKey = cfg.material_preset ?? 'al_li_2195';
    const mat = MATERIALS[matKey] ?? MATERIALS.al_li_2195;

    this.cfg = {
      planet: planetKey,
      gravity: Number.isFinite(cfg.gravity_mps2) ? cfg.gravity_mps2 : planet.gravity,
      rho0: planet.rho0,
      scaleHeight: planet.scaleHeight,
      material: matKey,
      dryMass: mat.dryMass,
      windSpeed: cfg.wind_speed_mps ?? 6.0,
      windDirRad: THREE.MathUtils.degToRad(cfg.wind_dir_deg ?? 45),
      turbulence: cfg.turbulence ?? 0.2,
    };

    this.time = 0;
    this.fuelFrac = THREE.MathUtils.clamp(cfg.propellant_fraction ?? 0.65, 0.05, 1.0);
    this.propMass = this.maxPropellantKg * this.fuelFrac;

    const alt = cfg.initial_alt_m ?? 80;
    const offX = cfg.initial_offset_m ?? 10;
    const tiltRad = THREE.MathUtils.degToRad(cfg.initial_tilt_deg ?? 6);

    // Z-up physics coordinates
    this.pos = [offX, -offX * 0.25, alt];
    this.vel = [-offX * 0.12, offX * 0.03, -8.0];
    this.euler = [0, tiltRad, 0]; // roll, pitch, yaw (rad)
    this.angVel = [0, 0, 0];
    this.gimbal = [0, 0];
    this.throttle = 0.55;
    this.rcsRoll = 0;
    this.gridFin = [0, 0, 0];
    this.nozzleTempK = 1400;
    this.legDeploy = 0;
    this.done = false;
    this.outcome = null;
    this.windVec = [0, 0, 0];
    this.forces = { thrust: [0, 0, 0], drag: [0, 0, 0], gravity: [0, 0, 0] };
    this.qPa = 0;
    this.massFlow = 0;
    return this.snapshot();
  }

  computeMassProps() {
    const dry = this.cfg.dryMass;
    const prop = Math.max(0, this.propMass);
    const total = dry + prop;
    const comDry = 5.4;
    const comProp = 2.1 + 3.4 * this.fuelFrac;
    const comZ = (dry * comDry + prop * comProp) / total;
    const copZ = 7.6;
    const Ixy = (total * (this.rocketHeight ** 2)) / 12 + dry * ((comDry - comZ) ** 2) + prop * ((comProp - comZ) ** 2);
    const Iz = 0.5 * total * (this.rocketRadius ** 2);
    return { total, dry, prop, comZ, copZ, Ixy, Iz };
  }

  computeAutopilot(mode = 'autopilot') {
    const { total, comZ } = this.computeMassProps();
    const g = this.cfg.gravity;
    const agl = Math.max(0, this.pos[2] - comZ);
    const hoverThrottle = (total * g) / this.maxThrustN;

    // Target descent velocity schedule (smooth exponential flare near pad)
    const targetVz = agl > 25 ? -Math.min(14, 2.2 + 0.14 * agl)
      : agl > 4 ? -(0.8 + 0.24 * agl)
      : -0.55;

    const kpZ = mode === 'rl' ? 0.115 : 0.095;
    const vzErr = targetVz - this.vel[2];
    const throttle = THREE.MathUtils.clamp(hoverThrottle + kpZ * vzErr, 0.08, 1.0);

    // Lateral guidance -> desired tilt angles
    const lateralGain = agl > 3 ? 0.022 : 0.008;
    const velGain = 0.068;
    const maxTilt = agl > 12 ? 0.34 : 0.14;

    const desPitch = THREE.MathUtils.clamp(-lateralGain * this.pos[0] - velGain * this.vel[0] - 0.003 * this.windVec[0], -maxTilt, maxTilt);
    const desRoll = THREE.MathUtils.clamp(lateralGain * this.pos[1] + velGain * this.vel[1] + 0.003 * this.windVec[1], -maxTilt, maxTilt);

    const pitchCmd = THREE.MathUtils.clamp(-2.8 * (desPitch - this.euler[1]) + 1.45 * this.angVel[1], -1, 1);
    const yawCmd = THREE.MathUtils.clamp(2.8 * (desRoll - this.euler[0]) - 1.45 * this.angVel[0], -1, 1);
    const rollCmd = THREE.MathUtils.clamp(-0.6 * this.euler[2] - 0.9 * this.angVel[2], -1, 1);

    return [throttle * 2 - 1, pitchCmd, yawCmd, rollCmd];
  }

  step(dt, action) {
    if (this.done) return this.snapshot();
    const { total, comZ, copZ, Ixy, Iz } = this.computeMassProps();

    const thrCmd = THREE.MathUtils.clamp((action[0] + 1) * 0.5, 0, 1);
    const gPitchTarget = THREE.MathUtils.clamp(action[1], -1, 1) * this.maxGimbalRad;
    const gYawTarget = THREE.MathUtils.clamp(action[2], -1, 1) * this.maxGimbalRad;
    this.rcsRoll = THREE.MathUtils.clamp(action[3], -1, 1);

    // First-order TVC actuator lag
    const alpha = Math.min(1, dt / 0.06);
    this.gimbal[0] += (gPitchTarget - this.gimbal[0]) * alpha;
    this.gimbal[1] += (gYawTarget - this.gimbal[1]) * alpha;
    this.throttle = this.propMass > 0.5 ? thrCmd : 0;

    // Atmosphere & Wind with Dryden-like gusting
    const alt = Math.max(0, this.pos[2]);
    const rho = this.cfg.rho0 * Math.exp(-alt / this.cfg.scaleHeight);
    const gust = 1 + this.cfg.turbulence * 0.45 * Math.sin(this.time * 1.7 + alt * 0.08) * Math.cos(this.time * 0.9);
    const wMag = this.cfg.windSpeed * Math.max(0, gust);
    this.windVec = [wMag * Math.cos(this.cfg.windDirRad), wMag * Math.sin(this.cfg.windDirRad), 0];

    // Relative air velocity
    const vRel = [this.vel[0] - this.windVec[0], this.vel[1] - this.windVec[1], this.vel[2] - this.windVec[2]];
    const vMag = Math.hypot(...vRel);
    this.qPa = 0.5 * rho * vMag * vMag;

    // Aerodynamic drag + restoring moment from CoP vs CoM
    const area = Math.PI * this.rocketRadius * this.rocketRadius;
    const cd = 0.72 + 1.4 * (Math.abs(this.euler[0]) + Math.abs(this.euler[1]));
    const dragMag = this.qPa * area * cd;
    const drag = vMag > 1e-3 ? vRel.map((v) => (-dragMag * v) / vMag) : [0, 0, 0];

    // Thrust vector in world frame (small-angle + exact Euler pitch/roll)
    const thrustMag = this.throttle * this.maxThrustN;
    this.massFlow = thrustMag / (this.ispS * this.g0);
    this.propMass = Math.max(0, this.propMass - this.massFlow * dt);
    this.fuelFrac = this.propMass / this.maxPropellantKg;

    const pitchTotal = this.euler[1] + this.gimbal[0];
    const rollTotal = this.euler[0] - this.gimbal[1];
    const thrust = [
      thrustMag * Math.sin(pitchTotal) * Math.cos(rollTotal),
      -thrustMag * Math.sin(rollTotal),
      thrustMag * Math.cos(pitchTotal) * Math.cos(rollTotal),
    ];

    const grav = [0, 0, -total * this.cfg.gravity];
    this.forces = { thrust, drag, gravity: grav };

    // Linear acceleration
    for (let i = 0; i < 3; i++) {
      const a = (thrust[i] + drag[i] + grav[i]) / total;
      this.vel[i] += a * dt;
      this.pos[i] += this.vel[i] * dt;
    }

    // Rotational dynamics: TVC lever arm (comZ) + aerodynamic moment (copZ - comZ) + damping
    const lever = Math.max(1.2, comZ);
    const aeroMomentArm = copZ - comZ;
    const tauPitch = -thrustMag * Math.sin(this.gimbal[0]) * lever - drag[0] * aeroMomentArm * 0.12 - 2200 * this.angVel[1];
    const tauRoll = thrustMag * Math.sin(this.gimbal[1]) * lever - drag[1] * aeroMomentArm * 0.12 - 2200 * this.angVel[0];
    const tauYaw = this.rcsRoll * 4200 - 450 * this.angVel[2];

    this.angVel[0] += (tauRoll / Ixy) * dt;
    this.angVel[1] += (tauPitch / Ixy) * dt;
    this.angVel[2] += (tauYaw / Iz) * dt;
    for (let i = 0; i < 3; i++) {
      this.euler[i] += this.angVel[i] * dt;
    }

    this.gridFin = [
      THREE.MathUtils.clamp(-this.angVel[1] * 0.6, -0.35, 0.35),
      THREE.MathUtils.clamp(this.angVel[0] * 0.6, -0.35, 0.35),
      THREE.MathUtils.clamp(this.rcsRoll * 0.3, -0.35, 0.35),
    ];

    const targetTemp = 340 + 1850 * Math.pow(this.throttle, 0.72);
    this.nozzleTempK += (targetTemp - this.nozzleTempK) * Math.min(1, dt * 2.5);

    const agl = this.pos[2] - comZ;
    if (agl < 22) {
      this.legDeploy = Math.min(1, this.legDeploy + dt * 0.9);
    }

    this.time += dt;

    // Ground contact / outcome check
    const padRadius = 15.0;
    const horizDist = Math.hypot(this.pos[0], this.pos[1]);
    const tiltDeg = THREE.MathUtils.radToDeg(Math.hypot(this.euler[0], this.euler[1]));
    if (agl <= 0.05) {
      this.pos[2] = comZ;
      const vVert = Math.abs(this.vel[2]);
      const vHoriz = Math.hypot(this.vel[0], this.vel[1]);
      this.done = true;
      this.throttle = 0;
      if (vVert <= 2.6 && vHoriz <= 1.6 && tiltDeg <= 9.5 && horizDist <= padRadius) {
        this.outcome = 'landed';
        this.vel = [0, 0, 0];
        this.angVel = [0, 0, 0];
      } else {
        this.outcome = 'crashed';
      }
    } else if (horizDist > 160 || this.pos[2] > 320) {
      this.done = true;
      this.outcome = 'out_of_bounds';
    } else if (this.time > 90) {
      this.done = true;
      this.outcome = 'timeout';
    }

    return this.snapshot();
  }

  snapshot() {
    const { total, dry, comZ, copZ } = this.computeMassProps();
    const q = new THREE.Quaternion().setFromEuler(new THREE.Euler(this.euler[0], this.euler[1], this.euler[2], 'XYZ'));
    const tiltDeg = THREE.MathUtils.radToDeg(Math.hypot(this.euler[0], this.euler[1]));
    const agl = Math.max(0, this.pos[2] - comZ);
    return {
      time_s: this.time,
      rocket: {
        position_m: [...this.pos],
        orientation_wxyz: [q.w, q.x, q.y, q.z],
        velocity_mps: [...this.vel],
        angular_velocity_radps: [...this.angVel],
      },
      action: [this.throttle * 2 - 1, this.gimbal[0] / this.maxGimbalRad, this.gimbal[1] / this.maxGimbalRad, this.rcsRoll],
      outcome: this.outcome,
      physics: {
        mass_kg: total,
        dry_mass_kg: dry,
        fuel_fraction: this.fuelFrac,
        com_z_m: comZ,
        cop_z_m: copZ,
        altitude_agl_m: agl,
        tilt_deg: tiltDeg,
        throttle: this.throttle,
        thrust_n: this.throttle * this.maxThrustN,
        gimbal_rad: [...this.gimbal],
        grid_fin_rad: [...this.gridFin],
        nozzle_temp_k: this.nozzleTempK,
        leg_deploy: this.legDeploy,
        dynamic_pressure_pa: this.qPa,
        mass_flow_kgps: this.massFlow,
        wind_mps: [...this.windVec],
        forces: this.forces,
      },
    };
  }
}

// ---------------------------------------------------------------------------
// High-Craft Procedural 3D Rocket + Environment + Particles Fallback
// (Automatically delegates to @apogee/ui once packages/ui is merged!)
// ---------------------------------------------------------------------------
function createFallbackRocket(materialPreset = 'al_li_2195') {
  const root = new THREE.Group();
  const matInfo = MATERIALS[materialPreset] ?? MATERIALS.al_li_2195;

  const hullMat = new THREE.MeshStandardMaterial({
    color: matInfo.color,
    metalness: matInfo.metalness,
    roughness: matInfo.roughness,
    transparent: false,
    opacity: 1,
  });
  const darkMat = new THREE.MeshStandardMaterial({ color: 0x1e2833, metalness: 0.72, roughness: 0.35 });
  const accentMat = new THREE.MeshStandardMaterial({ color: 0xff7a3d, metalness: 0.3, roughness: 0.45 });
  const nozzleMat = new THREE.MeshStandardMaterial({
    color: 0x3b4048,
    metalness: 0.85,
    roughness: 0.25,
    emissive: new THREE.Color(0xff5511),
    emissiveIntensity: 0.2,
  });

  // 12 m booster centered around mid-height (local Y = 0 is vehicle midplane, shifted by CoM dynamically)
  const hull = new THREE.Mesh(new THREE.CylinderGeometry(0.6, 0.62, 9.4, 36, 1, false), hullMat);
  hull.position.y = 0.2;
  hull.castShadow = true;
  hull.receiveShadow = true;
  root.add(hull);

  // Interstage & Avionics Dome
  const interstage = new THREE.Mesh(new THREE.CylinderGeometry(0.61, 0.61, 1.4, 32), darkMat);
  interstage.position.y = 5.45;
  interstage.castShadow = true;
  root.add(interstage);

  const dome = new THREE.Mesh(new THREE.SphereGeometry(0.61, 32, 16, 0, Math.PI * 2, 0, Math.PI * 0.5), hullMat);
  dome.position.y = 6.12;
  root.add(dome);

  // Orange mission stripe & raceway cable conduit
  const stripe = new THREE.Mesh(new THREE.CylinderGeometry(0.612, 0.612, 0.32, 32), accentMat);
  stripe.position.y = 4.35;
  root.add(stripe);

  const raceway = new THREE.Mesh(new THREE.BoxGeometry(0.08, 8.8, 0.1), darkMat);
  raceway.position.set(0.6, 0.2, 0);
  root.add(raceway);

  // Internal Propellant Tanks (visible in X-Ray Cutaway mode)
  const tanksGroup = new THREE.Group();
  const loxMat = new THREE.MeshPhysicalMaterial({ color: 0x3fdcc5, roughness: 0.15, metalness: 0.1, transparent: true, opacity: 0.82 });
  const rp1Mat = new THREE.MeshPhysicalMaterial({ color: 0xff9b42, roughness: 0.2, metalness: 0.1, transparent: true, opacity: 0.82 });
  const loxTank = new THREE.Mesh(new THREE.CylinderGeometry(0.46, 0.46, 4.0, 24), loxMat);
  loxTank.position.y = 2.0;
  const rp1Tank = new THREE.Mesh(new THREE.CylinderGeometry(0.46, 0.46, 3.0, 24), rp1Mat);
  rp1Tank.position.y = -2.0;
  tanksGroup.add(loxTank, rp1Tank);
  tanksGroup.visible = false;
  root.add(tanksGroup);

  // 4 Articulated Titanium Grid Fins
  const gridFins = [];
  for (let i = 0; i < 4; i++) {
    const angle = (i * Math.PI) / 2 + Math.PI / 4;
    const pivot = new THREE.Group();
    pivot.position.set(Math.cos(angle) * 0.62, 4.85, Math.sin(angle) * 0.62);
    pivot.rotation.y = -angle;
    const fin = new THREE.Mesh(new THREE.BoxGeometry(0.62, 0.08, 0.46), darkMat);
    fin.position.x = 0.34;
    fin.castShadow = true;
    pivot.add(fin);
    root.add(pivot);
    gridFins.push(pivot);
  }

  // Octaweb Thrust Skirt & Parabolic Gimbaled Engine Bell
  const skirt = new THREE.Mesh(new THREE.CylinderGeometry(0.63, 0.72, 0.9, 24), darkMat);
  skirt.position.y = -4.85;
  root.add(skirt);

  const gimbalPivot = new THREE.Group();
  gimbalPivot.position.y = -5.2;
  const bellPts = [
    new THREE.Vector2(0.14, 0.0),
    new THREE.Vector2(0.24, -0.3),
    new THREE.Vector2(0.38, -0.75),
    new THREE.Vector2(0.48, -1.15),
  ];
  const bell = new THREE.Mesh(new THREE.LatheGeometry(bellPts, 28), nozzleMat);
  bell.castShadow = true;
  gimbalPivot.add(bell);
  root.add(gimbalPivot);

  // 4 Articulated Hydraulic Landing Legs
  const legs = [];
  for (let i = 0; i < 4; i++) {
    const angle = (i * Math.PI) / 2;
    const hinge = new THREE.Group();
    hinge.position.set(Math.cos(angle) * 0.64, -4.6, Math.sin(angle) * 0.64);
    hinge.rotation.y = -angle;

    const legArm = new THREE.Group();
    const strut = new THREE.Mesh(new THREE.CylinderGeometry(0.055, 0.04, 2.35, 10), darkMat);
    strut.position.set(0.08, 1.15, 0);
    strut.castShadow = true;
    const pad = new THREE.Mesh(new THREE.CylinderGeometry(0.2, 0.24, 0.09, 12), accentMat);
    pad.position.set(0.08, 2.32, 0);
    legArm.add(strut, pad);
    hinge.add(legArm);
    root.add(hinge);
    legs.push(legArm);
  }

  return {
    group: root,
    setMaterialPreset(key) {
      const m = MATERIALS[key] ?? MATERIALS.al_li_2195;
      hullMat.color.setHex(m.color);
      hullMat.metalness = m.metalness;
      hullMat.roughness = m.roughness;
    },
    setGimbal(gx, gy) {
      gimbalPivot.rotation.z = gx;
      gimbalPivot.rotation.x = gy;
    },
    setNozzleTemp(tempK) {
      const norm = THREE.MathUtils.clamp((tempK - 700) / 1400, 0, 1);
      nozzleMat.emissiveIntensity = norm * 2.2;
      nozzleMat.emissive.setHSL(0.05 + norm * 0.06, 1.0, 0.48);
    },
    setLegDeploy(frac) {
      const angle = THREE.MathUtils.lerp(0.06, 2.35, THREE.MathUtils.clamp(frac, 0, 1));
      for (const arm of legs) arm.rotation.z = -angle;
    },
    setGridFinDeflection(pitch, yaw, roll) {
      gridFins.forEach((fin, i) => {
        fin.rotation.x = (i % 2 === 0 ? pitch : yaw) + roll * 0.5;
      });
    },
    setTankLevels(lox, fuel) {
      const lf = Math.max(0.03, lox);
      const rf = Math.max(0.03, fuel);
      loxTank.scale.y = lf;
      loxTank.position.y = 0.0 + 2.0 * lf;
      rp1Tank.scale.y = rf;
      rp1Tank.position.y = -3.5 + 1.5 * rf;
    },
    setCutaway(enabled) {
      hullMat.transparent = enabled;
      hullMat.opacity = enabled ? 0.24 : 1.0;
      hullMat.depthWrite = !enabled;
      tanksGroup.visible = enabled;
    },
  };
}

function createFallbackEnvironment(scene) {
  scene.fog = new THREE.FogExp2(0x0b1622, 0.0024);
  const hemi = new THREE.HemisphereLight(0x8dc2f0, 0x1a2632, 0.85);
  scene.add(hemi);

  const sun = new THREE.DirectionalLight(0xfff1dc, 2.4);
  sun.position.set(55, 95, 42);
  sun.castShadow = true;
  sun.shadow.mapSize.set(2048, 2048);
  sun.shadow.camera.near = 10;
  sun.shadow.camera.far = 260;
  const d = 55;
  sun.shadow.camera.left = -d;
  sun.shadow.camera.right = d;
  sun.shadow.camera.top = d;
  sun.shadow.camera.bottom = -d;
  scene.add(sun);

  const exhaustLight = new THREE.PointLight(0xff8c42, 0, 55, 1.5);
  scene.add(exhaustLight);

  // Terrain & Concrete Pad
  const terrainMat = new THREE.MeshStandardMaterial({ color: 0x202c35, roughness: 0.94, metalness: 0.04 });
  const terrain = new THREE.Mesh(new THREE.CircleGeometry(320, 64), terrainMat);
  terrain.rotation.x = -Math.PI / 2;
  terrain.position.y = -0.08;
  terrain.receiveShadow = true;
  scene.add(terrain);

  const pad = new THREE.Mesh(
    new THREE.CylinderGeometry(16, 17, 0.22, 48),
    new THREE.MeshStandardMaterial({ color: 0x35434f, roughness: 0.82, metalness: 0.12 }),
  );
  pad.position.y = -0.04;
  pad.receiveShadow = true;
  scene.add(pad);

  // Landing Bullseye Rings
  const ringMatA = new THREE.MeshBasicMaterial({ color: 0xff8a4c, side: THREE.DoubleSide });
  const ringMatB = new THREE.MeshBasicMaterial({ color: 0x3fdcc5, side: THREE.DoubleSide });
  const r1 = new THREE.Mesh(new THREE.RingGeometry(4.8, 5.15, 64), ringMatA);
  r1.rotation.x = -Math.PI / 2;
  r1.position.y = 0.085;
  const r2 = new THREE.Mesh(new THREE.RingGeometry(11.6, 11.9, 64), ringMatB);
  r2.rotation.x = -Math.PI / 2;
  r2.position.y = 0.085;
  scene.add(r1, r2);

  // Perimeter Beacons & Animated Windsock
  for (let i = 0; i < 8; i++) {
    const a = (i * Math.PI) / 4;
    const beacon = new THREE.Mesh(
      new THREE.SphereGeometry(0.24, 12, 8),
      new THREE.MeshBasicMaterial({ color: i % 2 === 0 ? 0xff7b39 : 0x3fdcc5 }),
    );
    beacon.position.set(Math.cos(a) * 15.4, 0.35, Math.sin(a) * 15.4);
    scene.add(beacon);
  }

  const pole = new THREE.Mesh(new THREE.CylinderGeometry(0.08, 0.1, 6.5, 8), new THREE.MeshStandardMaterial({ color: 0x8ea7b8 }));
  pole.position.set(20, 3.25, -14);
  const sockPivot = new THREE.Group();
  sockPivot.position.set(20, 6.3, -14);
  const sock = new THREE.Mesh(
    new THREE.ConeGeometry(0.45, 2.6, 12, 1, true),
    new THREE.MeshStandardMaterial({ color: 0xff6e38, side: THREE.DoubleSide, roughness: 0.7 }),
  );
  sock.rotation.z = -Math.PI / 2;
  sock.position.x = 1.3;
  sockPivot.add(sock);
  scene.add(pole, sockPivot);

  return {
    exhaustLight,
    setPlanet(key) {
      const p = PLANETS[key] ?? PLANETS.earth;
      scene.background = new THREE.Color(p.skyTop);
      scene.fog.color.setHex(p.skyTop);
      terrainMat.color.setHex(p.ground);
    },
    updateWind(windVec, t) {
      const mag = Math.hypot(windVec[0], windVec[1]);
      const yaw = Math.atan2(-windVec[1], windVec[0]);
      sockPivot.rotation.y = yaw + Math.sin(t * 4) * 0.08;
      sock.rotation.z = -THREE.MathUtils.lerp(0.25, Math.PI / 2, Math.min(1, mag / 18));
    },
  };
}

function createFallbackParticles(scene) {
  const maxExhaust = 240;
  const exPos = new Float32Array(maxExhaust * 3);
  const exCol = new Float32Array(maxExhaust * 3);
  const exVel = [];
  const exLife = new Float32Array(maxExhaust);
  for (let i = 0; i < maxExhaust; i++) {
    exVel.push(new THREE.Vector3());
    exLife[i] = 0;
  }

  const exGeo = new THREE.BufferGeometry();
  exGeo.setAttribute('position', new THREE.BufferAttribute(exPos, 3));
  exGeo.setAttribute('color', new THREE.BufferAttribute(exCol, 3));
  const exMat = new THREE.PointsMaterial({
    size: 1.45,
    vertexColors: true,
    transparent: true,
    opacity: 0.88,
    blending: THREE.AdditiveBlending,
    depthWrite: false,
  });
  const exPoints = new THREE.Points(exGeo, exMat);
  scene.add(exPoints);

  // Wind streaks
  const maxWind = 90;
  const wPos = new Float32Array(maxWind * 3);
  for (let i = 0; i < maxWind; i++) {
    wPos[i * 3] = (Math.random() - 0.5) * 90;
    wPos[i * 3 + 1] = 2 + Math.random() * 85;
    wPos[i * 3 + 2] = (Math.random() - 0.5) * 90;
  }
  const wGeo = new THREE.BufferGeometry();
  wGeo.setAttribute('position', new THREE.BufferAttribute(wPos, 3));
  const wPoints = new THREE.Points(wGeo, new THREE.PointsMaterial({ color: 0x99d6f2, size: 0.42, transparent: true, opacity: 0.35 }));
  scene.add(wPoints);

  let cursor = 0;
  return {
    setVisible(v) {
      exPoints.visible = v;
      wPoints.visible = v;
    },
    update(dt, state) {
      const { nozzleWorld, thrustDirWorld, throttle, windThree, agl } = state;
      const emitCount = throttle > 0.02 ? Math.ceil(throttle * 12) : 0;
      for (let e = 0; e < emitCount; e++) {
        const i = cursor++ % maxExhaust;
        exPos[i * 3] = nozzleWorld.x + (Math.random() - 0.5) * 0.35;
        exPos[i * 3 + 1] = nozzleWorld.y;
        exPos[i * 3 + 2] = nozzleWorld.z + (Math.random() - 0.5) * 0.35;
        const speed = 26 + throttle * 32;
        exVel[i].copy(thrustDirWorld).multiplyScalar(-speed)
          .add(new THREE.Vector3((Math.random() - 0.5) * 4.5, (Math.random() - 0.5) * 2, (Math.random() - 0.5) * 4.5));
        exLife[i] = 0.25 + Math.random() * 0.4;
      }

      for (let i = 0; i < maxExhaust; i++) {
        if (exLife[i] > 0) {
          exLife[i] -= dt;
          exPos[i * 3] += exVel[i].x * dt;
          exPos[i * 3 + 1] += exVel[i].y * dt;
          exPos[i * 3 + 2] += exVel[i].z * dt;
          // Pad impingement radial blast spread!
          if (exPos[i * 3 + 1] < 0.25) {
            exPos[i * 3 + 1] = 0.25;
            const dx = exPos[i * 3] - nozzleWorld.x;
            const dz = exPos[i * 3 + 2] - nozzleWorld.z;
            const d = Math.hypot(dx, dz) + 0.1;
            exVel[i].x = (dx / d) * (14 + throttle * 18);
            exVel[i].z = (dz / d) * (14 + throttle * 18);
            exVel[i].y = 1.6 + Math.random() * 2.5;
          }
          const t = THREE.MathUtils.clamp(exLife[i] / 0.65, 0, 1);
          const nearGround = exPos[i * 3 + 1] < 1.2 && agl < 22;
          exCol[i * 3] = nearGround ? 0.85 * t : 1.0 * t;
          exCol[i * 3 + 1] = nearGround ? 0.72 * t : (0.42 + 0.55 * t) * t;
          exCol[i * 3 + 2] = nearGround ? 0.62 * t : 0.22 * t * t;
        } else {
          exPos[i * 3 + 1] = -999;
        }
      }
      exGeo.attributes.position.needsUpdate = true;
      exGeo.attributes.color.needsUpdate = true;

      for (let i = 0; i < maxWind; i++) {
        wPos[i * 3] += windThree.x * dt * 1.4;
        wPos[i * 3 + 2] += windThree.z * dt * 1.4;
        if (Math.abs(wPos[i * 3]) > 48) wPos[i * 3] *= -0.95;
        if (Math.abs(wPos[i * 3 + 2]) > 48) wPos[i * 3 + 2] *= -0.95;
      }
      wGeo.attributes.position.needsUpdate = true;
    },
  };
}

function createFallbackVectors(scene) {
  const group = new THREE.Group();
  const comMarker = new THREE.Mesh(new THREE.SphereGeometry(0.32, 16, 12), new THREE.MeshBasicMaterial({ color: 0xffd166 }));
  const copMarker = new THREE.Mesh(new THREE.SphereGeometry(0.28, 16, 12), new THREE.MeshBasicMaterial({ color: 0x3fdcc5 }));
  const thrustArrow = new THREE.ArrowHelper(new THREE.Vector3(0, 1, 0), new THREE.Vector3(), 5, 0xff8a4c, 1.1, 0.55);
  const dragArrow = new THREE.ArrowHelper(new THREE.Vector3(0, 1, 0), new THREE.Vector3(), 2, 0x3fdcc5, 0.8, 0.45);
  const gravArrow = new THREE.ArrowHelper(new THREE.Vector3(0, -1, 0), new THREE.Vector3(), 4, 0x9e8cff, 0.9, 0.45);
  group.add(comMarker, copMarker, thrustArrow, dragArrow, gravArrow);
  scene.add(group);

  const trailGeo = new THREE.BufferGeometry();
  const trailLine = new THREE.Line(trailGeo, new THREE.LineBasicMaterial({ color: 0x3fdcc5, transparent: true, opacity: 0.85 }));
  scene.add(trailLine);

  const trailPts = [];
  return {
    setVisible(v) { group.visible = v; },
    setTrailVisible(v) { trailLine.visible = v; },
    clearTrail() {
      trailPts.length = 0;
      trailGeo.setFromPoints([]);
    },
    update(posThree, quatThree, phys) {
      comMarker.position.copy(posThree);
      const up = new THREE.Vector3(0, 1, 0).applyQuaternion(quatThree);
      copMarker.position.copy(posThree).addScaledVector(up, (phys.cop_z_m ?? 7.6) - (phys.com_z_m ?? 5.1));

      const f = phys.forces ?? { thrust: [0, 0, phys.thrust_n ?? 0], drag: [0, 0, 0], gravity: [0, 0, -(phys.mass_kg ?? 8000) * 9.81] };
      const toThree = (v) => new THREE.Vector3(v[0], v[2], -v[1]);

      const tVec = toThree(f.thrust);
      thrustArrow.position.copy(posThree);
      if (tVec.length() > 100) {
        thrustArrow.visible = true;
        thrustArrow.setDirection(tVec.clone().normalize());
        thrustArrow.setLength(Math.min(14, tVec.length() / 24000), 1.0, 0.5);
      } else {
        thrustArrow.visible = false;
      }

      const dVec = toThree(f.drag);
      dragArrow.position.copy(copMarker.position);
      if (dVec.length() > 40) {
        dragArrow.visible = true;
        dragArrow.setDirection(dVec.clone().normalize());
        dragArrow.setLength(Math.min(8, dVec.length() / 4000), 0.7, 0.35);
      } else {
        dragArrow.visible = false;
      }

      const gVec = toThree(f.gravity);
      gravArrow.position.copy(posThree);
      gravArrow.setDirection(gVec.length() > 1 ? gVec.clone().normalize() : new THREE.Vector3(0, -1, 0));
      gravArrow.setLength(Math.min(10, gVec.length() / 24000), 0.9, 0.45);

      if (trailPts.length === 0 || trailPts[trailPts.length - 1].distanceTo(posThree) > 0.35) {
        trailPts.push(posThree.clone());
        if (trailPts.length > 600) trailPts.shift();
        trailGeo.setFromPoints(trailPts);
      }
    },
  };
}

// ---------------------------------------------------------------------------
// SVG Engineering Sparkline Renderer
// ---------------------------------------------------------------------------
function renderDualSparkline(svgEl, seriesA, seriesB, colorA, colorB) {
  const W = 280, H = 74, pad = 6;
  if (!seriesA.length) {
    svgEl.innerHTML = '';
    return;
  }
  const makePath = (arr) => {
    const min = Math.min(...arr);
    const max = Math.max(...arr);
    const span = Math.max(1e-4, max - min);
    return arr.map((v, i) => {
      const x = pad + (i / Math.max(1, arr.length - 1)) * (W - pad * 2);
      const y = H - pad - ((v - min) / span) * (H - pad * 2);
      return `${i === 0 ? 'M' : 'L'}${x.toFixed(1)},${y.toFixed(1)}`;
    }).join(' ');
  };
  const grid = `<line x1="0" y1="${H * 0.25}" x2="${W}" y2="${H * 0.25}" stroke="#162634" stroke-dasharray="3 3"/>
    <line x1="0" y1="${H * 0.5}" x2="${W}" y2="${H * 0.5}" stroke="#162634" stroke-dasharray="3 3"/>
    <line x1="0" y1="${H * 0.75}" x2="${W}" y2="${H * 0.75}" stroke="#162634" stroke-dasharray="3 3"/>`;
  const pathA = `<path d="${makePath(seriesA)}" fill="none" stroke="${colorA}" stroke-width="1.75"/>`;
  const pathB = seriesB?.length ? `<path d="${makePath(seriesB)}" fill="none" stroke="${colorB}" stroke-width="1.5" opacity="0.88"/>` : '';
  svgEl.innerHTML = grid + pathA + pathB;
}

// ---------------------------------------------------------------------------
// Main Application Controller
// ---------------------------------------------------------------------------
async function boot() {
  configureAppSwitcher();
  const sharedUI = await loadSharedUI();

  // DOM Elements
  const el = {
    viewport: document.getElementById('viewport'),
    backendBadge: document.getElementById('backend-badge'),
    backendLabel: document.getElementById('backend-label'),
    outcomeChip: document.getElementById('outcome-chip'),
    btnPlay: document.getElementById('btn-play'),
    btnReset: document.getElementById('btn-reset'),
    btnRollout: document.getElementById('btn-rollout'),
    btnExport: document.getElementById('btn-export'),
    btnImport: document.getElementById('btn-import'),
    fileInput: document.getElementById('file-input'),
    planetSelect: document.getElementById('planet-select'),
    materialSelect: document.getElementById('material-select'),
    slGravity: document.getElementById('sl-gravity'),
    slWind: document.getElementById('sl-wind'),
    slWindDir: document.getElementById('sl-wind-dir'),
    slTurb: document.getElementById('sl-turb'),
    slFuel: document.getElementById('sl-fuel'),
    slAlt: document.getElementById('sl-alt'),
    slOffset: document.getElementById('sl-offset'),
    slTilt: document.getElementById('sl-tilt'),
    valGravity: document.getElementById('val-gravity'),
    valWind: document.getElementById('val-wind'),
    valWindDir: document.getElementById('val-wind-dir'),
    valTurb: document.getElementById('val-turb'),
    valFuel: document.getElementById('val-fuel'),
    valAlt: document.getElementById('val-alt'),
    valOffset: document.getElementById('val-offset'),
    valTilt: document.getElementById('val-tilt'),
    chkCutaway: document.getElementById('chk-cutaway'),
    chkVectors: document.getElementById('chk-vectors'),
    chkParticles: document.getElementById('chk-particles'),
    chkTrail: document.getElementById('chk-trail'),
    camLabel: document.getElementById('cam-label'),
    manualHud: document.getElementById('manual-hud'),
    barThrottle: document.getElementById('bar-throttle'),
    lblThrottle: document.getElementById('lbl-throttle'),
    lblGimbal: document.getElementById('lbl-gimbal'),
    hudTime: document.getElementById('hud-time'),
    hudPhase: document.getElementById('hud-phase'),
    hudFps: document.getElementById('hud-fps'),
    hudAlt: document.getElementById('hud-alt'),
    hudVz: document.getElementById('hud-vz'),
    hudVxy: document.getElementById('hud-vxy'),
    hudTilt: document.getElementById('hud-tilt'),
    matChip: document.getElementById('mat-chip'),
    tMass: document.getElementById('t-mass'),
    tFuel: document.getElementById('t-fuel'),
    tCom: document.getElementById('t-com'),
    tCop: document.getElementById('t-cop'),
    tThrust: document.getElementById('t-thrust'),
    tTemp: document.getElementById('t-temp'),
    tQ: document.getElementById('t-q'),
    tDist: document.getElementById('t-dist'),
    tBurn: document.getElementById('t-burn'),
    barLox: document.getElementById('bar-lox'),
    lblLox: document.getElementById('lbl-lox'),
    barRp1: document.getElementById('bar-rp1'),
    lblRp1: document.getElementById('lbl-rp1'),
    sparkAlt: document.getElementById('spark-alt'),
    sparkCtrl: document.getElementById('spark-ctrl'),
    sparkMass: document.getElementById('spark-mass'),
    scrubber: document.getElementById('scrubber'),
    scrubSource: document.getElementById('scrub-source'),
    scrubFrame: document.getElementById('scrub-frame'),
    simSpeed: document.getElementById('sim-speed'),
    toast: document.getElementById('toast'),
  };

  function showToast(msg) {
    el.toast.textContent = msg;
    el.toast.hidden = false;
    clearTimeout(showToast._t);
    showToast._t = setTimeout(() => { el.toast.hidden = true; }, 3200);
  }

  // Three.js Scene Setup
  const scene = new THREE.Scene();
  const camera = new THREE.PerspectiveCamera(48, 1, 0.2, 1200);
  camera.position.set(34, 24, 38);

  const renderer = new THREE.WebGLRenderer({ antialias: true, powerPreference: 'high-performance' });
  renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
  renderer.shadowMap.enabled = true;
  renderer.shadowMap.type = THREE.PCFSoftShadowMap;
  renderer.toneMapping = THREE.ACESFilmicToneMapping;
  renderer.toneMappingExposure = 1.08;
  el.viewport.appendChild(renderer.domElement);

  const controls = new OrbitControls(camera, renderer.domElement);
  controls.enableDamping = true;
  controls.maxPolarAngle = Math.PI * 0.495;
  controls.target.set(0, 14, 0);

  // Use @apogee/ui modules if loaded, else graceful procedural PBR fallback
  const env = sharedUI?.createLandingComplex ? sharedUI.createLandingComplex(scene) : createFallbackEnvironment(scene);
  const rocket = sharedUI?.createRealisticRocket
    ? sharedUI.createRealisticRocket({ materialPreset: 'al_li_2195' })
    : createFallbackRocket('al_li_2195');
  const rocketObj = rocket.group ?? rocket;
  scene.add(rocketObj);

  const particles = sharedUI?.createParticleSystem ? sharedUI.createParticleSystem(scene) : createFallbackParticles(scene);
  const vectors = sharedUI?.createPhysicsVectors ? sharedUI.createPhysicsVectors(scene) : createFallbackVectors(scene);

  // Backend Detection (/api/health)
  let serverOnline = false;
  let sessionId = null;
  try {
    const res = await fetch('/api/health', { signal: AbortSignal.timeout(1200) });
    if (res.ok) {
      const data = await res.json();
      if (data?.ok) {
        serverOnline = true;
        el.backendBadge.classList.remove('offline');
        el.backendBadge.classList.add('online');
        el.backendLabel.textContent = `MuJoCo Server v${data.version ?? '2.0'}`;
      }
    }
  } catch {
    // Standalone 6-DOF fallback active
  }

  // Simulation State
  const localSim = new LocalRocketSim();
  let mode = 'autopilot';
  let cameraPreset = 'orbit';
  let running = true;
  let samples = [];
  let replayIdx = 0;
  let steppingServer = false;

  // Manual Keyboard Controls
  const keys = new Set();
  const manualState = { throttle: 0.58, pitch: 0, yaw: 0, roll: 0 };
  window.addEventListener('keydown', (e) => {
    if (['INPUT', 'SELECT', 'TEXTAREA'].includes(e.target?.tagName)) return;
    keys.add(e.code);
    if (e.code === 'Space') {
      e.preventDefault();
      running = !running;
      el.btnPlay.textContent = running ? 'Pause' : 'Resume';
    } else if (e.code === 'KeyR') {
      resetSimulation();
    }
  });
  window.addEventListener('keyup', (e) => keys.delete(e.code));

  function readConfig() {
    return {
      planet: el.planetSelect.value,
      gravity_mps2: parseFloat(el.slGravity.value),
      material_preset: el.materialSelect.value,
      propellant_fraction: parseFloat(el.slFuel.value) / 100,
      wind_speed_mps: parseFloat(el.slWind.value),
      wind_dir_deg: parseFloat(el.slWindDir.value),
      turbulence: parseFloat(el.slTurb.value) / 100,
      initial_alt_m: parseFloat(el.slAlt.value),
      initial_offset_m: parseFloat(el.slOffset.value),
      initial_tilt_deg: parseFloat(el.slTilt.value),
      policy: mode,
    };
  }

  async function resetSimulation() {
    const cfg = readConfig();
    samples = [];
    replayIdx = 0;
    vectors.clearTrail?.();
    env.setPlanet?.(cfg.planet);
    rocket.setMaterialPreset?.(cfg.material_preset);
    el.matChip.textContent = (MATERIALS[cfg.material_preset]?.label ?? cfg.material_preset).toUpperCase();
    manualState.throttle = 0.58;

    const snap = localSim.reset(cfg);
    samples.push(snap);
    el.scrubSource.textContent = serverOnline ? 'MuJoCo Live Session' : 'Standalone 6-DOF Engine';

    if (serverOnline && mode !== 'replay') {
      try {
        const res = await fetch('/api/sim/reset', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            planet: cfg.planet,
            gravity_mps2: cfg.gravity_mps2,
            material_preset: cfg.material_preset,
            propellant_fraction: cfg.propellant_fraction,
            wind_speed_mps: cfg.wind_speed_mps,
            wind_dir_deg: cfg.wind_dir_deg,
            turbulence: cfg.turbulence,
            initial_pos_m: [cfg.initial_offset_m, 0, cfg.initial_alt_m],
            initial_vel_mps: [-cfg.initial_offset_m * 0.1, 0, -8.0],
            initial_tilt_deg: cfg.initial_tilt_deg,
            policy: mode,
          }),
        });
        if (res.ok) {
          const data = await res.json();
          sessionId = data.session_id ?? null;
          if (data.sample) {
            samples = [normalizeSample(data.sample)];
          }
        }
      } catch {
        sessionId = null;
      }
    }

    running = true;
    el.btnPlay.textContent = 'Pause';
    applySampleToScene(samples[0], 0.016);
  }

  function normalizeSample(s) {
    if (s.physics) return s;
    // Normalize Telemetry v1/v2 samples from server or imported files
    const pos = s.rocket?.position_m ?? [0, 0, 10];
    const vel = s.rocket?.velocity_mps ?? [0, 0, 0];
    const thr = s.action ? THREE.MathUtils.clamp((s.action[0] + 1) * 0.5, 0, 1) : 0;
    return {
      ...s,
      physics: {
        mass_kg: s.mass_kg ?? 8500,
        dry_mass_kg: s.dry_mass_kg ?? 4200,
        fuel_fraction: s.fuel_fraction ?? 0.5,
        com_z_m: s.com_z_m ?? 5.1,
        cop_z_m: s.cop_z_m ?? 7.6,
        altitude_agl_m: s.altitude_agl_m ?? Math.max(0, pos[2] - 5.1),
        tilt_deg: s.tilt_deg ?? 0,
        throttle: thr,
        thrust_n: s.thrust_n ?? thr * 260000,
        gimbal_rad: s.gimbal_rad ?? [(s.action?.[1] ?? 0) * 0.2, (s.action?.[2] ?? 0) * 0.2],
        grid_fin_rad: [0, 0, 0],
        nozzle_temp_k: s.nozzle_temp_k ?? 340 + 1700 * thr,
        leg_deploy: pos[2] < 24 ? 1 : 0,
        dynamic_pressure_pa: s.dynamic_pressure_pa ?? 0,
        mass_flow_kgps: thr * 88,
        wind_mps: s.wind_mps ?? [0, 0, 0],
      },
    };
  }

  function applySampleToScene(sample, dt) {
    if (!sample) return;
    const [x, y, z] = sample.rocket.position_m;
    const [w, i, j, k] = sample.rocket.orientation_wxyz;
    // Z-up (physics) -> Y-up (Three.js)
    const posThree = new THREE.Vector3(x, z, -y);
    const quatThree = new THREE.Quaternion(i, k, -j, w).normalize();

    rocketObj.position.copy(posThree);
    rocketObj.quaternion.copy(quatThree);

    const p = sample.physics;
    rocket.setGimbal?.(p.gimbal_rad?.[0] ?? 0, p.gimbal_rad?.[1] ?? 0);
    rocket.setNozzleTemp?.(p.nozzle_temp_k ?? 400);
    rocket.setLegDeploy?.(p.leg_deploy ?? 0);
    rocket.setGridFinDeflection?.(p.grid_fin_rad?.[0] ?? 0, p.grid_fin_rad?.[1] ?? 0, p.grid_fin_rad?.[2] ?? 0);
    rocket.setTankLevels?.(p.fuel_fraction ?? 0.5, p.fuel_fraction ?? 0.5);

    const downLocal = new THREE.Vector3(0, -1, 0).applyQuaternion(quatThree);
    const nozzleWorld = posThree.clone().addScaledVector(downLocal, 5.8);
    const windThree = new THREE.Vector3(p.wind_mps?.[0] ?? 0, 0, -(p.wind_mps?.[1] ?? 0));

    env.updateWind?.(p.wind_mps ?? [0, 0, 0], sample.time_s);
    if (env.exhaustLight) {
      env.exhaustLight.position.copy(nozzleWorld);
      env.exhaustLight.intensity = (p.throttle ?? 0) * 18;
    }

    particles.update?.(dt, {
      nozzleWorld,
      thrustDirWorld: downLocal.clone().negate(),
      throttle: p.throttle ?? 0,
      windThree,
      agl: p.altitude_agl_m ?? z,
      crashed: sample.outcome === 'crashed',
    });

    vectors.update?.(posThree, quatThree, p);

    // Camera presets
    if (cameraPreset === 'chase') {
      const desired = posThree.clone().add(new THREE.Vector3(24, 9, 24));
      camera.position.lerp(desired, 0.08);
      controls.target.lerp(posThree, 0.14);
    } else if (cameraPreset === 'pad') {
      camera.position.lerp(new THREE.Vector3(22, 3.2, 22), 0.1);
      controls.target.lerp(posThree, 0.18);
    } else if (cameraPreset === 'engine') {
      const desired = nozzleWorld.clone().add(new THREE.Vector3(7.5, 1.5, 7.5));
      camera.position.lerp(desired, 0.12);
      controls.target.lerp(nozzleWorld, 0.18);
    }

    // HUD & Telemetry updates
    const vel = sample.rocket.velocity_mps ?? [0, 0, 0];
    const vxy = Math.hypot(vel[0], vel[1]);
    el.hudTime.textContent = `T+ ${sample.time_s.toFixed(2).padStart(5, '0')} s`;
    el.hudAlt.textContent = `${(p.altitude_agl_m ?? 0).toFixed(1)} m`;
    el.hudVz.textContent = `${vel[2].toFixed(2)} m/s`;
    el.hudVxy.textContent = `${vxy.toFixed(2)} m/s`;
    el.hudTilt.textContent = `${(p.tilt_deg ?? 0).toFixed(1)}°`;
    el.hudPhase.textContent = sample.outcome
      ? sample.outcome.replace('_', ' ').toUpperCase()
      : (p.altitude_agl_m < 18 ? 'TERMINAL LANDING BURN' : 'POWERED DESCENT');

    el.outcomeChip.className = 'outcome-chip ' + (sample.outcome === 'landed' ? 'landed' : sample.outcome === 'crashed' ? 'crashed' : 'nominal');
    el.outcomeChip.textContent = sample.outcome ? sample.outcome.toUpperCase() : mode.toUpperCase();

    const thrPct = Math.round((p.throttle ?? 0) * 100);
    el.barThrottle.style.width = `${thrPct}%`;
    el.lblThrottle.textContent = `${thrPct}%`;
    el.lblGimbal.textContent = `${THREE.MathUtils.radToDeg(p.gimbal_rad?.[0] ?? 0).toFixed(1)}° / ${THREE.MathUtils.radToDeg(p.gimbal_rad?.[1] ?? 0).toFixed(1)}°`;

    el.tMass.textContent = `${Math.round(p.mass_kg ?? 0).toLocaleString()} kg`;
    const fuelPct = Math.round((p.fuel_fraction ?? 0) * 100);
    el.tFuel.textContent = `${((p.fuel_fraction ?? 0) * 100).toFixed(1)} %`;
    el.tCom.textContent = `${(p.com_z_m ?? 0).toFixed(2)} m`;
    el.tCop.textContent = `${(p.cop_z_m ?? 0).toFixed(2)} m`;
    el.tThrust.textContent = `${((p.thrust_n ?? 0) / 1000).toFixed(1)} kN`;
    el.tTemp.textContent = `${Math.round(p.nozzle_temp_k ?? 300).toLocaleString()} K`;
    el.tQ.textContent = `${((p.dynamic_pressure_pa ?? 0) / 1000).toFixed(2)} kPa`;
    el.tDist.textContent = `${Math.hypot(x, y).toFixed(2)} m`;
    el.tBurn.textContent = `${(p.mass_flow_kgps ?? 0).toFixed(1)} kg/s`;

    el.barLox.style.width = `${fuelPct}%`;
    el.lblLox.textContent = `${fuelPct}%`;
    el.barRp1.style.width = `${fuelPct}%`;
    el.lblRp1.textContent = `${fuelPct}%`;

    // Scrubber
    const total = Math.max(1, samples.length - 1);
    const activeIdx = mode === 'replay' ? replayIdx : samples.length - 1;
    el.scrubber.value = String(Math.round((activeIdx / total) * 1000));
    el.scrubFrame.textContent = `${activeIdx + 1} / ${samples.length} samples`;
  }

  function updateSparklines() {
    const windowSamples = samples.slice(-140);
    renderDualSparkline(
      el.sparkAlt,
      windowSamples.map((s) => s.physics.altitude_agl_m),
      windowSamples.map((s) => s.rocket.velocity_mps?.[2] ?? 0),
      '#3fdcc5',
      '#ff8a4c',
    );
    renderDualSparkline(
      el.sparkCtrl,
      windowSamples.map((s) => (s.physics.throttle ?? 0) * 100),
      windowSamples.map((s) => s.physics.tilt_deg ?? 0),
      '#ff8a4c',
      '#3dd68c',
    );
    renderDualSparkline(
      el.sparkMass,
      windowSamples.map((s) => (s.physics.mass_kg ?? 0) / 1000),
      windowSamples.map((s) => s.physics.com_z_m ?? 0),
      '#9e8cff',
      '#3fdcc5',
    );
  }

  // UI Event Bindings
  document.querySelectorAll('.seg-btn[data-mode]').forEach((btn) => {
    btn.addEventListener('click', () => {
      document.querySelectorAll('.seg-btn').forEach((b) => b.classList.remove('active'));
      btn.classList.add('active');
      mode = btn.dataset.mode;
      el.manualHud.classList.toggle('active-mode', mode === 'manual');
      if (mode !== 'replay') {
        resetSimulation();
      } else {
        replayIdx = 0;
        running = true;
      }
    });
  });

  document.querySelectorAll('.cam-btn[data-cam]').forEach((btn) => {
    btn.addEventListener('click', () => {
      document.querySelectorAll('.cam-btn').forEach((b) => b.classList.remove('active'));
      btn.classList.add('active');
      cameraPreset = btn.dataset.cam;
      el.camLabel.textContent = btn.textContent.toUpperCase();
      if (cameraPreset === 'orbit') {
        camera.position.set(34, 24, 38);
        controls.target.set(0, 14, 0);
      }
    });
  });

  el.btnPlay.addEventListener('click', () => {
    if (localSim.done && mode !== 'replay') {
      resetSimulation();
      return;
    }
    running = !running;
    el.btnPlay.textContent = running ? 'Pause' : 'Resume';
  });

  el.btnReset.addEventListener('click', () => resetSimulation());

  el.btnRollout.addEventListener('click', async () => {
    const cfg = readConfig();
    if (serverOnline) {
      try {
        const res = await fetch('/api/sim/rollout', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ ...cfg, max_seconds: 40 }),
        });
        if (res.ok) {
          const rec = await res.json();
          if (Array.isArray(rec.samples) && rec.samples.length) {
            samples = rec.samples.map(normalizeSample);
            mode = 'replay';
            replayIdx = 0;
            running = true;
            el.scrubSource.textContent = 'MuJoCo Full Rollout';
            showToast(`Loaded ${samples.length} rollout samples (${samples.at(-1).outcome ?? 'complete'})`);
            return;
          }
        }
      } catch { /* fallback below */ }
    }
    // Local instant rollout
    const tmp = new LocalRocketSim();
    const out = [tmp.reset(cfg)];
    for (let i = 0; i < 1800 && !tmp.done; i++) {
      out.push(tmp.step(0.025, tmp.computeAutopilot(mode === 'rl' ? 'rl' : 'autopilot')));
    }
    samples = out;
    mode = 'replay';
    document.querySelectorAll('.seg-btn').forEach((b) => b.classList.toggle('active', b.dataset.mode === 'replay'));
    replayIdx = 0;
    running = true;
    vectors.clearTrail?.();
    el.scrubSource.textContent = 'Local 6-DOF Full Rollout';
    showToast(`Rollout complete: ${out.length} frames · ${(out.at(-1).outcome ?? 'done').toUpperCase()}`);
  });

  el.planetSelect.addEventListener('change', () => {
    const p = PLANETS[el.planetSelect.value];
    if (p) {
      el.slGravity.value = String(p.gravity.toFixed(2));
      el.valGravity.textContent = `${p.gravity.toFixed(2)} m/s²`;
      env.setPlanet?.(el.planetSelect.value);
    }
    resetSimulation();
  });

  el.materialSelect.addEventListener('change', () => {
    rocket.setMaterialPreset?.(el.materialSelect.value);
    resetSimulation();
  });

  const sliderBindings = [
    [el.slGravity, el.valGravity, (v) => `${Number(v).toFixed(2)} m/s²`],
    [el.slWind, el.valWind, (v) => `${Number(v).toFixed(1)} m/s`],
    [el.slWindDir, el.valWindDir, (v) => `${String(Math.round(v)).padStart(3, '0')}°`],
    [el.slTurb, el.valTurb, (v) => `${Math.round(v)}%`],
    [el.slFuel, el.valFuel, (v) => `${Math.round(v)}%`],
    [el.slAlt, el.valAlt, (v) => `${Math.round(v)} m`],
    [el.slOffset, el.valOffset, (v) => `${Math.round(v)} m`],
    [el.slTilt, el.valTilt, (v) => `${Math.round(v)}°`],
  ];
  for (const [input, output, fmt] of sliderBindings) {
    input.addEventListener('input', () => {
      output.textContent = fmt(input.value);
    });
    input.addEventListener('change', () => resetSimulation());
  }

  el.chkCutaway.addEventListener('change', () => rocket.setCutaway?.(el.chkCutaway.checked));
  el.chkVectors.addEventListener('change', () => vectors.setVisible?.(el.chkVectors.checked));
  el.chkParticles.addEventListener('change', () => particles.setVisible?.(el.chkParticles.checked));
  el.chkTrail.addEventListener('change', () => vectors.setTrailVisible?.(el.chkTrail.checked));

  el.scrubber.addEventListener('input', () => {
    if (!samples.length) return;
    mode = 'replay';
    document.querySelectorAll('.seg-btn').forEach((b) => b.classList.toggle('active', b.dataset.mode === 'replay'));
    replayIdx = Math.min(samples.length - 1, Math.round((Number(el.scrubber.value) / 1000) * (samples.length - 1)));
    running = false;
    el.btnPlay.textContent = 'Play';
    applySampleToScene(samples[replayIdx], 0.016);
  });

  // Export Telemetry v2 JSON
  el.btnExport.addEventListener('click', () => {
    const payload = {
      schema_version: 2,
      frame: 'world_z_up_body_z_thrust_wxyz',
      units: 'SI',
      vehicle: { material_preset: el.materialSelect.value, height_m: 12.0, radius_m: 0.6 },
      environment: readConfig(),
      pad: { position_m: [0, 0, 0], orientation_wxyz: [1, 0, 0, 0] },
      samples,
    };
    const blob = new Blob([JSON.stringify(payload, null, 2)], { type: 'application/json' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `apogee-flight-${Date.now()}.json`;
    a.click();
    URL.revokeObjectURL(url);
    showToast(`Exported ${samples.length} samples to Telemetry v2 JSON`);
  });

  // Import Telemetry v1 or v2 JSON
  el.btnImport.addEventListener('click', () => el.fileInput.click());
  el.fileInput.addEventListener('change', async () => {
    const file = el.fileInput.files?.[0];
    if (!file) return;
    try {
      const data = JSON.parse(await file.text());
      if (!Array.isArray(data.samples) || !data.samples.length) {
        throw new Error('JSON must contain a non-empty samples array');
      }
      samples = data.samples.map(normalizeSample);
      mode = 'replay';
      document.querySelectorAll('.seg-btn').forEach((b) => b.classList.toggle('active', b.dataset.mode === 'replay'));
      replayIdx = 0;
      running = true;
      vectors.clearTrail?.();
      el.scrubSource.textContent = `Imported: ${file.name}`;
      showToast(`Imported ${samples.length} samples from ${file.name}`);
    } catch (err) {
      showToast(`Import failed: ${err.message}`);
    } finally {
      el.fileInput.value = '';
    }
  });

  // Resize observer
  const resize = () => {
    const w = el.viewport.clientWidth || 800;
    const h = el.viewport.clientHeight || 500;
    camera.aspect = w / h;
    camera.updateProjectionMatrix();
    renderer.setSize(w, h, false);
  };
  new ResizeObserver(resize).observe(el.viewport);
  resize();

  // Initialize first flight
  await resetSimulation();

  // Main 60 FPS Render & Physics Loop
  let lastTs = performance.now();
  let fpsAccum = 0;
  let fpsFrames = 0;
  let sparkTick = 0;

  async function stepServerIfReady(action) {
    if (!serverOnline || !sessionId || steppingServer) return;
    steppingServer = true;
    try {
      const res = await fetch('/api/sim/step', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          session_id: sessionId,
          steps: 2,
          policy: mode,
          manual_action: mode === 'manual' ? action : undefined,
        }),
      });
      if (res.ok) {
        const data = await res.json();
        if (Array.isArray(data.samples) && data.samples.length) {
          for (const s of data.samples) samples.push(normalizeSample(s));
          if (data.done) running = false;
        }
      }
    } catch {
      sessionId = null;
    } finally {
      steppingServer = false;
    }
  }

  function frame(now) {
    requestAnimationFrame(frame);
    const rawDt = Math.min(0.05, (now - lastTs) / 1000);
    lastTs = now;
    const speed = parseFloat(el.simSpeed.value) || 1;
    const dt = rawDt * speed;

    fpsAccum += rawDt;
    fpsFrames++;
    if (fpsAccum >= 0.5) {
      el.hudFps.textContent = `${Math.round(fpsFrames / fpsAccum)} FPS`;
      fpsAccum = 0;
      fpsFrames = 0;
    }

    if (running) {
      if (mode === 'replay') {
        if (samples.length > 1) {
          replayIdx = (replayIdx + Math.max(1, Math.round(speed))) % samples.length;
          applySampleToScene(samples[replayIdx], rawDt);
        }
      } else {
        // Compute action
        let action;
        if (mode === 'manual') {
          if (keys.has('ShiftLeft') || keys.has('ShiftRight')) manualState.throttle = Math.min(1, manualState.throttle + rawDt * 0.7);
          if (keys.has('ControlLeft') || keys.has('ControlRight')) manualState.throttle = Math.max(0, manualState.throttle - rawDt * 0.7);
          const pitch = (keys.has('KeyW') ? 1 : 0) - (keys.has('KeyS') ? 1 : 0);
          const yaw = (keys.has('KeyD') ? 1 : 0) - (keys.has('KeyA') ? 1 : 0);
          const roll = (keys.has('KeyE') ? 1 : 0) - (keys.has('KeyQ') ? 1 : 0);
          action = [manualState.throttle * 2 - 1, pitch * 0.75, yaw * 0.75, roll * 0.8];
        } else {
          action = localSim.computeAutopilot(mode);
        }

        if (serverOnline && sessionId) {
          stepServerIfReady(action);
          applySampleToScene(samples[samples.length - 1], rawDt);
        } else if (!localSim.done) {
          const snap = localSim.step(Math.min(0.03, dt), action);
          samples.push(snap);
          if (samples.length > 2400) samples.shift();
          applySampleToScene(snap, rawDt);
          if (localSim.done) {
            running = false;
            el.btnPlay.textContent = 'Launch Again';
            showToast(`Flight terminated: ${(localSim.outcome ?? 'done').toUpperCase()}`);
          }
        }
      }
      if (++sparkTick % 4 === 0) updateSparklines();
    }

    controls.update();
    renderer.render(scene, camera);
  }

  requestAnimationFrame(frame);
}

boot();
