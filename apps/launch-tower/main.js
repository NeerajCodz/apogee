import {
  ACESFilmicToneMapping,
  CylinderGeometry,
  Group,
  Mesh,
  MeshStandardMaterial,
  PCFSoftShadowMap,
  PerspectiveCamera,
  Quaternion,
  RingGeometry,
  Scene,
  SRGBColorSpace,
  Vector3,
  WebGLRenderer
} from 'three';
import { OrbitControls } from './OrbitControls.js';
import {
  createCatchTower,
  createLandingComplex,
  createParticleSystem,
  createRealisticRocket,
  createStage2Mesh,
  formatNum,
  renderSparkline,
  simulateCatchTower,
  simulateDualBooster,
  simulateFullOrbitalMission
} from '@apogee/ui';

// Coordinate conversion: Simulation (Z-up) -> Three.js (Y-up)
function simPosToThree(p, out = new Vector3()) {
  return out.set(p[0] || 0, p[2] || 0, -(p[1] || 0));
}

function simQuatToThree(q, out = new Quaternion()) {
  // q = [w, x, y, z] in Z-up -> Three.js Y-up
  const w = q?.[0] ?? 1;
  const x = q?.[1] ?? 0;
  const y = q?.[2] ?? 0;
  const z = q?.[3] ?? 0;
  return out.set(x, z, -y, w).normalize();
}

const $ = id => document.getElementById(id);

const ui = {
  viewport: $('viewport'),
  backendBadge: $('backend-badge'),
  backendLabel: $('backend-label'),
  outcomeChip: $('outcome-chip'),
  btnRunTop: $('btn-run-top'),
  btnPlay: $('btn-play'),
  btnRestart: $('btn-restart'),
  btnRecompute: $('btn-recompute'),
  selPropellant: $('sel-propellant'),
  selMaterial: $('sel-material'),
  selTarget: $('sel-target'),
  slWind: $('sl-wind'),
  outWind: $('out-wind'),
  inpSeed: $('inp-seed'),
  camLabel: $('cam-label'),
  hudModeEyebrow: $('hud-mode-eyebrow'),
  hudTime: $('hud-time'),
  hudStatusLine: $('hud-status-line'),
  hudFps: $('hud-fps'),
  pfdK1: $('pfd-k1'), pfdV1: $('pfd-v1'),
  pfdK2: $('pfd-k2'), pfdV2: $('pfd-v2'),
  pfdK3: $('pfd-k3'), pfdV3: $('pfd-v3'),
  pfdK4: $('pfd-k4'), pfdV4: $('pfd-v4'),
  phaseStepper: $('phase-stepper'),
  eventBanner: $('event-banner'),
  scrubSource: $('scrub-source'),
  scrubFrame: $('scrub-frame'),
  scrubber: $('scrubber'),
  simSpeed: $('sim-speed'),
  panelCatch: $('panel-catch'),
  panelOrbital: $('panel-orbital'),
  panelDual: $('panel-dual'),
  catchLockChip: $('catch-lock-chip'),
  tPinLoad: $('t-pin-load'),
  barPinLoad: $('bar-pin-load'),
  tArmGap: $('t-arm-gap'),
  barArmClose: $('bar-arm-close'),
  tArmH: $('t-arm-h'),
  tArmAng: $('t-arm-ang'),
  tPeakPin: $('t-peak-pin'),
  tCatchErr: $('t-catch-err'),
  s2StatusChip: $('s2-status-chip'),
  tS1Alt: $('t-s1-alt'),
  tS2Alt: $('t-s2-alt'),
  tS2Thr: $('t-s2-thr'),
  tS2Apo: $('t-s2-apo'),
  tMaxQ: $('t-maxq'),
  tHullTemp: $('t-hull-temp'),
  dualSyncChip: $('dual-sync-chip'),
  tAAlt: $('t-a-alt'), tAVz: $('t-a-vz'), tAErr: $('t-a-err'), tAState: $('t-a-state'),
  tBAlt: $('t-b-alt'), tBVz: $('t-b-vz'), tBErr: $('t-b-err'), tBState: $('t-b-state'),
  tSepM: $('t-sep-m'), tCrosswash: $('t-crosswash'), tMinSep: $('t-min-sep'), tBothOk: $('t-both-ok'),
  tFuelPct: $('t-fuel-pct'),
  tThrust: $('t-thrust'),
  tGload: $('t-gload'),
  tMass: $('t-mass'),
  tNozTemp: $('t-noz-temp'),
  chart1Title: $('chart1-title'),
  chart1Max: $('chart1-max'),
  chart2Title: $('chart2-title'),
  chart2Max: $('chart2-max'),
  sparkPrimary: $('spark-primary'),
  sparkSecondary: $('spark-secondary')
};

// ============================================================================
// THREE.JS WEBGL2 SCENE SETUP
// ============================================================================
const scene = new Scene();
const camera = new PerspectiveCamera(46, 16 / 9, 0.25, 2200);
camera.position.set(22, 22, 28);

const renderer = new WebGLRenderer({ antialias: true, powerPreference: 'high-performance' });
renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
renderer.shadowMap.enabled = true;
renderer.shadowMap.type = PCFSoftShadowMap;
renderer.toneMapping = ACESFilmicToneMapping;
renderer.toneMappingExposure = 1.08;
renderer.outputColorSpace = SRGBColorSpace;
ui.viewport.appendChild(renderer.domElement);

const controls = new OrbitControls(camera, renderer.domElement);
controls.enableDamping = true;
controls.dampingFactor = 0.08;
controls.maxPolarAngle = Math.PI * 0.495;
controls.target.set(0, 14, 0);

const env = createLandingComplex(scene);
env.setEnvironmentMode({ planet: 'earth', padMode: 'fixed', timeOfDay: 'golden' });
setTimeout(() => { try { env.attachPMREM(renderer); } catch { /* software fallback */ } }, 150);

// Mechazilla 32m Steel-Lattice Launch & Catch Tower
const tower = createCatchTower({
  basePosThree: [-3.8, 0, 0],
  heightM: 32.0,
  catchHeightM: 16.0,
  showOLM: true
});
scene.add(tower.root);

// Dual-Booster Twin Landing Zones (LZ-1 at x = -14m, LZ-2 at x = +14m)
function createTwinPads() {
  const grp = new Group();
  grp.name = 'dual_landing_pads';
  const concreteMat = new MeshStandardMaterial({ color: 0x3b4248, roughness: 0.86, metalness: 0.12 });
  const ringMatA = new MeshStandardMaterial({ color: 0x3fd8f4, emissive: 0x0c3d4a, emissiveIntensity: 0.6, roughness: 0.4 });
  const ringMatB = new MeshStandardMaterial({ color: 0xff8a4c, emissive: 0x4a200a, emissiveIntensity: 0.6, roughness: 0.4 });

  for (const [x, rMat] of [[-14, ringMatA], [14, ringMatB]]) {
    const slab = new Mesh(new CylinderGeometry(7.2, 7.6, 0.24, 32), concreteMat);
    slab.position.set(x, 0.12, 0);
    slab.receiveShadow = true;
    grp.add(slab);

    const outer = new Mesh(new RingGeometry(5.6, 6.1, 36), rMat);
    outer.rotation.x = -Math.PI / 2;
    outer.position.set(x, 0.26, 0);
    grp.add(outer);

    const inner = new Mesh(new RingGeometry(2.1, 2.45, 32), rMat);
    inner.rotation.x = -Math.PI / 2;
    inner.position.set(x, 0.26, 0);
    grp.add(inner);
  }
  grp.visible = false;
  return grp;
}
const dualPads = createTwinPads();
scene.add(dualPads);

// Primary Booster (Booster A / Stage 1)
const boosterA = createRealisticRocket({
  material_preset: 'steel_304l',
  engine_count: 3
});
boosterA.setPropellantType('methalox');
scene.add(boosterA.root);

// Separable Upper Stage (Stage 2 + Payload Fairing + Vacuum Bell)
const stage2 = createStage2Mesh({
  materialPreset: 'steel_304l',
  propellantType: 'methalox'
});
stage2.root.visible = false;
scene.add(stage2.root);

// Secondary Booster (Booster B for Dual-Booster mode)
const boosterB = createRealisticRocket({
  material_preset: 'al_li_2195',
  engine_count: 3
});
boosterB.setAccentColor(0xff8a4c);
boosterB.root.visible = false;
scene.add(boosterB.root);

// Dual Independent GPU Particle Systems (Plume + Ground Dust + Clamp Sparks!)
const particlesA = createParticleSystem(scene);
const particlesB = createParticleSystem(scene);
particlesA.setPropellantType('methalox');
particlesB.setPropellantType('methalox');

// ============================================================================
// APP STATE & BACKEND INTEGRATION
// ============================================================================
const urlParams = new URLSearchParams(window.location.search);
const initialModeParam = urlParams.get('mode');
const initialProgressParam = Number(urlParams.get('progress'));

const state = {
  mode: ['orbital', 'catch', 'dual'].includes(initialModeParam) ? initialModeParam : 'catch',
  camMode: 'director',
  tod: 'golden',
  playing: true,
  speed: 1.0,
  mission: null,
  playTime: 0,
  duration: 1,
  serverOnline: false,
  lastSparkAt: -10
};

async function detectServer() {
  try {
    const resp = await fetch('/api/health', { signal: AbortSignal.timeout(1200) });
    if (resp.ok) {
      state.serverOnline = true;
      ui.backendBadge.className = 'status-pill online';
      ui.backendLabel.textContent = 'Live Mission API';
    }
  } catch {
    state.serverOnline = false;
    ui.backendBadge.className = 'status-pill offline';
    ui.backendLabel.textContent = 'Client Mission Engine';
  }
}

async function runMission() {
  const prop = ui.selPropellant.value;
  const mat = ui.selMaterial.value;
  const target = ui.selTarget.value;
  const wind = Number(ui.slWind.value);
  const seed = Number(ui.inpSeed.value) || 42;

  particlesA.reset();
  particlesB.reset();
  boosterA.setMaterialPreset(mat);
  boosterA.setPropellantType(prop);
  stage2.setMaterialPreset(mat);
  stage2.setPropellantType(prop);
  boosterB.setMaterialPreset(mat);
  boosterB.setPropellantType(prop);
  particlesA.setPropellantType(prop);
  particlesB.setPropellantType(prop);

  let data = null;
  if (state.serverOnline) {
    const endpoint = state.mode === 'orbital'
      ? '/api/staging/run'
      : state.mode === 'catch'
        ? '/api/tower/catch'
        : '/api/dual/run';
    try {
      const resp = await fetch(endpoint, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          material_preset: mat,
          propellant_type: prop,
          target_mode: target,
          wind_speed_mps: wind,
          seed
        }),
        signal: AbortSignal.timeout(4500)
      });
      if (resp.ok) {
        const parsed = await resp.json();
        if (Array.isArray(parsed.samples) && parsed.samples.length > 2) {
          data = parsed;
        }
      }
    } catch {
      // Seamless fallback to @apogee/ui client physics
    }
  }

  if (!data) {
    if (state.mode === 'orbital') {
      data = simulateFullOrbitalMission({
        material_preset: mat,
        propellant_type: prop,
        target_mode: target,
        wind_speed_mps: wind,
        seed
      });
    } else if (state.mode === 'catch') {
      data = simulateCatchTower({
        material_preset: mat,
        propellant_type: prop,
        wind_speed_mps: wind,
        seed
      });
    } else {
      data = simulateDualBooster({
        material_preset: mat,
        propellant_type: prop,
        wind_speed_mps: wind,
        seed
      });
    }
  }

  state.mission = data;
  state.duration = Math.max(0.5, data.samples.at(-1)?.time_s ?? 10);
  // Start at a dramatic point if URL query param `?progress=` is provided, otherwise from T=0
  if (Number.isFinite(initialProgressParam) && initialProgressParam > 0 && initialProgressParam <= 1 && state.lastSparkAt < -5) {
    state.playTime = state.duration * initialProgressParam;
    state.lastSparkAt = -1;
  } else {
    state.playTime = 0;
  }

  configureSceneForMode();
  updateStaticCharts();
  applyFrameAtTime(state.playTime, 0.016, true);
}

function configureSceneForMode() {
  const isOrbital = state.mode === 'orbital';
  const isCatch = state.mode === 'catch';
  const isDual = state.mode === 'dual';

  tower.setVisible(isOrbital || isCatch);
  tower.setOLMVisible(isOrbital);
  stage2.root.visible = isOrbital;
  boosterB.root.visible = isDual;
  dualPads.visible = isDual;
  env.pad.visible = !isDual;

  // Engine cluster config per mission
  boosterA.setEngineCluster(isOrbital ? 9 : 3);
  boosterB.setEngineCluster(3);
  if (isCatch) {
    boosterA.setLegDeploy(0); // Legless booster caught by tower chopsticks!
  }

  // Toggle right-hand mode telemetry panels
  ui.panelCatch.hidden = !isCatch;
  ui.panelOrbital.hidden = !isOrbital;
  ui.panelDual.hidden = !isDual;
  ui.phaseStepper.hidden = !isOrbital;

  if (isOrbital) {
    ui.hudModeEyebrow.textContent = 'FULL 6-PHASE ORBITAL BOOSTER & STAGE SEPARATION';
    ui.scrubSource.textContent = 'Orbital Ascent · Stage-Sep · Boostback · Landing';
    ui.pfdK1.textContent = 'S1 ALT';
    ui.pfdK2.textContent = 'S2 ALT';
    ui.pfdK3.textContent = 'PHASE';
    ui.pfdK4.textContent = 'HULL K';
  } else if (isCatch) {
    ui.hudModeEyebrow.textContent = 'MECHAZILLA 32M ARTICULATED CATCH TOWER';
    ui.scrubSource.textContent = 'Legless Booster Precision Catch at Z = 16.0 m';
    ui.pfdK1.textContent = 'ALT AGL';
    ui.pfdK2.textContent = 'V_Z';
    ui.pfdK3.textContent = 'PIN LOAD';
    ui.pfdK4.textContent = 'ARM GAP';
  } else {
    ui.hudModeEyebrow.textContent = 'FALCON-HEAVY DUAL-BOOSTER SYNCHRONIZED LANDING';
    ui.scrubSource.textContent = 'LZ-1 (-14m) & LZ-2 (+14m) · Plume Cross-Wash';
    ui.pfdK1.textContent = 'ALT A / B';
    ui.pfdK2.textContent = 'SEP DIST';
    ui.pfdK3.textContent = 'X-WASH';
    ui.pfdK4.textContent = 'SYNC ΔT';
  }
}

function updateStaticCharts() {
  const samples = state.mission?.samples ?? [];
  if (samples.length < 2) return;
  const alts = samples.map(s => Math.max(0, (s.rocket?.position_m?.[2] ?? 0) - 7.2));
  const maxAlt = Math.max(1, ...alts);
  ui.chart1Title.textContent = 'BOOSTER ALTITUDE (m)';
  ui.chart1Max.textContent = `MAX ${formatNum(maxAlt, 0)}m`;
  renderSparkline(ui.sparkPrimary, alts, { color: '#3fd8f4', fill: 'rgba(63,216,244,0.16)', min: 0, max: maxAlt });

  if (state.mode === 'catch') {
    const loads = samples.map(s => s.tower_state?.pin_load_kn ?? 0);
    const maxL = Math.max(50, ...loads);
    ui.chart2Title.textContent = 'CHOPSTICK PIN LOAD (kN)';
    ui.chart2Max.textContent = `PEAK ${formatNum(maxL, 0)} kN`;
    renderSparkline(ui.sparkSecondary, loads, { color: '#38e0a8', fill: 'rgba(56,224,168,0.18)', min: 0, max: maxL });
  } else if (state.mode === 'dual') {
    const cw = samples.map(s => s.crosswash_n ?? s.physics?.crosswash_n ?? 0);
    const maxC = Math.max(10, ...cw);
    ui.chart2Title.textContent = 'PLUME CROSS-WASH (N)';
    ui.chart2Max.textContent = `PEAK ${formatNum(maxC, 0)} N`;
    renderSparkline(ui.sparkSecondary, cw, { color: '#ffb838', fill: 'rgba(255,184,56,0.18)', min: 0, max: maxC });
  } else {
    const thr = samples.map(s => (s.physics?.thrust_n ?? 0) / 1000);
    const maxT = Math.max(10, ...thr);
    ui.chart2Title.textContent = 'STAGE 1 THRUST (kN)';
    ui.chart2Max.textContent = `MAX ${formatNum(maxT, 0)} kN`;
    renderSparkline(ui.sparkSecondary, thr, { color: '#ff8a4c', fill: 'rgba(255,138,76,0.18)', min: 0, max: maxT });
  }
}

function sampleAtTime(t) {
  const samples = state.mission?.samples ?? [];
  if (!samples.length) return { idx: 0, sample: null };
  let lo = 0;
  let hi = samples.length - 1;
  while (lo < hi) {
    const mid = (lo + hi) >> 1;
    if (samples[mid].time_s < t) lo = mid + 1;
    else hi = mid;
  }
  return { idx: lo, sample: samples[lo] };
}

const tmpPosA = new Vector3();
const tmpPosB = new Vector3();
const tmpPosS2 = new Vector3();
const tmpQuat = new Quaternion();
const tmpWind = new Vector3();
const tmpCamTarget = new Vector3();
const tmpCamPos = new Vector3();

function applyFrameAtTime(t, dt, snapCam = false) {
  if (!state.mission?.samples?.length) return;
  const { idx, sample } = sampleAtTime(t);
  const total = state.mission.samples.length;
  const camLerpT = snapCam ? 1.0 : 0.1;
  const camLerpP = snapCam ? 1.0 : 0.08;

  // Update scrubber & time clock
  ui.scrubber.value = Math.round((t / Math.max(0.01, state.duration)) * 1000);
  ui.scrubFrame.textContent = `${idx + 1} / ${total} samples`;
  ui.hudTime.textContent = `T+ ${t.toFixed(2).padStart(5, '0')} s`;

  // Position primary Booster A
  simPosToThree(sample.rocket.position_m, tmpPosA);
  simQuatToThree(sample.rocket.orientation_wxyz, tmpQuat);
  boosterA.root.position.copy(tmpPosA);
  boosterA.root.quaternion.copy(tmpQuat);

  const act = sample.action ?? [-1, 0, 0, 0];
  const throttleA = Math.max(0, Math.min(1, (act[0] + 1) * 0.5));
  const physA = sample.physics ?? {};
  const altA = Math.max(0, sample.rocket.position_m[2] - 7.2);
  const windArr = physA.wind_mps ?? [Number(ui.slWind.value), 0, 0];
  tmpWind.set(windArr[0] || 0, 0, -(windArr[1] || 0));

  boosterA.updateActuators({
    gimbalRad: [(act[1] || 0) * 0.2, (act[2] || 0) * 0.2],
    nozzleTempK: physA.nozzle_temp_k ?? (320 + throttleA * 1400),
    hullTempK: physA.hull_temp_k ?? 310,
    mach: physA.mach ?? 0,
    dynamicPressurePa: physA.dynamic_pressure_pa ?? 0,
    legDeploy: state.mode === 'catch' ? 0 : (physA.leg_deploy ?? 1),
    rcsTorque: [0, 0, (act[3] || 0) * 500],
    timeS: t
  });

  // Update Booster A volumetric plume & impingement dust
  const nozA = boosterA.getNozzleWorldTransform();
  particlesA.step({
    dt: Math.max(0.016, dt),
    timeS: t,
    throttle: throttleA,
    nozzlePos: nozA.position,
    exhaustDir: nozA.exhaustDir,
    nozzleExitRadius: nozA.exitRadius * (state.mode === 'orbital' ? 1.55 : 1.15),
    rocketPos: tmpPosA,
    rocketVel: new Vector3(
      sample.rocket.linear_velocity_mps?.[0] || 0,
      sample.rocket.linear_velocity_mps?.[2] || 0,
      -(sample.rocket.linear_velocity_mps?.[1] || 0)
    ),
    windThree: tmpWind,
    padY: 0,
    propellantType: ui.selPropellant.value,
    pressureRatio: Math.max(0.08, Math.exp(-altA / 160)),
    rcsPods: boosterA.rcsPods,
    rcsTorque: [0, 0, (act[3] || 0) * 600]
  });

  // Common right-hand vehicle stats
  ui.tThrust.textContent = `${formatNum((physA.thrust_n ?? 0) / 1000, 1)} kN`;
  ui.tGload.textContent = `${formatNum(physA.g_load ?? 1, 2)} g`;
  ui.tMass.textContent = `${formatNum(physA.mass_kg ?? 3400, 0)} kg`;
  ui.tNozTemp.textContent = `${formatNum(physA.nozzle_temp_k ?? 320, 0)} K`;
  ui.tFuelPct.textContent = `${formatNum((physA.propellant_fraction ?? 0.3) * 100, 1)}% FUEL`;

  // =========================================================================
  // MODE-SPECIFIC SCENE & HUD UPDATES
  // =========================================================================
  if (state.mode === 'catch') {
    const ts = sample.tower_state ?? { arm_height_m: 16, arm_open_rad: 0.65, clamping: false, pin_load_kn: 0, arm_gap_m: 3.6 };
    tower.setArmState({
      heightM: ts.arm_height_m,
      openAngleRad: ts.arm_open_rad,
      clamping: ts.clamping,
      pinLoadKn: ts.pin_load_kn,
      timeS: t
    });

    // Emit bright hydraulic contact sparks when chopsticks clamp the lifting pins!
    if (ts.clamping && ts.pin_load_kn > 30 && Math.abs(t - state.lastSparkAt) > 0.14) {
      const pts = tower.getClampWorldPoints();
      for (const pt of pts) particlesA.emitTouchdownBurst?.(pt, 0.45);
      state.lastSparkAt = t;
    }

    const vz = sample.rocket.linear_velocity_mps?.[2] ?? 0;
    const armGap = ts.arm_gap_m ?? (1.15 + Math.sin(ts.arm_open_rad) * 4.2);
    ui.pfdV1.textContent = `${formatNum(sample.rocket.position_m[2], 1)} m`;
    ui.pfdV2.textContent = `${formatNum(vz, 1)} m/s`;
    ui.pfdV3.textContent = `${formatNum(ts.pin_load_kn, 1)} kN`;
    ui.pfdV4.textContent = `${formatNum(armGap, 2)} m`;

    ui.tPinLoad.textContent = `${formatNum(ts.pin_load_kn, 1)} kN`;
    ui.barPinLoad.style.width = `${Math.min(100, (ts.pin_load_kn / 450) * 100).toFixed(1)}%`;
    ui.barPinLoad.className = ts.clamping ? 'bar-fill emerald' : 'bar-fill cyan';
    ui.tArmGap.textContent = `${formatNum(armGap, 2)} m`;
    const closePct = Math.max(0, Math.min(100, ((0.65 - ts.arm_open_rad) / 0.57) * 100));
    ui.barArmClose.style.width = `${closePct.toFixed(1)}%`;
    ui.tArmH.textContent = `${formatNum(ts.arm_height_m, 1)} m`;
    ui.tArmAng.textContent = `${formatNum((ts.arm_open_rad * 180) / Math.PI, 1)}°`;
    ui.tPeakPin.textContent = `${formatNum(state.mission.summary?.peak_pin_load_kn ?? ts.pin_load_kn, 1)} kN`;
    ui.tCatchErr.textContent = `${formatNum(state.mission.summary?.final_error_m ?? 0, 2)} m`;

    const isCaught = sample.outcome === 'caught' || ts.clamping;
    ui.catchLockChip.textContent = sample.outcome === 'caught' ? 'CAUGHT' : ts.clamping ? 'CLAMPING' : 'TRACKING';
    ui.hudStatusLine.textContent = sample.outcome === 'caught'
      ? 'MECHAZILLA PIN LOCK · BOOSTER SUSPENDED'
      : ts.clamping
        ? 'HYDRAULIC ARREST ACTIVE · CLOSING ARMS'
        : `CHOPSTICKS TRACKING · GAP ${formatNum(armGap, 2)}m`;
    ui.outcomeChip.textContent = isCaught ? 'CAUGHT' : 'APPROACH';
    ui.outcomeChip.className = isCaught ? 'outcome-chip landed' : 'outcome-chip nominal';
    ui.eventBanner.hidden = !isCaught;
    ui.eventBanner.textContent = sample.outcome === 'caught' ? 'CAUGHT! · MECHAZILLA LOCK' : 'CHOPSTICKS CLAMPING';

    if (state.camMode === 'director') {
      const targetY = Math.max(15.5, tmpPosA.y * 0.45 + 10.5);
      tmpCamTarget.set(-0.8, targetY, 0);
      tmpCamPos.set(17.5, targetY + 4.5, 22.5);
      controls.target.lerp(tmpCamTarget, camLerpT);
      camera.position.lerp(tmpCamPos, camLerpP);
    } else if (state.camMode === 'tower') {
      controls.target.lerp(new Vector3(-1.0, 16.5, 0), camLerpT);
      camera.position.lerp(new Vector3(11.5, 19.5, 15.5), camLerpP);
    } else if (state.camMode === 'chase') {
      controls.target.lerp(tmpPosA, camLerpT);
      camera.position.lerp(new Vector3(tmpPosA.x + 14, tmpPosA.y + 5, tmpPosA.z + 18), camLerpP);
    } else if (state.camMode === 'wide') {
      controls.target.lerp(new Vector3(-1.5, 18, 0), camLerpT);
      camera.position.lerp(new Vector3(30, 26, 36), camLerpP);
    }
  } else if (state.mode === 'orbital') {
    const s2 = sample.stage2;
    if (s2) {
      simPosToThree(s2.position_m, tmpPosS2);
      simQuatToThree(s2.orientation_wxyz, tmpQuat);
      stage2.root.position.copy(tmpPosS2);
      stage2.root.quaternion.copy(tmpQuat);
      stage2.setSeparated(Boolean(s2.separated));
      const s2Thr = Number.isFinite(s2.throttle) ? s2.throttle : Math.min(1, (s2.thrust_n || 0) / 120000);
      stage2.setVacuumThrust(s2Thr, t);
      ui.s2StatusChip.textContent = s2.separated ? (s2Thr > 0.05 ? 'VACUUM IGNITION' : 'SEPARATED') : 'MATED';
      ui.tS2Alt.textContent = `${formatNum(s2.position_m[2], 1)} m`;
      ui.tS2Thr.textContent = `${formatNum((s2.thrust_n ?? 0) / 1000, 1)} kN`;
    }
    tower.setArmState({ heightM: 22.0, openAngleRad: 0.72, clamping: false, pinLoadKn: 0, timeS: t });

    const phase = sample.phase ?? 'ascent';
    const phaseOrder = ['ascent', 'stage_sep', 'flip_boostback', 'coast', 'entry_burn', 'landing_burn'];
    const pIdx = phase === 'landed' ? 6 : phaseOrder.indexOf(phase);
    ui.phaseStepper.querySelectorAll('.step').forEach((el, i) => {
      el.classList.toggle('done', i < pIdx);
      el.classList.toggle('active', i === pIdx);
    });

    ui.pfdV1.textContent = `${formatNum(altA, 1)} m`;
    ui.pfdV2.textContent = `${formatNum(s2?.position_m?.[2] ?? 0, 1)} m`;
    ui.pfdV3.textContent = phase.replace('_', ' ').toUpperCase();
    ui.pfdV4.textContent = `${formatNum(physA.hull_temp_k ?? 300, 0)} K`;

    ui.tS1Alt.textContent = `${formatNum(altA, 1)} m`;
    ui.tS2Apo.textContent = `${formatNum(state.mission.summary?.stage2_apogee_km ?? 212, 1)} km`;
    ui.tMaxQ.textContent = `${formatNum((state.mission.summary?.max_q_pa ?? 0) / 1000, 1)} kPa`;
    ui.tHullTemp.textContent = `${formatNum(physA.hull_temp_k ?? 300, 0)} K`;

    ui.hudStatusLine.textContent = `PHASE: ${phase.replace('_', ' ').toUpperCase()} · ${s2?.separated ? 'STAGE 2 SEPARATED' : 'STACKED'}`;
    ui.outcomeChip.textContent = phase === 'landed' ? 'LANDED' : phase.replace('_', ' ');
    ui.outcomeChip.className = phase === 'landed' ? 'outcome-chip landed' : 'outcome-chip nominal';

    const showBanner = phase === 'stage_sep' || phase === 'landed';
    ui.eventBanner.hidden = !showBanner;
    ui.eventBanner.textContent = phase === 'stage_sep' ? 'MECO · STAGE 2 SEPARATION!' : 'STAGE 1 TOUCHDOWN!';

    if (state.camMode === 'director') {
      if (phase === 'stage_sep' && s2) {
        // Dynamically pull back to frame BOTH separating stages & glowing vacuum plume!
        const sepDist = tmpPosA.distanceTo(tmpPosS2);
        const camDist = Math.max(24, sepDist * 1.45 + 14);
        tmpCamTarget.copy(tmpPosA).lerp(tmpPosS2, 0.5);
        tmpCamPos.set(tmpCamTarget.x + camDist * 0.55, tmpCamTarget.y + 4, tmpCamTarget.z + camDist);
      } else {
        tmpCamTarget.copy(tmpPosA);
        tmpCamPos.set(tmpPosA.x + 22, Math.max(12, tmpPosA.y + 7), tmpPosA.z + 28);
      }
      controls.target.lerp(tmpCamTarget, camLerpT);
      camera.position.lerp(tmpCamPos, camLerpP);
    } else if (state.camMode === 'tower') {
      controls.target.lerp(tmpPosA, camLerpT);
      camera.position.lerp(new Vector3(16, 14, 24), camLerpP);
    } else if (state.camMode === 'chase') {
      controls.target.lerp(tmpPosA, camLerpT);
      camera.position.lerp(new Vector3(tmpPosA.x + 15, tmpPosA.y + 6, tmpPosA.z + 18), camLerpP);
    } else if (state.camMode === 'wide') {
      controls.target.lerp(s2 ? tmpPosA.clone().lerp(tmpPosS2, 0.35) : tmpPosA, camLerpT);
      camera.position.lerp(new Vector3(tmpPosA.x + 42, tmpPosA.y + 18, 52), camLerpP);
    }
  } else {
    // Dual-Booster Synchronized Landing
    const bb = sample.booster_b;
    if (bb?.rocket) {
      simPosToThree(bb.rocket.position_m, tmpPosB);
      simQuatToThree(bb.rocket.orientation_wxyz, tmpQuat);
      boosterB.root.position.copy(tmpPosB);
      boosterB.root.quaternion.copy(tmpQuat);

      const actB = bb.action ?? [-1, 0, 0, 0];
      const thrB = Math.max(0, Math.min(1, (actB[0] + 1) * 0.5));
      const physB = bb.physics ?? {};
      const altB = Math.max(0, bb.rocket.position_m[2] - 7.2);

      boosterB.updateActuators({
        gimbalRad: [(actB[1] || 0) * 0.2, (actB[2] || 0) * 0.2],
        nozzleTempK: physB.nozzle_temp_k ?? (320 + thrB * 1400),
        legDeploy: physB.leg_deploy ?? 1,
        timeS: t
      });

      const nozB = boosterB.getNozzleWorldTransform();
      particlesB.step({
        dt: Math.max(0.016, dt),
        timeS: t,
        throttle: thrB,
        nozzlePos: nozB.position,
        exhaustDir: nozB.exhaustDir,
        nozzleExitRadius: nozB.exitRadius * 1.15,
        rocketPos: tmpPosB,
        rocketVel: new Vector3(
          bb.rocket.linear_velocity_mps?.[0] || 0,
          bb.rocket.linear_velocity_mps?.[2] || 0,
          -(bb.rocket.linear_velocity_mps?.[1] || 0)
        ),
        windThree: tmpWind,
        padY: 0,
        propellantType: ui.selPropellant.value,
        pressureRatio: 1.0
      });

      const sepM = sample.separation_m ?? tmpPosA.distanceTo(tmpPosB);
      const cwN = sample.crosswash_n ?? physA.crosswash_n ?? 0;
      const errA = Math.hypot(sample.rocket.position_m[0] + 14, sample.rocket.position_m[1]);
      const errB = Math.hypot(bb.rocket.position_m[0] - 14, bb.rocket.position_m[1]);

      ui.pfdV1.textContent = `${formatNum(altA, 0)} / ${formatNum(altB, 0)}m`;
      ui.pfdV2.textContent = `${formatNum(sepM, 1)} m`;
      ui.pfdV3.textContent = `${formatNum(cwN, 0)} N`;
      ui.pfdV4.textContent = `${formatNum(state.mission.summary?.sync_delta_s ?? 0, 2)} s`;

      ui.tAAlt.textContent = `${formatNum(altA, 1)} m`;
      ui.tAVz.textContent = `${formatNum(sample.rocket.linear_velocity_mps?.[2] ?? 0, 1)} m/s`;
      ui.tAErr.textContent = `${formatNum(errA, 2)} m`;
      ui.tAState.textContent = sample.outcome === 'landed' ? 'LANDED' : 'DESCENT';

      ui.tBAlt.textContent = `${formatNum(altB, 1)} m`;
      ui.tBVz.textContent = `${formatNum(bb.rocket.linear_velocity_mps?.[2] ?? 0, 1)} m/s`;
      ui.tBErr.textContent = `${formatNum(errB, 2)} m`;
      ui.tBState.textContent = bb.outcome === 'landed' ? 'LANDED' : 'DESCENT';

      ui.tSepM.textContent = `${formatNum(sepM, 1)} m`;
      ui.tCrosswash.textContent = `${formatNum(cwN, 0)} N`;
      ui.tMinSep.textContent = `${formatNum(state.mission.summary?.min_separation_m ?? sepM, 1)} m`;
      ui.tBothOk.textContent = state.mission.summary?.both_landed ? 'YES' : 'IN FLIGHT';
      ui.dualSyncChip.textContent = `ΔT ${formatNum(state.mission.summary?.sync_delta_s ?? 0, 2)} s`;

      const bothNow = sample.outcome === 'landed' && bb.outcome === 'landed';
      ui.hudStatusLine.textContent = bothNow
        ? 'DUAL SIDE-BOOSTERS LANDED · LZ-1 & LZ-2 SECURED'
        : `TWIN DESCENT · SEP ${formatNum(sepM, 1)}m · X-WASH ${formatNum(cwN, 0)}N`;
      ui.outcomeChip.textContent = bothNow ? 'BOTH LANDED' : 'SYNC DESCENT';
      ui.outcomeChip.className = bothNow ? 'outcome-chip landed' : 'outcome-chip nominal';
      ui.eventBanner.hidden = !bothNow;
      ui.eventBanner.textContent = 'DUAL TOUCHDOWN! · LZ-1 & LZ-2';

      const midX = 0.5 * (tmpPosA.x + tmpPosB.x);
      const midY = 0.5 * (tmpPosA.y + tmpPosB.y);
      if (state.camMode === 'director' || state.camMode === 'wide') {
        tmpCamTarget.set(midX, Math.max(8, midY * 0.72), 0);
        tmpCamPos.set(midX, Math.max(18, midY * 0.65 + 14), 46);
        controls.target.lerp(tmpCamTarget, camLerpT);
        camera.position.lerp(tmpCamPos, camLerpP);
      } else if (state.camMode === 'tower') {
        controls.target.lerp(new Vector3(midX, Math.max(7, midY * 0.6), 0), camLerpT);
        camera.position.lerp(new Vector3(0, 12, 34), camLerpP);
      } else if (state.camMode === 'chase') {
        controls.target.lerp(tmpPosA, camLerpT);
        camera.position.lerp(new Vector3(tmpPosA.x - 12, tmpPosA.y + 8, 22), camLerpP);
      }
    }
  }
}

// ============================================================================
// UI EVENT BINDINGS
// ============================================================================
document.querySelectorAll('.mode-card').forEach(btn => {
  btn.addEventListener('click', () => {
    state.mode = btn.dataset.mode;
    document.querySelectorAll('.mode-card').forEach(b => {
      const act = b.dataset.mode === state.mode;
      b.classList.toggle('active', act);
      b.setAttribute('aria-selected', String(act));
    });
    runMission();
  });
});

document.querySelectorAll('.cam-btn').forEach(btn => {
  btn.addEventListener('click', () => {
    state.camMode = btn.dataset.cam;
    ui.camLabel.textContent = state.camMode.toUpperCase();
    document.querySelectorAll('.cam-btn').forEach(b => b.classList.toggle('active', b === btn));
  });
});

document.querySelectorAll('.tod-btn').forEach(btn => {
  btn.addEventListener('click', () => {
    state.tod = btn.dataset.tod;
    env.setEnvironmentMode({ planet: 'earth', padMode: 'fixed', timeOfDay: state.tod });
    document.querySelectorAll('.tod-btn').forEach(b => b.classList.toggle('active', b === btn));
  });
});

ui.btnPlay.addEventListener('click', () => {
  state.playing = !state.playing;
  ui.btnPlay.textContent = state.playing ? 'Pause' : 'Play';
});

ui.btnRestart.addEventListener('click', () => {
  state.playTime = 0;
  state.playing = true;
  ui.btnPlay.textContent = 'Pause';
  particlesA.reset();
  particlesB.reset();
});

ui.btnRecompute.addEventListener('click', () => runMission());
ui.btnRunTop.addEventListener('click', () => runMission());
ui.selPropellant.addEventListener('change', () => runMission());
ui.selMaterial.addEventListener('change', () => runMission());
ui.selTarget.addEventListener('change', () => runMission());
ui.slWind.addEventListener('input', () => {
  ui.outWind.textContent = `${Number(ui.slWind.value).toFixed(1)} m/s`;
});
ui.slWind.addEventListener('change', () => runMission());
ui.simSpeed.addEventListener('change', () => {
  state.speed = Number(ui.simSpeed.value) || 1.0;
});
ui.scrubber.addEventListener('input', () => {
  state.playing = false;
  ui.btnPlay.textContent = 'Play';
  state.playTime = (Number(ui.scrubber.value) / 1000) * state.duration;
  applyFrameAtTime(state.playTime, 0.016);
});

// Sync initial active mode card from URL param
document.querySelectorAll('.mode-card').forEach(b => {
  const act = b.dataset.mode === state.mode;
  b.classList.toggle('active', act);
  b.setAttribute('aria-selected', String(act));
});

// ============================================================================
// RENDER LOOP & RESIZE
// ============================================================================
function onResize() {
  const w = Math.max(1, ui.viewport.clientWidth);
  const h = Math.max(1, ui.viewport.clientHeight);
  camera.aspect = w / h;
  camera.updateProjectionMatrix();
  renderer.setSize(w, h, false);
  particlesA.setViewportHeight(h);
  particlesB.setViewportHeight(h);
}
window.addEventListener('resize', onResize);
onResize();

let lastNow = performance.now();
let fpsSmooth = 60;

function animate(now) {
  requestAnimationFrame(animate);
  const dt = Math.min(0.05, Math.max(0.001, (now - lastNow) / 1000));
  lastNow = now;
  fpsSmooth = fpsSmooth * 0.92 + (1 / dt) * 0.08;
  ui.hudFps.textContent = `${Math.round(fpsSmooth)} FPS`;

  if (state.playing && state.mission) {
    state.playTime += dt * state.speed;
    if (state.playTime > state.duration + 1.4) {
      state.playTime = 0;
      particlesA.reset();
      particlesB.reset();
    }
  }

  applyFrameAtTime(Math.min(state.duration, state.playTime), dt);
  env.update({ windThree: tmpWind, timeS: state.playTime, rocketPos: tmpPosA });
  controls.update();
  renderer.render(scene, camera);
}

// Boot immediately with instant client physics so first frame renders with zero latency,
// then upgrade badge if live backend server responds.
runMission().then(() => {
  applyFrameAtTime(Math.min(state.duration, state.playTime), 0.016, true);
  renderer.render(scene, camera);
});
detectServer();

requestAnimationFrame(animate);
