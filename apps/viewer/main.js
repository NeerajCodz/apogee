import {
  ACESFilmicToneMapping,
  Box3,
  PCFSoftShadowMap,
  PerspectiveCamera,
  SRGBColorSpace,
  Vector3,
  WebGLRenderer
} from 'three';
import {
  MATERIAL_SPECS,
  PLANET_PRESETS,
  SCENARIO_PRESETS,
  computeMassProperties,
  createAppSwitcher,
  createLiveSimulation,
  createRocketAudio,
  formatNum,
  renderSparkline
} from '@apogee/ui';
import { OrbitControls } from './OrbitControls.js';
import { SVGRenderer } from './renderers/SVGRenderer.js';
import { atTime, parseSampleV2, recording } from './replay.js';
import { createScene } from './scene.js';

const el = id => document.getElementById(id);
const view = el('view');
const timeline = el('timeline');
const errorBox = el('error');

const camera = new PerspectiveCamera(42, 1, 0.08, 12000);
const model = createScene();

// Mount shared Multi-App Switcher in top header
const switcher = createAppSwitcher('viewer');
if (switcher) el('app-switcher-slot').append(switcher);

function rendererForScreen() {
  const canvas = document.createElement('canvas');
  const context = canvas.getContext('webgl2', { antialias: true });
  if (context) {
    const renderer = new WebGLRenderer({ canvas, context, antialias: true });
    renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    renderer.shadowMap.enabled = true;
    renderer.shadowMap.type = PCFSoftShadowMap;
    renderer.toneMapping = ACESFilmicToneMapping;
    renderer.toneMappingExposure = 1.15;
    renderer.outputColorSpace = SRGBColorSpace;
    el('engine').textContent = 'Three.js · WebGL 2 PBR + GPU Particles';
    return renderer;
  }
  el('engine').textContent = 'Three.js · SVG Fallback';
  return new SVGRenderer();
}

const renderer = rendererForScreen();
renderer.setClearColor(0x07111a);
view.append(renderer.domElement);
model.attachRenderer(renderer);

const controls = new OrbitControls(camera, renderer.domElement);
controls.enableDamping = true;
controls.dampingFactor = 0.08;
controls.minDistance = 1.2;
controls.maxDistance = 4000;

const directions = [new Vector3(1, 0, 0), new Vector3(0, 0, -1), new Vector3(0, 1, 0)];
const axesGroups = Array.from(el('axes').children);

// Application State
let appMode = 'live'; // 'live' | 'replay'
let serverOnline = false;
let serverSessionId = null;
let serverStepInFlight = false;
let liveSim = createLiveSimulation(SCENARIO_PRESETS.nominal);
let liveVehicle = null;
let liveEnv = null;
let liveFrame = null;
let livePrevPos = null;
let livePrevTime = null;
let liveVelThree = new Vector3();

let replayRecord = null;
let replayCurrent = null;
let loadId = 0;

let playing = true;
let cameraMode = 'chase'; // 'orbit' | 'chase' | 'pad' | 'engine'
const overlayState = { comCop: false, forces: false, cutaway: false, trail: true, particles: true, glideSlope: false };
const audio = createRocketAudio();

let sparkAlt = [];
let sparkThrust = [];
let simAccumulator = 0;
let lastRaf = performance.now();

// Manual flight keyboard controls
const keysDown = new Set();
let manualThrottle = 0.45;
window.addEventListener('keydown', e => {
  if (e.target && ['INPUT', 'SELECT', 'TEXTAREA'].includes(e.target.tagName)) return;
  keysDown.add(e.code);
  if (e.code === 'Space' && appMode === 'live' && el('ctrl-policy').value === 'manual') {
    e.preventDefault();
    manualThrottle = manualThrottle > 0.05 ? 0 : 0.45;
  }
});
window.addEventListener('keyup', e => keysDown.delete(e.code));

function sampleManualAction(dt) {
  if (keysDown.has('ShiftLeft') || keysDown.has('ShiftRight') || keysDown.has('ArrowUp')) {
    manualThrottle = Math.min(1, manualThrottle + dt * 0.75);
  }
  if (keysDown.has('ControlLeft') || keysDown.has('ControlRight') || keysDown.has('ArrowDown')) {
    manualThrottle = Math.max(0, manualThrottle - dt * 0.75);
  }
  const pitch = (keysDown.has('KeyW') ? 1 : 0) - (keysDown.has('KeyS') ? 1 : 0);
  const yaw = (keysDown.has('KeyD') ? 1 : 0) - (keysDown.has('KeyA') ? 1 : 0);
  const roll = (keysDown.has('KeyE') ? 1 : 0) - (keysDown.has('KeyQ') ? 1 : 0);
  return [manualThrottle * 2 - 1, pitch * 0.85, yaw * 0.85, roll * 0.85];
}

function updateAxesGizmo() {
  const inverse = camera.quaternion.clone().invert();
  axesGroups.forEach((group, i) => {
    const v = directions[i].clone().applyQuaternion(inverse);
    const [line, label] = group.children;
    line.setAttribute('x2', (v.x * 24).toFixed(1));
    line.setAttribute('y2', (-v.y * 24).toFixed(1));
    label.setAttribute('x', (v.x * 32).toFixed(1));
    label.setAttribute('y', (-v.y * 32).toFixed(1));
  });
}

const _camTarget = new Vector3();
const _camPos = new Vector3();
const _nozzleTmp = new Vector3();
const _dirTmp = new Vector3();

function snapChaseCamera(pos) {
  controls.target.set(pos.x, pos.y - 1.4, pos.z);
  camera.position.set(pos.x + 19, Math.max(4.0, pos.y + 4.5), pos.z + 22);
  controls.update();
}

function updateCamera(dt) {
  const frame = appMode === 'live' ? liveFrame : replayCurrent;
  if (!frame) return;
  const pos = frame.position;
  const smooth = 1 - Math.exp(-dt * 7.5);
  const isV1 = appMode === 'replay' && replayRecord?.schemaVersion === 1;
  const scale = isV1 ? 0.25 : 1.0;

  if (cameraMode === 'chase') {
    _camTarget.set(pos.x, Math.max(2.0 * scale, pos.y - 1.4 * scale), pos.z);
    controls.target.lerp(_camTarget, smooth);
    _camPos.set(pos.x + 19 * scale, Math.max(3.5 * scale, pos.y + 4.5 * scale), pos.z + 22 * scale);
    camera.position.lerp(_camPos, smooth);
  } else if (cameraMode === 'pad') {
    _camTarget.set(pos.x, Math.max(1.5, pos.y - 1.5 * scale), pos.z);
    controls.target.lerp(_camTarget, smooth);
    _camPos.set(24 * scale, 2.2 * scale, 26 * scale);
    camera.position.lerp(_camPos, smooth);
  } else if (cameraMode === 'engine') {
    const rig = model.getRocketRig();
    const noz = rig.getNozzleWorldTransform(_nozzleTmp, _dirTmp);
    _camTarget.copy(noz.position);
    controls.target.lerp(_camTarget, smooth * 1.4);
    _camPos.set(pos.x + 7.5 * scale, Math.max(1.1, noz.position.y - 1.2 * scale), pos.z + 8.5 * scale);
    camera.position.lerp(_camPos, smooth * 1.4);
  }
  controls.update();
}

function homeView() {
  cameraMode = 'orbit';
  syncCameraButtons();
  const halfFov = ((camera.fov || 42) * Math.PI) / 360;
  if (appMode === 'replay' && replayRecord) {
    const bounds = new Box3().expandByPoint(replayRecord.pad.position);
    for (const f of replayRecord.frames) bounds.expandByPoint(f.position);
    bounds.getCenter(controls.target);
    const radius = bounds.getSize(new Vector3()).length() / 2 + 2.0;
    const dist = Math.max(10, (radius / Math.tan(halfFov)) * 1.25) / Math.min(1, camera.aspect);
    camera.position.set(0.62, 0.36, 0.72).normalize().multiplyScalar(Math.min(dist, 2500)).add(controls.target);
  } else {
    const pos = liveFrame?.position ?? new Vector3(0, 62, 0);
    const alt = Math.max(14, pos.y);
    const span = alt + 20;
    const dist = Math.max(46, (span / (2 * Math.tan(halfFov))) * 1.18) / Math.min(1, camera.aspect);
    controls.target.set(pos.x * 0.4, alt * 0.48, pos.z * 0.4);
    camera.position.set(0.58, 0.28, 0.76).normalize().multiplyScalar(dist).add(controls.target);
  }
  controls.update();
}

function resize() {
  const w = view.clientWidth;
  const h = view.clientHeight;
  if (!w || !h) return;
  camera.aspect = w / h;
  camera.updateProjectionMatrix();
  renderer.setSize(w, h);
  model.setViewportHeight(h);
}

resize();
new ResizeObserver(resize).observe(view);

// Telemetry HUD updates
function updateHUD(frame, velocityThree) {
  if (!frame) return;
  const phys = frame.physics ?? null;
  const pos = frame.position;
  const footZ = Math.abs(model.getRocketRig().spec.foot_z_m ?? 7.2);
  const altAgl = Math.max(0, pos.y - footZ);

  const vz = velocityThree.y;
  const vh = Math.hypot(velocityThree.x, velocityThree.z);

  // Tilt angle from rocket up vector (+Y in Three.js)
  const up = new Vector3(0, 1, 0).applyQuaternion(frame.rotation);
  const tiltDeg = (Math.acos(Math.max(-1, Math.min(1, up.y))) * 180) / Math.PI;

  el('hud-alt').textContent = formatNum(altAgl, 1) + ' m';
  el('hud-vz').textContent = formatNum(vz, 2) + ' m/s';
  el('hud-vh').textContent = formatNum(vh, 2) + ' m/s';
  el('hud-tilt').textContent = formatNum(tiltDeg, 1) + '°';
  el('hud-xy').textContent = `${formatNum(pos.x, 1)}, ${formatNum(-pos.z, 1)}`;

  if (phys) {
    const gMag = Math.hypot(...phys.gravity_world_mps2);
    const weight = phys.mass_kg * gMag;
    const twr = weight > 1 ? phys.thrust_n / weight : 0;
    const gDeg = (Math.hypot(phys.gimbal_rad[0], phys.gimbal_rad[1]) * 180) / Math.PI;
    const windMag = Math.hypot(...phys.wind_world_mps);

    el('hud-thrust').textContent = formatNum(phys.thrust_n / 1000, 1) + ' kN';
    el('hud-twr').textContent = formatNum(twr, 2);
    el('hud-mass').textContent = formatNum(phys.mass_kg, 0) + ' kg';
    el('hud-com').textContent = formatNum(phys.com_body_m[2], 2) + ' m';
    el('hud-gimbal').textContent = formatNum(gDeg, 1) + '°';
    el('hud-q').textContent = formatNum(phys.dynamic_pressure_pa / 1000, 2) + ' kPa';
    el('hud-wind').textContent = formatNum(windMag, 1) + ' m/s';

    const propPct = Math.max(0, Math.min(100, phys.propellant_fraction * 100));
    el('hud-prop').textContent = `${formatNum(propPct, 1)}% (${formatNum(phys.propellant_kg, 0)} kg)`;
    el('prop-fill-lox').style.width = `${Math.max(0, Math.min(100, phys.lox_fraction * 100)).toFixed(1)}%`;
    el('prop-fill-rp1').style.width = `${Math.max(0, Math.min(100, phys.fuel_fraction * 100)).toFixed(1)}%`;
    el('action').textContent = `Thrust ${formatNum(phys.thrust_n / 1000, 1)} kN · Gimbal ${formatNum(gDeg, 1)}°`;

    sparkAlt.push(altAgl);
    sparkThrust.push(phys.thrust_n / 1000);
    if (sparkAlt.length > 90) {
      sparkAlt.shift();
      sparkThrust.shift();
    }
    renderSparkline(el('spark-alt'), sparkAlt, { color: '#3fd8f4', fill: 'rgba(63,216,244,0.14)', min: 0 });
    renderSparkline(el('spark-thrust'), sparkThrust, { color: '#ff7a3d', fill: 'rgba(255,122,61,0.15)', min: 0 });
  } else {
    const thrPct = frame.action ? ((frame.action[0] + 1) * 50).toFixed(1) + '%' : '—';
    el('hud-thrust').textContent = thrPct;
    el('hud-twr').textContent = '—';
    el('hud-mass').textContent = 'v1';
    el('hud-com').textContent = '0.00 m';
    el('hud-gimbal').textContent = '—';
    el('hud-q').textContent = '—';
    el('hud-wind').textContent = '—';
    el('hud-prop').textContent = 'v1 Telemetry';
    el('action').textContent = 'Throttle ' + thrPct;
  }

  const st = (frame.outcome ?? frame.status ?? 'in progress').replaceAll('_', ' ');
  const pill = el('status');
  pill.textContent = st.toUpperCase();
  pill.className = 'apogee-pill ' + (
    st === 'landed' ? 'live'
      : st === 'crashed' || st === 'out of bounds' ? 'danger'
        : st === 'timeout' ? 'warn'
          : ''
  );

  el('time').textContent = frame.time.toFixed(3) + ' s';
}

// Read studio panel config
function readStudioConfig() {
  const offset = Number(el('ctrl-offset0').value);
  const sc = SCENARIO_PRESETS[el('ctrl-scenario').value];
  return {
    planet: el('ctrl-planet').value,
    pad_mode: el('ctrl-pad-mode').value,
    gravity_mps2: Number(el('ctrl-gravity').value),
    material_preset: el('ctrl-material').value,
    engine_count: Number(el('ctrl-engines').value) || 1,
    auto_engine_out_time_s: sc?.auto_engine_out_time_s ?? null,
    propellant_fraction: Number(el('ctrl-prop').value) / 100,
    wind_speed_mps: Number(el('ctrl-wind').value),
    wind_dir_deg: Number(el('ctrl-wind-dir').value),
    turbulence: Number(el('ctrl-turb').value),
    initial_pos_m: [offset * 0.78, -offset * 0.62, Number(el('ctrl-alt0').value)],
    initial_vel_mps: [-offset * 0.22, offset * 0.16, -13.5],
    initial_tilt_deg: Number(el('ctrl-tilt0').value),
    seed: Number(el('ctrl-seed').value) || 42,
    policy: el('ctrl-policy').value
  };
}

function updateMaterialReadouts() {
  const preset = el('ctrl-material').value;
  const propFrac = Number(el('ctrl-prop').value) / 100;
  const mp = computeMassProperties(preset, propFrac);
  const spec = MATERIAL_SPECS[preset] ?? MATERIAL_SPECS.al_li_2195;
  el('val-drymass').textContent = `${formatNum(mp.dry_mass_kg, 0)} kg`;
  el('val-maxthrust').textContent = `${formatNum(mp.max_thrust_n / 1000, 0)} kN`;
  el('material-badge').textContent = `${spec.label} · ${spec.density_kgm3} kg/m³`;
}

function applyScenarioToControls(scenarioId) {
  const sc = SCENARIO_PRESETS[scenarioId];
  if (!sc) return;
  const p = PLANET_PRESETS[sc.planet] ?? PLANET_PRESETS.earth;
  el('ctrl-planet').value = sc.planet;
  el('ctrl-pad-mode').value = sc.pad_mode ?? 'fixed';
  el('ctrl-engines').value = String(sc.engine_count ?? 1);
  el('ctrl-gravity').value = String(p.g0);
  el('ctrl-material').value = sc.material_preset;
  el('ctrl-prop').value = String(Math.round(sc.propellant_fraction * 100));
  el('ctrl-wind').value = String(sc.wind_speed_mps);
  el('ctrl-wind-dir').value = String(sc.wind_dir_deg);
  el('ctrl-turb').value = String(sc.turbulence);
  el('ctrl-alt0').value = String(Math.round(sc.initial_pos_m[2]));
  el('ctrl-offset0').value = String(Math.round(Math.hypot(sc.initial_pos_m[0], sc.initial_pos_m[1])));
  el('ctrl-tilt0').value = String(sc.initial_tilt_deg);
  syncSliderLabels();
  updateMaterialReadouts();
}

function syncSliderLabels() {
  el('val-gravity').textContent = `${Number(el('ctrl-gravity').value).toFixed(2)} m/s²`;
  el('val-wind').textContent = `${Number(el('ctrl-wind').value).toFixed(1)} m/s`;
  el('val-wind-dir').textContent = `${el('ctrl-wind-dir').value}°`;
  el('val-turb').textContent = Number(el('ctrl-turb').value).toFixed(2);
  el('val-prop').textContent = `${el('ctrl-prop').value}%`;
  el('val-alt0').textContent = `${el('ctrl-alt0').value} m`;
  el('val-offset0').textContent = `${el('ctrl-offset0').value} m`;
  el('val-tilt0').textContent = `${Number(el('ctrl-tilt0').value).toFixed(1)}°`;
  el('manual-hint').hidden = !(appMode === 'live' && el('ctrl-policy').value === 'manual');
}

// Live Mode Launch / Reset
async function resetLiveSimulation() {
  const cfg = readStudioConfig();
  sparkAlt = [];
  sparkThrust = [];
  livePrevPos = null;
  livePrevTime = null;
  liveVelThree.set(0, 0, 0);
  simAccumulator = 0;

  let initPayload = null;
  if (serverOnline) {
    try {
      const resp = await fetch('/api/sim/reset', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(cfg)
      });
      if (resp.ok) {
        initPayload = await resp.json();
        serverSessionId = initPayload.session_id;
      }
    } catch {
      serverOnline = false;
      syncBackendStatus();
    }
  }

  if (!initPayload) {
    serverSessionId = null;
    initPayload = liveSim.reset(cfg);
  }

  liveVehicle = initPayload.vehicle;
  liveEnv = initPayload.environment;
  model.setVehicleSpec({ ...liveVehicle, engine_count: cfg.engine_count, mode: 'v2' });
  model.setEnvironmentMode({
    planet: liveEnv.planet ?? cfg.planet,
    padMode: liveEnv.pad_mode ?? cfg.pad_mode,
    timeOfDay: el('ctrl-tod').value
  });
  model.particles.reset();
  model.overlay.clearTrajectory();
  audio.reset();

  const frame = parseSampleV2(initPayload.sample);
  liveFrame = frame;
  livePrevPos = frame.position.clone();
  livePrevTime = frame.time;

  model.show(frame, { stepParticles: false, appendTrail: true });
  updateHUD(frame, liveVelThree);

  el('type').textContent = serverOnline ? 'Live MuJoCo · Telemetry v2' : 'Live 6-DOF · Telemetry v2';
  const scLabel = SCENARIO_PRESETS[el('ctrl-scenario').value]?.label ?? 'Custom Flight';
  el('name').textContent = `${liveVehicle.name ?? 'APOGEE Mk-II'} · ${scLabel}`;
  el('frame').textContent = serverOnline ? 'MUJOCO LIVE' : 'CLIENT 6-DOF';
  playing = true;
  el('toggle').textContent = 'Pause';
  cameraMode = 'chase';
  syncCameraButtons();
  snapChaseCamera(frame.position);
}

async function stepLiveOnce(dt = 0.05) {
  if (!liveFrame || liveFrame.outcome) {
    playing = false;
    el('toggle').textContent = 'Relaunch';
    return;
  }

  const policy = el('ctrl-policy').value;
  const manualAction = policy === 'manual' ? sampleManualAction(dt) : null;

  let nextSample = null;
  if (serverOnline && serverSessionId) {
    if (serverStepInFlight) return;
    serverStepInFlight = true;
    try {
      const resp = await fetch('/api/sim/step', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          session_id: serverSessionId,
          steps: 1,
          policy,
          manual_action: manualAction
        })
      });
      if (resp.ok) {
        const data = await resp.json();
        nextSample = data.samples?.at(-1) ?? null;
      }
    } catch {
      serverOnline = false;
      syncBackendStatus();
    } finally {
      serverStepInFlight = false;
    }
  } else {
    const res = liveSim.step(dt, policy, manualAction);
    nextSample = res.sample;
  }

  if (!nextSample) return;
  const frame = parseSampleV2(nextSample);
  if (livePrevPos && livePrevTime !== null && frame.time > livePrevTime) {
    liveVelThree.copy(frame.position).sub(livePrevPos).divideScalar(frame.time - livePrevTime);
  }
  livePrevPos = frame.position.clone();
  livePrevTime = frame.time;
  liveFrame = frame;

  model.show({ ...frame, velocity: liveVelThree }, { stepParticles: false, appendTrail: true });
  updateHUD(frame, liveVelThree);

  if (frame.outcome) {
    playing = false;
    el('toggle').textContent = 'Relaunch';
  }
}

// Replay Mode
function showReplayAt(time) {
  if (!replayRecord) return;
  const prev = replayCurrent;
  replayCurrent = atTime(replayRecord, time);
  const vel = new Vector3();
  if (prev && Math.abs(replayCurrent.time - prev.time) > 1e-5) {
    vel.copy(replayCurrent.position).sub(prev.position).divideScalar(replayCurrent.time - prev.time);
  }
  model.show({ ...replayCurrent, velocity: vel }, { stepParticles: false });
  updateHUD(replayCurrent, vel);

  el('frame').textContent = `FRAME ${replayCurrent.index + 1} / ${replayRecord.frames.length}`;
  const duration = replayRecord.end - replayRecord.start;
  timeline.value = duration ? ((replayCurrent.time - replayRecord.start) / duration) * timeline.max : 0;
  el('toggle').textContent = playing ? 'Pause' : replayCurrent.time === replayRecord.end ? 'Replay' : 'Play';
}

async function loadReplayFile(file) {
  errorBox.hidden = true;
  const id = ++loadId;
  try {
    let data;
    if (file) {
      if (file.size > 32 * 1024 * 1024) throw new Error('Select a recording under 32 MiB.');
      data = JSON.parse(await file.text());
    } else {
      const response = await fetch('./pid-debug-v1.json');
      if (!response.ok) throw new Error('Cannot load bundled sample.');
      data = await response.json();
    }
    if (id !== loadId) return;
    const next = recording(data);
    replayRecord = next;
    switchMode('replay');
    model.load(replayRecord);
    el('name').textContent = file?.name ?? 'Bundled PID Debug · Seed 42';
    el('type').textContent = `Flight Replay · Telemetry v${replayRecord.schemaVersion}`;
    sparkAlt = [];
    sparkThrust = [];
    playing = true;
    homeView();
    showReplayAt(replayRecord.start);
  } catch (reason) {
    if (id !== loadId) return;
    el('message').textContent = 'Could not open recording: ' + reason.message;
    errorBox.hidden = false;
  }
}

function switchMode(nextMode) {
  appMode = nextMode;
  const isLive = appMode === 'live';
  el('mode-live').classList.toggle('primary', isLive);
  el('mode-replay').classList.toggle('primary', !isLive);
  el('mode-live').setAttribute('aria-selected', String(isLive));
  el('mode-replay').setAttribute('aria-selected', String(!isLive));
  timeline.hidden = isLive;
  el('step-once').hidden = !isLive;
  el('manual-hint').hidden = !(isLive && el('ctrl-policy').value === 'manual');
  el('footer-mode').textContent = isLive
    ? 'APOGEE Mk-II · Live 6-DOF Mass/CoM/TVC/Particle Physics'
    : 'APOGEE Flight Replay · Telemetry v1 & v2 Playback';
}

function syncCameraButtons() {
  document.querySelectorAll('.cam-btn').forEach(btn => {
    btn.classList.toggle('active', btn.dataset.cam === cameraMode);
  });
}

function syncBackendStatus() {
  const pill = el('backend-pill');
  if (serverOnline) {
    pill.textContent = 'MuJoCo + RL Server';
    pill.className = 'apogee-pill live';
    el('rl-server-note').hidden = true;
    el('rl-controls').hidden = false;
  } else {
    pill.textContent = 'Client 6-DOF';
    pill.className = 'apogee-pill';
    el('rl-server-note').hidden = false;
    el('rl-controls').hidden = true;
  }
}

async function probeServer() {
  try {
    const controller = new AbortController();
    const timer = setTimeout(() => controller.abort(), 1100);
    const resp = await fetch('/api/health', { signal: controller.signal });
    clearTimeout(timer);
    if (resp.ok) {
      const json = await resp.json();
      if (json?.ok) {
        serverOnline = true;
        syncBackendStatus();
      }
    }
  } catch {
    serverOnline = false;
    syncBackendStatus();
  }
}

// RL Training polling (when connected to apogee.server)
let trainPollTimer = null;
async function startRLTraining() {
  if (!serverOnline) return;
  try {
    el('btn-train').disabled = true;
    el('rl-progress').hidden = false;
    el('rl-status-label').textContent = 'Starting…';
    const resp = await fetch('/api/train/start', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        algorithm: el('rl-algo').value,
        total_timesteps: Number(el('rl-steps').value) || 25000,
        seed: Number(el('ctrl-seed').value) || 42,
        preset: el('ctrl-planet').value
      })
    });
    if (!resp.ok) throw new Error('Training request failed');
    const { job_id } = await resp.json();
    clearInterval(trainPollTimer);
    trainPollTimer = setInterval(async () => {
      try {
        const sr = await fetch(`/api/train/status?job_id=${encodeURIComponent(job_id)}`);
        if (!sr.ok) return;
        const st = await sr.json();
        el('rl-status-label').textContent = `${st.status} (${st.timesteps}/${st.total_timesteps})`;
        el('rl-rate').textContent = `${((st.landing_rate || 0) * 100).toFixed(0)}% land`;
        if (Array.isArray(st.history) && st.history.length > 1) {
          renderSparkline(el('spark-rl'), st.history.map(h => h.reward), { color: '#38e0a8', fill: 'rgba(56,224,168,0.16)' });
        }
        if (st.status !== 'running') {
          clearInterval(trainPollTimer);
          el('btn-train').disabled = false;
        }
      } catch {
        clearInterval(trainPollTimer);
        el('btn-train').disabled = false;
      }
    }, 1000);
  } catch (err) {
    el('btn-train').disabled = false;
    el('rl-status-label').textContent = err.message;
  }
}

// Wire UI Controls
el('mode-live').onclick = () => {
  switchMode('live');
  resetLiveSimulation();
};
el('mode-replay').onclick = () => {
  if (replayRecord) {
    switchMode('replay');
    model.load(replayRecord);
    homeView();
    showReplayAt(replayRecord.start);
  } else {
    loadReplayFile(null);
  }
};

el('toggle').onclick = () => {
  if (appMode === 'live') {
    if (liveFrame?.outcome) {
      resetLiveSimulation();
      return;
    }
    playing = !playing;
    el('toggle').textContent = playing ? 'Pause' : 'Play';
  } else if (replayRecord) {
    if (!playing && replayCurrent?.time >= replayRecord.end) {
      showReplayAt(replayRecord.start);
    }
    playing = !playing;
    el('toggle').textContent = playing ? 'Pause' : 'Play';
  }
};

el('step-once').onclick = () => {
  if (appMode === 'live') {
    playing = false;
    el('toggle').textContent = 'Play';
    stepLiveOnce(0.05);
  }
};

el('reset').onclick = () => {
  if (appMode === 'live') resetLiveSimulation();
  else if (replayRecord) {
    playing = false;
    showReplayAt(replayRecord.start);
  }
};

timeline.oninput = () => {
  if (!replayRecord) return;
  playing = false;
  const frac = timeline.valueAsNumber / Number(timeline.max);
  showReplayAt(frac === 1 ? replayRecord.end : replayRecord.start + frac * (replayRecord.end - replayRecord.start));
};

el('home').onclick = homeView;
el('dismiss').onclick = () => { errorBox.hidden = true; };
el('open').disabled = false;
el('open').onclick = () => el('file').click();
el('file').onchange = () => {
  const [file] = el('file').files;
  el('file').value = '';
  if (file) loadReplayFile(file);
};

el('export-v2').onclick = () => {
  const payload = liveSim.exportRecordingV2();
  const blob = new Blob([JSON.stringify(payload, null, 2)], { type: 'application/json' });
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = `apogee-flight-${payload.environment.planet}-v2.json`;
  a.click();
  setTimeout(() => URL.revokeObjectURL(url), 2000);
};

el('toggle-drawer').onclick = () => {
  const drawer = el('studio-drawer');
  drawer.hidden = !drawer.hidden;
  el('toggle-drawer').classList.toggle('active', !drawer.hidden);
  el('toggle-drawer').setAttribute('aria-expanded', String(!drawer.hidden));
  setTimeout(resize, 20);
};

el('btn-launch').onclick = () => {
  switchMode('live');
  resetLiveSimulation();
};
el('btn-load-pid-v1').onclick = () => loadReplayFile(null);
el('btn-train').onclick = startRLTraining;

el('ctrl-scenario').onchange = () => {
  applyScenarioToControls(el('ctrl-scenario').value);
  switchMode('live');
  resetLiveSimulation();
};

el('ctrl-planet').onchange = () => {
  const p = PLANET_PRESETS[el('ctrl-planet').value] ?? PLANET_PRESETS.earth;
  el('ctrl-gravity').value = String(p.g0);
  if (p.id === 'moon') {
    el('ctrl-wind').value = '0';
    el('ctrl-turb').value = '0';
    el('ctrl-pad-mode').value = 'fixed';
  }
  syncSliderLabels();
  model.setEnvironmentMode({
    planet: p.id,
    padMode: el('ctrl-pad-mode').value,
    timeOfDay: el('ctrl-tod').value
  });
};

el('ctrl-pad-mode').onchange = () => {
  model.setEnvironmentMode({ padMode: el('ctrl-pad-mode').value });
};

el('ctrl-tod').onchange = () => {
  model.setEnvironmentMode({ timeOfDay: el('ctrl-tod').value });
};

el('ctrl-engines').onchange = () => {
  model.setEngineCluster(Number(el('ctrl-engines').value) || 1);
};

el('ctrl-material').onchange = () => {
  model.setMaterialPreset(el('ctrl-material').value);
  updateMaterialReadouts();
};

el('ctrl-policy').onchange = syncSliderLabels;
for (const id of ['ctrl-gravity', 'ctrl-wind', 'ctrl-wind-dir', 'ctrl-turb', 'ctrl-prop', 'ctrl-alt0', 'ctrl-offset0', 'ctrl-tilt0']) {
  el(id).oninput = () => {
    syncSliderLabels();
    if (id === 'ctrl-prop') updateMaterialReadouts();
  };
}

document.querySelectorAll('.cam-btn').forEach(btn => {
  btn.onclick = () => {
    cameraMode = btn.dataset.cam;
    syncCameraButtons();
  };
});

function bindOverlayToggle(btnId, key) {
  el(btnId).onclick = () => {
    overlayState[key] = !overlayState[key];
    el(btnId).classList.toggle('active', overlayState[key]);
    model.setOverlayOptions(overlayState);
  };
}
bindOverlayToggle('ov-com', 'comCop');
bindOverlayToggle('ov-forces', 'forces');
bindOverlayToggle('ov-cutaway', 'cutaway');
bindOverlayToggle('ov-trail', 'trail');
bindOverlayToggle('ov-particles', 'particles');
bindOverlayToggle('ov-corridor', 'glideSlope');

el('ov-sound').onclick = () => {
  const on = audio.toggle();
  el('ov-sound').classList.toggle('active', on);
  el('ov-sound').textContent = on ? 'Sound On' : 'Sound Off';
};

// Continuous 60 FPS Render & Particle Physics Loop
function animate(now) {
  requestAnimationFrame(animate);
  const realDt = Math.min(0.05, Math.max(0.001, (now - lastRaf) / 1000));
  lastRaf = now;
  const speedMul = Number(el('speed').value) || 1;

  if (playing) {
    if (appMode === 'live') {
      simAccumulator += realDt * speedMul;
      const stepDt = 0.05;
      let steps = 0;
      while (simAccumulator >= stepDt && steps < 3) {
        simAccumulator -= stepDt;
        stepLiveOnce(stepDt);
        steps++;
      }
    } else if (replayRecord && replayCurrent) {
      const nextTime = replayCurrent.time + realDt * speedMul;
      if (nextTime >= replayRecord.end) {
        playing = false;
        showReplayAt(replayRecord.end);
      } else {
        showReplayAt(nextTime);
      }
    }
  }

  model.stepVisuals(realDt * (playing ? Math.max(0.25, speedMul) : 0.25));
  const activeFrame = appMode === 'live' ? liveFrame : replayCurrent;
  if (activeFrame) {
    const phys = activeFrame.physics;
    const maxThrust = model.getRocketRig().spec.max_thrust_n ?? 75000;
    const throttle = phys ? Math.min(1, phys.thrust_n / Math.max(1, maxThrust)) : 0;
    audio.update({
      throttle: playing ? throttle : 0,
      rcsTorque: phys?.rcs_torque_body_nm ?? null,
      windSpeedMps: phys?.wind_world_mps ? Math.hypot(...phys.wind_world_mps) : 0,
      airDensity: phys?.air_density_kgm3 ?? 1.225,
      distanceM: camera.position.distanceTo(activeFrame.position),
      legDeploy: phys?.leg_deploy ?? 1,
      groundContactN: phys?.ground_contact_n ?? 0,
      outcome: activeFrame.outcome ?? null
    });
  }
  updateCamera(realDt);
  renderer.render(model.scene, camera);
  updateAxesGizmo();
}

// Boot
applyScenarioToControls('nominal');
model.setOverlayOptions(overlayState);
probeServer().finally(() => {
  resetLiveSimulation();
  lastRaf = performance.now();
  requestAnimationFrame(animate);
});
