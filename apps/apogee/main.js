import * as THREE from 'three';
import { OrbitControls } from './OrbitControls.js';
import {
  APP_CATALOG,
  MATERIAL_SPECS,
  PLANET_PRESETS,
  VEHICLE_DEFAULTS,
  createLandingComplex,
  createLiveSimulation,
  createParticleSystem,
  createPhysicsVectors,
  createRealisticRocket,
  createRocketAudio,
  resolveAppHref,
} from '@apogee/ui';

function configureAppSwitcher() {
  const byId = Object.fromEntries(APP_CATALOG.map((a) => [a.id, a]));
  document.querySelectorAll('.app-switcher a[data-app]').forEach((a) => {
    const entry = byId[a.dataset.app];
    if (entry) a.href = resolveAppHref(entry);
  });
}

const PHASE2_SCENARIOS = {
  earth_pad: {
    planet: 'earth', padMode: 'fixed', timeOfDay: 'day', cluster: 1,
    material: 'al_li_2195', fuel: 68, alt: 80, offset: 10, tilt: 6,
    wind: 6.0, windDir: 45, turb: 20, policy: 'autopilot',
  },
  droneship: {
    planet: 'earth', padMode: 'droneship', timeOfDay: 'golden', cluster: 3,
    material: 'al_li_2195', fuel: 74, alt: 95, offset: -16, tilt: 7,
    wind: 9.5, windDir: 110, turb: 40, policy: 'mpc',
  },
  engine_out: {
    planet: 'earth', padMode: 'fixed', timeOfDay: 'day', cluster: 3,
    material: 'al_li_2195', fuel: 72, alt: 90, offset: 14, tilt: 6,
    wind: 7.0, windDir: 35, turb: 30, policy: 'mpc', autoEngineOutS: 3.5,
  },
  reentry_burn: {
    planet: 'earth', padMode: 'droneship', timeOfDay: 'night', cluster: 9,
    material: 'steel_304l', fuel: 80, alt: 175, offset: 28, tilt: 11,
    wind: 14.0, windDir: 75, turb: 55, policy: 'gfold',
  },
  mars: {
    planet: 'mars', padMode: 'fixed', timeOfDay: 'day', cluster: 3,
    material: 'carbon_composite', fuel: 62, alt: 105, offset: -14, tilt: 6,
    wind: 11.5, windDir: 210, turb: 35, policy: 'gfold',
  },
  moon: {
    planet: 'moon', padMode: 'fixed', timeOfDay: 'night', cluster: 1,
    material: 'carbon_composite', fuel: 55, alt: 90, offset: 18, tilt: 5,
    wind: 0.0, windDir: 0, turb: 0, policy: 'rl',
  },
};

const YIELD_MPA = { al_li_2195: 540, steel_304l: 290, carbon_composite: 600 };

function renderDualSparkline(svgEl, seriesA, seriesB, colorA, colorB) {
  const W = 280;
  const H = 68;
  const pad = 5;
  if (!seriesA.length) {
    svgEl.innerHTML = '';
    return;
  }
  const makePath = (arr) => {
    const min = Math.min(...arr);
    const max = Math.max(...arr);
    const span = Math.max(1e-4, max - min);
    return arr
      .map((v, i) => {
        const x = pad + (i / Math.max(1, arr.length - 1)) * (W - pad * 2);
        const y = H - pad - ((v - min) / span) * (H - pad * 2);
        return `${i === 0 ? 'M' : 'L'}${x.toFixed(1)},${y.toFixed(1)}`;
      })
      .join(' ');
  };
  const grid =
    `<line x1="0" y1="${H * 0.25}" x2="${W}" y2="${H * 0.25}" stroke="#162634" stroke-dasharray="3 3"/>` +
    `<line x1="0" y1="${H * 0.5}" x2="${W}" y2="${H * 0.5}" stroke="#162634" stroke-dasharray="3 3"/>` +
    `<line x1="0" y1="${H * 0.75}" x2="${W}" y2="${H * 0.75}" stroke="#162634" stroke-dasharray="3 3"/>`;
  const pathA = `<path d="${makePath(seriesA)}" fill="none" stroke="${colorA}" stroke-width="1.75"/>`;
  const pathB = seriesB?.length
    ? `<path d="${makePath(seriesB)}" fill="none" stroke="${colorB}" stroke-width="1.5" opacity="0.88"/>`
    : '';
  svgEl.innerHTML = grid + pathA + pathB;
}

function quatTiltDeg(qWxyz) {
  const [, x, y] = qWxyz;
  const upZ = THREE.MathUtils.clamp(1 - 2 * (x * x + y * y), -1, 1);
  return THREE.MathUtils.radToDeg(Math.acos(upZ));
}

function getClusterLedCoords(count) {
  if (count === 1) return [[50, 50]];
  if (count === 3) {
    return [0, 1, 2].map((i) => {
      const a = (i * 2 * Math.PI) / 3 - Math.PI / 2;
      return [50 + Math.cos(a) * 26, 50 + Math.sin(a) * 26];
    });
  }
  const pts = [[50, 50]];
  for (let i = 0; i < 8; i++) {
    const a = (i * Math.PI) / 4;
    pts.push([50 + Math.cos(a) * 32, 50 + Math.sin(a) * 32]);
  }
  return pts;
}

function computePredictedCurve(pos, vel, planetId, padZ = 0) {
  const g0 = PLANET_PRESETS[planetId]?.g0 ?? 9.81;
  const zFoot = Math.abs(VEHICLE_DEFAULTS.foot_z_m) + padZ;
  const alt = Math.max(1, pos[2] - zFoot);
  const tGo = THREE.MathUtils.clamp(Math.sqrt((2 * alt) / Math.max(2.2, g0 * 0.45)) + 1.5, 2.2, 22);
  const r0 = pos;
  const rF = [0, 0, zFoot];
  const v0 = vel;
  const vF = [0, 0, -0.5];
  const invT2 = 1 / (tGo * tGo);
  const invT3 = invT2 / tGo;
  const c2 = [0, 1, 2].map((i) => (3 * (rF[i] - r0[i]) - (2 * v0[i] + vF[i]) * tGo) * invT2);
  const c3 = [0, 1, 2].map((i) => (2 * (r0[i] - rF[i]) + (v0[i] + vF[i]) * tGo) * invT3);

  const pts = [];
  for (let s = 0; s <= 32; s++) {
    const t = (s / 32) * tGo;
    const x = r0[0] + v0[0] * t + c2[0] * t * t + c3[0] * t * t * t;
    const y = r0[1] + v0[1] * t + c2[1] * t * t + c3[1] * t * t * t;
    const z = Math.max(zFoot, r0[2] + v0[2] * t + c2[2] * t * t + c3[2] * t * t * t);
    pts.push(new THREE.Vector3(x, z, -y));
  }
  return pts;
}

async function createViewportRenderer(container) {
  try {
    const renderer = new THREE.WebGLRenderer({ antialias: true, powerPreference: 'high-performance' });
    renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    renderer.shadowMap.enabled = true;
    renderer.shadowMap.type = THREE.PCFSoftShadowMap;
    renderer.toneMapping = THREE.ACESFilmicToneMapping;
    renderer.toneMappingExposure = 1.08;
    container.appendChild(renderer.domElement);
    return { renderer, isWebGL: true };
  } catch {
    const { SVGRenderer } = await import('./renderers/SVGRenderer.js');
    const renderer = new SVGRenderer();
    container.appendChild(renderer.domElement);
    return { renderer, isWebGL: false };
  }
}

async function boot() {
  configureAppSwitcher();

  const el = {
    viewport: document.getElementById('viewport'),
    backendBadge: document.getElementById('backend-badge'),
    backendLabel: document.getElementById('backend-label'),
    streamBadge: document.getElementById('stream-badge'),
    streamLabel: document.getElementById('stream-label'),
    outcomeChip: document.getElementById('outcome-chip'),
    faultBadge: document.getElementById('fault-badge'),
    btnAudio: document.getElementById('btn-audio'),
    btnPlay: document.getElementById('btn-play'),
    btnReset: document.getElementById('btn-reset'),
    btnRollout: document.getElementById('btn-rollout'),
    btnKillEngine: document.getElementById('btn-kill-engine'),
    btnGust: document.getElementById('btn-gust'),
    btnGpsBlackout: document.getElementById('btn-gps-blackout'),
    btnEkfToggle: document.getElementById('btn-ekf-toggle'),
    btnExport: document.getElementById('btn-export'),
    btnImport: document.getElementById('btn-import'),
    fileInput: document.getElementById('file-input'),
    scenarioSelect: document.getElementById('scenario-select'),
    policySelect: document.getElementById('policy-select'),
    planetSelect: document.getElementById('planet-select'),
    padSelect: document.getElementById('pad-select'),
    materialSelect: document.getElementById('material-select'),
    propellantSelect: document.getElementById('propellant-select'),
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
    chkPredicted: document.getElementById('chk-predicted'),
    chkGlideslope: document.getElementById('chk-glideslope'),
    chkEkfEllipsoid: document.getElementById('chk-ekf-ellipsoid'),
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
    hudPolicyTag: document.getElementById('hud-policy-tag'),
    hudFps: document.getElementById('hud-fps'),
    hudAlt: document.getElementById('hud-alt'),
    hudVz: document.getElementById('hud-vz'),
    hudVxy: document.getElementById('hud-vxy'),
    hudTilt: document.getElementById('hud-tilt'),
    hudG: document.getElementById('hud-g'),
    hudEkf: document.getElementById('hud-ekf'),
    matChip: document.getElementById('mat-chip'),
    tGload: document.getElementById('t-gload'),
    barGload: document.getElementById('bar-gload'),
    tStress: document.getElementById('t-stress'),
    barStress: document.getElementById('bar-stress'),
    tMass: document.getElementById('t-mass'),
    tCom: document.getElementById('t-com'),
    tCop: document.getElementById('t-cop'),
    tThrust: document.getElementById('t-thrust'),
    tTemp: document.getElementById('t-temp'),
    tHullTemp: document.getElementById('t-hull-temp'),
    tQ: document.getElementById('t-q'),
    tDist: document.getElementById('t-dist'),
    tBurn: document.getElementById('t-burn'),
    engineLeds: document.getElementById('engine-leds'),
    engineHealthText: document.getElementById('engine-health-text'),
    sloshDot: document.getElementById('slosh-dot'),
    tSlosh: document.getElementById('t-slosh'),
    barLox: document.getElementById('bar-lox'),
    lblLox: document.getElementById('lbl-lox'),
    barRp1: document.getElementById('bar-rp1'),
    lblRp1: document.getElementById('lbl-rp1'),
    lblFuelName: document.getElementById('lbl-fuel-name'),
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

  // Procedural Web Audio engine from @apogee/ui (muted until user enables)
  const audioEngine = createRocketAudio();

  // Three.js Scene & Reusable @apogee/ui 3D Components
  const scene = new THREE.Scene();
  const camera = new THREE.PerspectiveCamera(48, 1, 0.2, 5500);
  camera.position.set(36, 26, 40);

  const { renderer, isWebGL } = await createViewportRenderer(el.viewport);
  const controls = new OrbitControls(camera, renderer.domElement);
  controls.enableDamping = true;
  controls.maxPolarAngle = Math.PI * 0.495;
  controls.target.set(0, 14, 0);

  const env = createLandingComplex(scene);
  if (isWebGL) env.attachPMREM(renderer);
  env.setScaleMode('v2');

  const rocket = createRealisticRocket({ materialPreset: 'al_li_2195' });
  scene.add(rocket.root);

  const particles = createParticleSystem(scene);
  particles.setScaleMode('v2');

  const vectors = createPhysicsVectors(scene);
  vectors.setScaleMode('v2');
  vectors.setOptions({ comCop: true, forces: true, trajectory: true, predictedTrajectory: true, glideSlope: false });

  // Detect live MuJoCo / RL backend server & SSE EventSource streaming
  let serverOnline = false;
  let sessionId = null;
  let sseSource = null;
  let sseActive = false;

  function setStreamBadge(kind, text) {
    if (!el.streamBadge || !el.streamLabel) return;
    el.streamBadge.classList.remove('online', 'sse', 'offline');
    el.streamBadge.classList.add(kind);
    el.streamLabel.textContent = text;
  }

  function stopSseStream() {
    if (sseSource) {
      try { sseSource.close(); } catch { /* ignore */ }
      sseSource = null;
    }
    sseActive = false;
    setStreamBadge(serverOnline ? 'online' : 'offline', serverOnline ? 'HTTP Poll 20Hz' : 'Fallback 60Hz');
  }

  function startSseStream(sid) {
    stopSseStream();
    if (!serverOnline || !sid || mode === 'manual' || mode === 'replay' || typeof EventSource === 'undefined') {
      return;
    }
    try {
      const url = `/api/sim/stream?session_id=${encodeURIComponent(sid)}&hz=20&max_frames=600`;
      const es = new EventSource(url);
      sseSource = es;
      sseActive = true;
      setStreamBadge('sse', 'SSE 20Hz');

      const handleFrame = (ev) => {
        if (!running || es !== sseSource) return;
        try {
          const payload = JSON.parse(ev.data);
          const rawSample = payload.sample ?? payload;
          if (rawSample?.rocket) {
            samples.push(normalizeSample(rawSample));
            if (samples.length > 2400) samples.shift();
          }
          if (payload.done) {
            running = false;
            el.btnPlay.textContent = 'Launch Again';
            stopSseStream();
          }
        } catch { /* ignore malformed chunk */ }
      };

      es.addEventListener('frame', handleFrame);
      es.onmessage = handleFrame;
      es.addEventListener('done', () => {
        running = false;
        el.btnPlay.textContent = 'Launch Again';
        stopSseStream();
      });
      es.onerror = () => {
        // Gracefully fall back to HTTP step polling or standalone 60Hz
        if (sseSource === es) stopSseStream();
      };
    } catch {
      stopSseStream();
    }
  }

  window.addEventListener('beforeunload', stopSseStream);

  try {
    const res = await fetch('/api/health', { signal: AbortSignal.timeout(1200) });
    if (res.ok) {
      const data = await res.json();
      if (data?.ok) {
        serverOnline = true;
        el.backendBadge.classList.remove('offline');
        el.backendBadge.classList.add('online');
        el.backendLabel.textContent = `MuJoCo Server v${data.version ?? '2.0'}`;
        setStreamBadge('online', 'SSE Ready');
      }
    }
  } catch { /* Standalone @apogee/ui 6-DOF engine active */ }

  const liveSim = createLiveSimulation();
  let mode = 'autopilot';
  let cameraPreset = 'chase';
  let timeOfDay = 'day';
  let engineCluster = 1;
  let engineHealth = [1.0];
  let useEkf = false;
  let gpsBlackout = false;
  let customVehicle = null;
  let audioOn = false;
  let running = true;
  let samples = [];
  let replayIdx = 0;
  let steppingServer = false;
  let prevPos = null;
  let prevTime = 0;
  let autoFaultFired = false;

  function toHealthNum(v) {
    return typeof v === 'boolean' ? (v ? 1.0 : 0.0) : Number(v ?? 1.0);
  }

  function renderEngineLeds(healthArr, throttle01) {
    const nums = healthArr.map(toHealthNum);
    const count = nums.length;
    const coords = getClusterLedCoords(count);
    const activeCount = nums.filter((h) => h > 0.1).length;
    el.engineHealthText.textContent = `${activeCount} / ${count} ACTIVE`;
    el.engineLeds.innerHTML = coords
      .map(([cx, cy], i) => {
        const h = nums[i];
        const cls = h <= 0.1 ? 'failed' : (h < 0.85 || throttle01 <= 0.06) ? 'idle' : 'active';
        const label = h <= 0.1 ? 'FAILED' : h < 0.85 ? 'DEGRADED' : 'NOMINAL';
        return `<span class="eng-led ${cls}" style="left:${cx.toFixed(1)}%;top:${cy.toFixed(1)}%" title="Engine #${i + 1}: ${label}"></span>`;
      })
      .join('');
  }

  function applyUrlMissionParams() {
    const qs = new URLSearchParams(window.location.search);
    if (!qs.size) return;
    if (qs.has('planet') && ['earth', 'mars', 'moon'].includes(qs.get('planet'))) {
      el.planetSelect.value = qs.get('planet');
      const g0 = PLANET_PRESETS[el.planetSelect.value]?.g0 ?? 9.81;
      el.slGravity.value = String(g0.toFixed(2));
      el.valGravity.textContent = `${g0.toFixed(2)} m/s²`;
    }
    if (qs.has('padMode') && ['fixed', 'droneship'].includes(qs.get('padMode'))) {
      el.padSelect.value = qs.get('padMode');
    }
    if (qs.has('material') && MATERIAL_SPECS[qs.get('material')]) {
      el.materialSelect.value = qs.get('material');
    }
    if (qs.has('cluster')) {
      const c = Number(qs.get('cluster'));
      if ([1, 3, 9].includes(c)) {
        engineCluster = c;
        document.querySelectorAll('.seg-btn[data-cluster]').forEach((b) => b.classList.toggle('active', Number(b.dataset.cluster) === c));
      }
    }
    if (qs.has('fuel')) {
      el.slFuel.value = String(THREE.MathUtils.clamp(Number(qs.get('fuel')) || 68, 15, 100));
      el.valFuel.textContent = `${el.slFuel.value}%`;
    }
    if (qs.has('alt')) {
      el.slAlt.value = String(THREE.MathUtils.clamp(Number(qs.get('alt')) || 80, 25, 220));
      el.valAlt.textContent = `${el.slAlt.value} m`;
    }
    if (qs.has('x')) {
      el.slOffset.value = String(THREE.MathUtils.clamp(Number(qs.get('x')) || 10, -50, 50));
      el.valOffset.textContent = `${el.slOffset.value} m`;
    }
    if (qs.has('wind')) {
      el.slWind.value = String(THREE.MathUtils.clamp(Number(qs.get('wind')) || 6, 0, 35));
      el.valWind.textContent = `${Number(el.slWind.value).toFixed(1)} m/s`;
    }
    if (qs.has('policy') && ['rl', 'gfold', 'mpc', 'autopilot', 'manual'].includes(qs.get('policy'))) {
      mode = qs.get('policy');
      el.policySelect.value = mode;
    }
    if (qs.has('propellant') && ['kerolox', 'methalox'].includes(qs.get('propellant'))) {
      el.propellantSelect.value = qs.get('propellant');
    }
    if (qs.has('hullLength') || qs.has('hullRadius') || qs.has('legSpan')) {
      customVehicle = {
        hull_length_m: THREE.MathUtils.clamp(Number(qs.get('hullLength')) || 12.0, 6.0, 24.0),
        hull_radius_m: THREE.MathUtils.clamp(Number(qs.get('hullRadius')) || 0.6, 0.3, 1.4),
        wall_thickness_mm: THREE.MathUtils.clamp(Number(qs.get('wallMm')) || 5.5, 2.0, 12.0),
        leg_span_m: THREE.MathUtils.clamp(Number(qs.get('legSpan')) || 2.4, 1.5, 5.0),
        grid_fin_area_m2: THREE.MathUtils.clamp(Number(qs.get('gridFinArea')) || 0.85, 0.3, 2.0),
        expansion_ratio: THREE.MathUtils.clamp(Number(qs.get('expansionRatio')) || 16, 8, 40),
      };
      showToast(`Loaded custom ${customVehicle.hull_length_m}m vehicle from Vehicle Lab`);
      return;
    }
    showToast('Loaded mission design from Mission Planner');
  }

  function applyScenarioPreset(key) {
    const sc = PHASE2_SCENARIOS[key];
    if (!sc) return;
    el.planetSelect.value = sc.planet;
    const g0 = PLANET_PRESETS[sc.planet]?.g0 ?? 9.81;
    el.slGravity.value = String(g0.toFixed(2));
    el.valGravity.textContent = `${g0.toFixed(2)} m/s²`;
    el.padSelect.value = sc.padMode;
    el.materialSelect.value = sc.material;
    el.slFuel.value = String(sc.fuel);
    el.valFuel.textContent = `${sc.fuel}%`;
    el.slAlt.value = String(sc.alt);
    el.valAlt.textContent = `${sc.alt} m`;
    el.slOffset.value = String(sc.offset);
    el.valOffset.textContent = `${sc.offset} m`;
    el.slTilt.value = String(sc.tilt);
    el.valTilt.textContent = `${sc.tilt}°`;
    el.slWind.value = String(sc.wind);
    el.valWind.textContent = `${sc.wind.toFixed(1)} m/s`;
    el.slWindDir.value = String(sc.windDir);
    el.valWindDir.textContent = `${String(sc.windDir).padStart(3, '0')}°`;
    el.slTurb.value = String(sc.turb);
    el.valTurb.textContent = `${sc.turb}%`;

    timeOfDay = sc.timeOfDay;
    document.querySelectorAll('.tod-btn').forEach((b) => b.classList.toggle('active', b.dataset.tod === timeOfDay));

    engineCluster = sc.cluster;
    document.querySelectorAll('.seg-btn[data-cluster]').forEach((b) => b.classList.toggle('active', Number(b.dataset.cluster) === engineCluster));

    mode = sc.policy;
    el.policySelect.value = mode;
    el.manualHud.hidden = mode !== 'manual';
  }

  function snapOrbitCamera(posThree) {
    const alt = Math.max(20, posThree?.y ?? 65);
    const fovRad = THREE.MathUtils.degToRad(camera.fov);
    const dist = Math.max(46, (alt + 24) / (2 * Math.tan(fovRad / 2)));
    controls.target.set((posThree?.x ?? 0) * 0.4, alt * 0.46, (posThree?.z ?? 0) * 0.4);
    camera.position.set(controls.target.x + dist * 0.68, alt * 0.56, controls.target.z + dist * 0.74);
  }

  function snapChaseCamera(posThree) {
    controls.target.copy(posThree).add(new THREE.Vector3(0, -1.2, 0));
    camera.position.copy(posThree).add(new THREE.Vector3(16, 4.5, 19));
  }

  const _nozzlePos = new THREE.Vector3();
  const _exhaustDir = new THREE.Vector3();
  const _windThree = new THREE.Vector3();
  const _velThree = new THREE.Vector3();

  // Manual Keyboard Controls
  const keys = new Set();
  const manualState = { throttle: 0.56 };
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
    const planet = el.planetSelect.value === 'custom' ? 'earth' : el.planetSelect.value;
    const alt = parseFloat(el.slAlt.value);
    const offX = parseFloat(el.slOffset.value);
    return {
      scenario: el.scenarioSelect.value,
      planet,
      pad_mode: el.padSelect.value,
      engine_count: engineCluster,
      engine_cluster: engineCluster,
      gravity_mps2: parseFloat(el.slGravity.value),
      material_preset: el.materialSelect.value,
      propellant_type: el.propellantSelect.value,
      use_ekf: useEkf,
      ...(customVehicle ?? {}),
      propellant_fraction: parseFloat(el.slFuel.value) / 100,
      wind_speed_mps: parseFloat(el.slWind.value),
      wind_dir_deg: parseFloat(el.slWindDir.value),
      turbulence: parseFloat(el.slTurb.value) / 100,
      initial_pos_m: [offX, -offX * 0.35, alt],
      initial_vel_mps: [-offX * 0.2, offX * 0.08, el.scenarioSelect.value === 'reentry_burn' ? -28.0 : -13.5],
      initial_tilt_deg: parseFloat(el.slTilt.value),
      seed: 42,
      policy: mode,
    };
  }

  function normalizeSample(raw) {
    const p = raw.physics ?? {};
    const thr01 = raw.action ? THREE.MathUtils.clamp((raw.action[0] + 1) * 0.5, 0, 1) : 0;
    const matSpec = MATERIAL_SPECS[el.materialSelect.value] ?? MATERIAL_SPECS.al_li_2195;
    const maxThrust = matSpec.max_thrust_n ?? 75000;
    const massKg = p.mass_kg ?? 2600;
    const thrustN = p.thrust_n ?? thr01 * maxThrust;
    const gLoad = p.g_load ?? (thrustN / Math.max(1, massKg * 9.80665));
    const yieldMpa = YIELD_MPA[el.materialSelect.value] ?? 540;
    const stressRatio = p.stress_ratio ?? THREE.MathUtils.clamp((gLoad * 18 + (p.dynamic_pressure_pa ?? 0) * 0.008) / yieldMpa, 0.02, 1.0);
    const hullTempK = p.hull_temp_k ?? (292 + Math.min(950, (p.dynamic_pressure_pa ?? 0) * 0.045));

    return {
      time_s: raw.time_s ?? 0,
      rocket: {
        position_m: raw.rocket?.position_m ?? [0, 0, 20],
        orientation_wxyz: raw.rocket?.orientation_wxyz ?? [1, 0, 0, 0],
      },
      pad: raw.pad ?? (p.pad_pos_m ? { position_m: p.pad_pos_m, orientation_wxyz: p.pad_quat_wxyz ?? [1, 0, 0, 0] } : null),
      action: raw.action ?? null,
      outcome: raw.outcome ?? null,
      physics: {
        mass_kg: massKg,
        propellant_kg: p.propellant_kg ?? 900,
        propellant_fraction: p.propellant_fraction ?? p.fuel_fraction ?? 0.5,
        lox_fraction: p.lox_fraction ?? p.propellant_fraction ?? 0.5,
        fuel_fraction: p.fuel_fraction ?? p.propellant_fraction ?? 0.5,
        com_body_m: p.com_body_m ?? [0, 0, -0.3],
        cop_body_m: p.cop_body_m ?? [0, 0, 1.65],
        slosh_xy_m: p.slosh_xy_m ?? [0, 0],
        engine_health: Array.isArray(p.engine_health) ? p.engine_health.map(toHealthNum) : engineHealth.slice(),
        g_load: gLoad,
        stress_ratio: stressRatio,
        hull_temp_k: hullTempK,
        mach: p.mach ?? 0,
        thrust_n: thrustN,
        thrust_vector_world_n: p.thrust_vector_world_n ?? [0, 0, thrustN],
        gimbal_rad: p.gimbal_rad ?? [(raw.action?.[1] ?? 0) * 0.17, (raw.action?.[2] ?? 0) * 0.17],
        rcs_torque_body_nm: p.rcs_torque_body_nm ?? [0, 0, 0],
        wind_world_mps: p.wind_world_mps ?? [0, 0, 0],
        drag_world_n: p.drag_world_n ?? [0, 0, 0],
        gravity_world_mps2: p.gravity_world_mps2 ?? [0, 0, -parseFloat(el.slGravity.value)],
        dynamic_pressure_pa: p.dynamic_pressure_pa ?? 0,
        air_density_kgm3: p.air_density_kgm3 ?? (PLANET_PRESETS[el.planetSelect.value]?.rho0 ?? 1.225),
        nozzle_temp_k: p.nozzle_temp_k ?? 320 + thr01 * 1800,
        leg_deploy: p.leg_deploy ?? ((raw.rocket?.position_m?.[2] ?? 50) < 28 ? 1 : 0),
        ground_contact_n: p.ground_contact_n ?? 0,
        ekf_pos_m: p.ekf_pos_m ?? null,
        ekf_pos_error_m: p.ekf_pos_error_m ?? 0,
        ekf_vel_error_mps: p.ekf_vel_error_mps ?? 0,
        ekf_sigma_m: p.ekf_sigma_m ?? 0.25,
        gps_healthy: p.gps_healthy ?? true,
        imu_healthy: p.imu_healthy ?? true,
      },
    };
  }

  function applyEnvironmentVisuals() {
    const planet = el.planetSelect.value === 'custom' ? 'earth' : el.planetSelect.value;
    const padMode = el.padSelect.value;
    env.setEnvironmentMode({ planet, padMode, timeOfDay });
    particles.setPlanet(planet);
    particles.setPadMode?.(padMode);
  }

  function updateGlideSlopeOverlay(padPos = null) {
    const h = Math.max(80, parseFloat(el.slAlt.value) * 1.15);
    const radius = h * 0.55;
    vectors.setGlideSlopeCone(el.chkGlideslope.checked, radius, h, { padPos });
  }

  async function resetSimulation() {
    const cfg = readConfig();
    samples = [];
    replayIdx = 0;
    prevPos = null;
    prevTime = 0;
    autoFaultFired = false;
    gpsBlackout = false;
    el.btnGpsBlackout.textContent = 'GPS Blackout';
    el.btnGpsBlackout.classList.remove('active');
    engineHealth = Array.from({ length: engineCluster }, () => 1.0);
    el.faultBadge.textContent = useEkf ? 'EKF LOCK' : 'NOMINAL';
    el.hudPolicyTag.textContent = mode.toUpperCase();

    audioEngine.reset();
    particles.reset();
    vectors.clearTrajectory();

    applyEnvironmentVisuals();
    if (customVehicle) {
      rocket.setVehicleGeometry({
        hullLengthM: customVehicle.hull_length_m,
        hullRadiusM: customVehicle.hull_radius_m,
        legSpanM: customVehicle.leg_span_m,
        engineCluster,
        materialPreset: cfg.material_preset,
        propellantType: cfg.propellant_type,
        gridFinAreaM2: customVehicle.grid_fin_area_m2,
        expansionRatio: customVehicle.expansion_ratio,
      });
    } else {
      rocket.setMaterialPreset(cfg.material_preset);
      rocket.setEngineCluster(engineCluster);
      rocket.setPropellantType(cfg.propellant_type);
    }
    rocket.setEngineHealth(engineHealth);
    particles.setPropellantType(cfg.propellant_type);
    el.lblFuelName.textContent = cfg.propellant_type === 'methalox' ? 'CH4' : 'RP-1';
    el.barRp1.className = 'bar-fill ' + (cfg.propellant_type === 'methalox' ? 'emerald' : 'amber');
    el.matChip.textContent = (MATERIAL_SPECS[cfg.material_preset]?.label ?? cfg.material_preset).toUpperCase();
    manualState.throttle = 0.56;
    updateGlideSlopeOverlay();

    const init = liveSim.reset(cfg);
    samples.push(normalizeSample(init.sample));
    if (!serverOnline && mode !== 'replay') {
      for (let k = 0; k < 2; k++) {
        const stepped = liveSim.step(0.025, mode === 'manual' ? 'autopilot' : mode);
        samples.push(normalizeSample(stepped.sample));
      }
    }
    el.scrubSource.textContent = serverOnline ? 'MuJoCo SSE Live Stream' : '@apogee/ui 6-DOF Engine';
    stopSseStream();

    if (serverOnline && mode !== 'replay') {
      try {
        const res = await fetch('/api/sim/reset', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify(cfg),
        });
        if (res.ok) {
          const data = await res.json();
          sessionId = data.session_id ?? null;
          if (data.sample) samples = [normalizeSample(data.sample)];
          if (sessionId && mode !== 'manual') startSseStream(sessionId);
        }
      } catch {
        sessionId = null;
      }
    } else {
      setStreamBadge('offline', 'Fallback 60Hz');
    }

    running = true;
    el.btnPlay.textContent = 'Pause';
    const latest = samples[samples.length - 1];
    applySampleToScene(latest, 0.016, true);
    updateSparklines();
    const [sx, sy, sz] = latest.rocket.position_m;
    const p0 = new THREE.Vector3(sx, sz, -sy);
    if (cameraPreset === 'chase' || cameraPreset === 'director') snapChaseCamera(p0);
    else if (cameraPreset === 'orbit') snapOrbitCamera(p0);
  }

  async function triggerKillEngine() {
    const faultRes = liveSim.injectFault('engine_out');
    if (faultRes?.ok && Array.isArray(faultRes.engine_health)) {
      engineHealth = faultRes.engine_health.slice();
    } else {
      const idx = engineHealth.findIndex((h) => h > 0.1);
      if (idx >= 0) engineHealth[idx] = engineCluster === 1 ? 0.65 : 0.0;
    }
    rocket.setEngineHealth(engineHealth);
    audioEngine.playEngineFault();

    const failIdx = faultRes?.engineIndex ?? 0;
    el.faultBadge.textContent = engineCluster === 1 ? 'ENG #1 DEGRADED' : `ENG #${failIdx + 1} OUT`;
    showToast(`FAULT INJECTED: Engine #${failIdx + 1} ${engineCluster === 1 ? 'Degraded (65%)' : 'Flameout — Asymmetric TVC Recovery'}`);

    if (serverOnline && sessionId) {
      try {
        await fetch('/api/sim/fault', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ session_id: sessionId, fault: 'engine_out', engine_index: failIdx }),
        });
      } catch { /* client fault already active */ }
    }
  }

  async function triggerGpsBlackout() {
    if (!useEkf) {
      useEkf = true;
      el.btnEkfToggle.textContent = 'EKF Nav: ON';
      el.btnEkfToggle.classList.add('active');
    }
    gpsBlackout = !gpsBlackout;
    const faultKind = gpsBlackout ? 'gps_blackout' : 'restore';
    liveSim.injectFault(faultKind);
    el.btnGpsBlackout.textContent = gpsBlackout ? 'Restore GPS' : 'GPS Blackout';
    el.btnGpsBlackout.classList.toggle('active', gpsBlackout);
    el.faultBadge.textContent = gpsBlackout ? 'GPS BLACKOUT' : 'EKF LOCK';
    showToast(gpsBlackout
      ? 'FAULT INJECTED: GPS Blackout — EKF inertial dead-reckoning (3σ growing)'
      : 'GPS / Optical Beacon Restored — EKF covariance converging');
    if (serverOnline && sessionId) {
      try {
        await fetch('/api/sim/sensor_fault', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ session_id: sessionId, fault: faultKind }),
        });
      } catch { /* client fault already active */ }
    }
  }

  async function triggerCrosswindGust() {
    liveSim.injectFault('wind_gust', { magnitudeMps: 18.0 });
    el.faultBadge.textContent = 'GUST +18 m/s';
    showToast('FAULT INJECTED: +18 m/s Lateral Crosswind Gust Impulse');
    if (serverOnline && sessionId) {
      try {
        await fetch('/api/sim/fault', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ session_id: sessionId, fault: 'gust_impulse', gust_mps: 18.0 }),
        });
      } catch { /* client gust active */ }
    }
  }

  function applySampleToScene(sample, dt, isReset = false) {
    if (!sample) return;
    const [x, y, z] = sample.rocket.position_m;
    const [w, i, j, k] = sample.rocket.orientation_wxyz;

    const posThree = new THREE.Vector3(x, z, -y);
    const quatThree = new THREE.Quaternion(i, k, -j, w).normalize();

    rocket.root.position.copy(posThree);
    rocket.root.quaternion.copy(quatThree);

    const p = sample.physics;
    const maxThrust = MATERIAL_SPECS[el.materialSelect.value]?.max_thrust_n ?? 75000;
    const throttle01 = THREE.MathUtils.clamp((p.thrust_n ?? 0) / maxThrust, 0, 1);

    let vx = 0, vy = 0, vz = 0;
    if (prevPos && sample.time_s > prevTime + 1e-4) {
      const idt = 1 / (sample.time_s - prevTime);
      vx = (x - prevPos[0]) * idt;
      vy = (y - prevPos[1]) * idt;
      vz = (z - prevPos[2]) * idt;
    } else if (!serverOnline && mode !== 'replay') {
      const st = liveSim.getState();
      if (st?.vel) [vx, vy, vz] = st.vel;
    }
    _velThree.set(vx, vz, -vy);
    const speedMag = Math.hypot(vx, vy, vz);
    prevPos = [x, y, z];
    prevTime = sample.time_s;

    const sloshXY = p.slosh_xy_m ?? [0, 0];
    const healthArr = Array.isArray(p.engine_health) && p.engine_health.length === engineCluster
      ? p.engine_health
      : engineHealth;

    rocket.updateActuators({
      gimbalRad: p.gimbal_rad,
      nozzleTempK: p.nozzle_temp_k,
      hullTempK: p.hull_temp_k,
      mach: p.mach,
      dynamicPressurePa: p.dynamic_pressure_pa,
      stressRatio: p.stress_ratio,
      legDeploy: p.leg_deploy,
      loxFraction: p.lox_fraction,
      fuelFraction: p.fuel_fraction,
      sloshXY,
      engineHealth: healthArr,
      rcsTorque: p.rcs_torque_body_nm,
      timeS: sample.time_s,
    });

    const nozzle = rocket.getNozzleWorldTransform(_nozzlePos, _exhaustDir);
    const failedNozzles = rocket.getFailedEngineWorldPositions();
    const ww = p.wind_world_mps ?? [0, 0, 0];
    _windThree.set(ww[0], ww[2], -ww[1]);
    const padZ = sample.pad?.position_m?.[2] ?? 0;

    env.update({
      windThree: _windThree,
      timeS: sample.time_s,
      exhaustPos: nozzle.position,
      throttle: throttle01,
      rocketPos: posThree,
      padPose: sample.pad ?? null,
    });

    particles.step({
      dt,
      timeS: sample.time_s,
      nozzlePos: nozzle.position,
      exhaustDir: nozzle.exhaustDir,
      nozzleExitRadius: nozzle.exitRadius,
      rocketPos: posThree,
      rocketVel: _velThree,
      rocketGroup: rocket.root,
      rcsPods: rocket.rcsPods,
      failedNozzles,
      throttle: throttle01,
      airDensity: p.air_density_kgm3,
      windThree: _windThree,
      rcsTorque: p.rcs_torque_body_nm,
      padY: padZ,
      padMode: el.padSelect.value,
      propellantType: el.propellantSelect.value,
      gravityMag: Math.abs(p.gravity_world_mps2?.[2] ?? 9.81),
      outcome: sample.outcome,
    });

    vectors.update({ rocketGroup: rocket.root, nozzlePos: nozzle.position, physics: p });
    if (useEkf && el.chkEkfEllipsoid.checked && Array.isArray(p.ekf_pos_m)) {
      const estThree = new THREE.Vector3(p.ekf_pos_m[0], p.ekf_pos_m[2], -p.ekf_pos_m[1]);
      vectors.setEkfEstimate(estThree, p.ekf_sigma_m ?? 0.45, true, posThree);
    } else {
      vectors.setEkfEstimate(null, 0, false);
    }
    if (!isReset && mode !== 'replay') {
      vectors.pushTrajectoryPoint(posThree, speedMag);
    }

    if (el.chkGlideslope.checked && sample.pad?.position_m) {
      updateGlideSlopeOverlay(sample.pad.position_m);
    }

    if (el.chkPredicted.checked && !sample.outcome) {
      const predPts = computePredictedCurve([x, y, z], [vx, vy, vz], el.planetSelect.value, padZ);
      vectors.setPredictedTrajectory(predPts, { coordFrame: 'three', color: 0xffb838, visible: true });
    } else {
      vectors.setPredictedTrajectory([], { visible: false });
    }

    // Procedural Web Audio synthesis
    const activeRatio = healthArr.reduce((s, h) => s + h, 0) / Math.max(1, healthArr.length);
    audioEngine.update({
      throttle: throttle01,
      activeEnginesRatio: activeRatio,
      rcsTorque: p.rcs_torque_body_nm,
      windSpeedMps: _windThree.length(),
      airspeedMps: speedMag,
      airDensity: p.air_density_kgm3,
      distanceM: camera.position.distanceTo(posThree),
      legDeploy: p.leg_deploy,
      groundContactN: p.ground_contact_n,
      impactSpeedMps: Math.abs(vz),
      outcome: sample.outcome,
    });

    // Camera Presets including Cinematic Auto-Director
    const agl = Math.max(0, (z - padZ) + VEHICLE_DEFAULTS.foot_z_m);
    if (cameraPreset === 'director') {
      let desiredPos;
      let desiredTarget = posThree;
      if (agl > 55) {
        const ang = sample.time_s * 0.22;
        desiredPos = posThree.clone().add(new THREE.Vector3(Math.cos(ang) * 28, 12, Math.sin(ang) * 28));
      } else if (agl > 16) {
        desiredPos = posThree.clone().add(new THREE.Vector3(17, 4.0, 20));
        desiredTarget = posThree.clone().add(new THREE.Vector3(0, -1.8, 0));
      } else {
        desiredPos = new THREE.Vector3(18, 2.8 + padZ, 19);
        desiredTarget = posThree.clone().add(new THREE.Vector3(0, -1.5, 0));
      }
      camera.position.lerp(desiredPos, 0.08);
      controls.target.lerp(desiredTarget, 0.14);
    } else if (cameraPreset === 'chase') {
      const desired = posThree.clone().add(new THREE.Vector3(16, 4.5, 19));
      camera.position.lerp(desired, 0.1);
      controls.target.lerp(posThree.clone().add(new THREE.Vector3(0, -1.2, 0)), 0.18);
    } else if (cameraPreset === 'pad') {
      camera.position.lerp(new THREE.Vector3(22, 3.2 + padZ, 22), 0.1);
      controls.target.lerp(posThree, 0.18);
    } else if (cameraPreset === 'engine') {
      const desired = nozzle.position.clone().add(new THREE.Vector3(7.2, 1.4, 7.2));
      camera.position.lerp(desired, 0.14);
      controls.target.lerp(nozzle.position, 0.2);
    }

    // Primary Flight Display HUD
    const tiltDeg = quatTiltDeg(sample.rocket.orientation_wxyz);
    el.hudTime.textContent = `T+ ${sample.time_s.toFixed(2).padStart(5, '0')} s`;
    el.hudAlt.textContent = `${agl.toFixed(1)} m`;
    el.hudVz.textContent = `${vz.toFixed(2)} m/s`;
    el.hudVxy.textContent = `${Math.hypot(vx, vy).toFixed(2)} m/s`;
    el.hudTilt.textContent = `${tiltDeg.toFixed(1)}°`;
    el.hudG.textContent = `${p.g_load.toFixed(2)} g`;
    if (useEkf) {
      el.hudEkf.textContent = p.gps_healthy === false
        ? `${(p.ekf_pos_error_m ?? 0).toFixed(2)}m · NO GPS`
        : `${(p.ekf_pos_error_m ?? 0).toFixed(2)}m · 3σ ${((p.ekf_sigma_m ?? 0) * 3).toFixed(1)}`;
    } else {
      el.hudEkf.textContent = 'TRUTH';
    }
    el.hudPhase.textContent = sample.outcome
      ? sample.outcome.replace('_', ' ').toUpperCase()
      : agl < 22 ? 'TERMINAL LANDING BURN' : p.hull_temp_k > 430 ? 'AERO-THERMAL REENTRY' : 'POWERED DESCENT';

    el.outcomeChip.className = 'outcome-chip ' + (sample.outcome === 'landed' ? 'landed' : sample.outcome === 'crashed' ? 'crashed' : 'nominal');
    el.outcomeChip.textContent = sample.outcome ? sample.outcome.toUpperCase() : mode.toUpperCase();

    const thrPct = Math.round(throttle01 * 100);
    el.barThrottle.style.width = `${thrPct}%`;
    el.lblThrottle.textContent = `${thrPct}%`;
    el.lblGimbal.textContent = `${THREE.MathUtils.radToDeg(p.gimbal_rad?.[0] ?? 0).toFixed(1)}° / ${THREE.MathUtils.radToDeg(p.gimbal_rad?.[1] ?? 0).toFixed(1)}°`;

    // Advanced Engineering Telemetry
    el.tGload.textContent = `${p.g_load.toFixed(2)} g`;
    el.barGload.style.width = `${THREE.MathUtils.clamp((p.g_load / 6.0) * 100, 4, 100)}%`;
    el.barGload.className = 'bar-fill ' + (p.g_load > 4.2 ? 'crimson' : p.g_load > 2.6 ? 'amber' : 'cyan');

    const stressPct = THREE.MathUtils.clamp(p.stress_ratio * 100, 0, 100);
    el.tStress.textContent = `${stressPct.toFixed(1)}%`;
    el.barStress.style.width = `${Math.max(3, stressPct)}%`;
    el.barStress.className = 'bar-fill ' + (stressPct > 75 ? 'crimson' : stressPct > 45 ? 'amber' : 'emerald');

    el.tTemp.textContent = `${Math.round(p.nozzle_temp_k ?? 310).toLocaleString()} K`;
    el.tHullTemp.textContent = `${Math.round(p.hull_temp_k ?? 295).toLocaleString()} K`;
    el.tThrust.textContent = `${((p.thrust_n ?? 0) / 1000).toFixed(1)} kN`;
    el.tQ.textContent = `${((p.dynamic_pressure_pa ?? 0) / 1000).toFixed(2)} kPa`;

    renderEngineLeds(healthArr, throttle01);
    const sxMm = Math.round((sloshXY[0] ?? 0) * 1000);
    const syMm = Math.round((sloshXY[1] ?? 0) * 1000);
    el.sloshDot.setAttribute('cx', THREE.MathUtils.clamp((sloshXY[0] ?? 0) * 180, -30, 30).toFixed(1));
    el.sloshDot.setAttribute('cy', THREE.MathUtils.clamp(-(sloshXY[1] ?? 0) * 180, -30, 30).toFixed(1));
    el.tSlosh.textContent = `SLOSH ${sxMm}, ${syMm} mm`;

    el.tMass.textContent = `${Math.round(p.mass_kg).toLocaleString()} kg`;
    const fuelPct = Math.round((p.propellant_fraction ?? 0) * 100);
    el.tCom.textContent = `${(p.com_body_m?.[2] ?? 0).toFixed(2)} m`;
    el.tCop.textContent = `${(p.cop_body_m?.[2] ?? 1.65).toFixed(2)} m`;
    el.tDist.textContent = `${Math.hypot(x, y).toFixed(2)} m`;
    el.tBurn.textContent = `${((p.thrust_n ?? 0) / (290 * 9.80665)).toFixed(1)} kg/s`;

    el.barLox.style.width = `${fuelPct}%`;
    el.lblLox.textContent = `${fuelPct}%`;
    el.barRp1.style.width = `${fuelPct}%`;
    el.lblRp1.textContent = `${fuelPct}%`;

    const total = Math.max(1, samples.length - 1);
    const activeIdx = mode === 'replay' ? replayIdx : samples.length - 1;
    el.scrubber.value = String(Math.round((activeIdx / total) * 1000));
    el.scrubFrame.textContent = `${activeIdx + 1} / ${samples.length} samples`;
  }

  function updateSparklines() {
    const win = samples.slice(-140);
    renderDualSparkline(
      el.sparkAlt,
      win.map((s) => Math.max(0, s.rocket.position_m[2] + VEHICLE_DEFAULTS.foot_z_m)),
      win.map((s) => (s.physics.thrust_n ?? 0) / 1000),
      '#3fdcc5',
      '#ff8a4c',
    );
    renderDualSparkline(
      el.sparkCtrl,
      win.map((s) => s.physics.g_load ?? 1),
      win.map((s) => quatTiltDeg(s.rocket.orientation_wxyz)),
      '#ff8a4c',
      '#3dd68c',
    );
    renderDualSparkline(
      el.sparkMass,
      win.map((s) => (s.physics.mass_kg ?? 0) / 1000),
      win.map((s) => s.physics.com_body_m?.[2] ?? 0),
      '#9e8cff',
      '#3fdcc5',
    );
  }

  // UI Event Bindings
  el.scenarioSelect.addEventListener('change', () => {
    applyScenarioPreset(el.scenarioSelect.value);
    resetSimulation();
  });

  el.policySelect.addEventListener('change', () => {
    mode = el.policySelect.value;
    el.hudPolicyTag.textContent = mode.toUpperCase();
    el.manualHud.hidden = mode !== 'manual';
    if (mode !== 'replay') {
      resetSimulation();
    } else {
      replayIdx = 0;
      running = true;
    }
  });

  document.querySelectorAll('.cam-btn[data-cam]').forEach((btn) => {
    btn.addEventListener('click', () => {
      document.querySelectorAll('.cam-btn').forEach((b) => b.classList.remove('active'));
      btn.classList.add('active');
      cameraPreset = btn.dataset.cam;
      el.camLabel.textContent = btn.textContent.toUpperCase();
      if (cameraPreset === 'orbit') snapOrbitCamera(rocket.root.position);
      else if (cameraPreset === 'chase') snapChaseCamera(rocket.root.position);
    });
  });

  document.querySelectorAll('.tod-btn[data-tod]').forEach((btn) => {
    btn.addEventListener('click', () => {
      document.querySelectorAll('.tod-btn').forEach((b) => b.classList.remove('active'));
      btn.classList.add('active');
      timeOfDay = btn.dataset.tod;
      applyEnvironmentVisuals();
    });
  });

  document.querySelectorAll('.seg-btn[data-cluster]').forEach((btn) => {
    btn.addEventListener('click', () => {
      engineCluster = Number(btn.dataset.cluster);
      document.querySelectorAll('.seg-btn[data-cluster]').forEach((b) => b.classList.toggle('active', b === btn));
      resetSimulation();
    });
  });

  el.btnAudio.addEventListener('click', () => {
    audioOn = audioEngine.toggle();
    el.btnAudio.classList.toggle('active', audioOn);
    el.btnAudio.setAttribute('aria-pressed', String(audioOn));
    el.btnAudio.textContent = audioOn ? 'Audio: ON' : 'Audio: OFF';
  });

  el.btnKillEngine.addEventListener('click', triggerKillEngine);
  el.btnGust.addEventListener('click', triggerCrosswindGust);
  el.btnGpsBlackout.addEventListener('click', triggerGpsBlackout);
  el.btnEkfToggle.addEventListener('click', () => {
    useEkf = !useEkf;
    el.btnEkfToggle.textContent = useEkf ? 'EKF Nav: ON' : 'EKF Nav: OFF';
    el.btnEkfToggle.classList.toggle('active', useEkf);
    resetSimulation();
  });
  el.propellantSelect.addEventListener('change', () => {
    const pType = el.propellantSelect.value;
    rocket.setPropellantType(pType);
    particles.setPropellantType(pType);
    el.lblFuelName.textContent = pType === 'methalox' ? 'CH4' : 'RP-1';
    el.barRp1.className = 'bar-fill ' + (pType === 'methalox' ? 'emerald' : 'amber');
    resetSimulation();
  });

  el.btnPlay.addEventListener('click', () => {
    if (liveSim.getState()?.done && mode !== 'replay') {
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
            loadReplaySamples(rec.samples.map(normalizeSample), 'MuJoCo Full Rollout');
            return;
          }
        }
      } catch { /* fallback below */ }
    }
    const tmp = createLiveSimulation(cfg);
    const out = [normalizeSample(tmp.reset(cfg).sample)];
    for (let i = 0; i < 900; i++) {
      const r = tmp.step(0.05, mode === 'manual' ? 'autopilot' : mode);
      out.push(normalizeSample(r.sample));
      if (r.done) break;
    }
    loadReplaySamples(out, '@apogee/ui 6-DOF Rollout');
  });

  function loadReplaySamples(list, label) {
    samples = list;
    mode = 'replay';
    el.policySelect.value = 'replay';
    el.hudPolicyTag.textContent = 'REPLAY';
    replayIdx = 0;
    running = true;
    el.btnPlay.textContent = 'Pause';
    el.scrubSource.textContent = label;
    vectors.setTrajectoryFromFrames(
      samples.map((s) => ({
        time: s.time_s,
        position: new THREE.Vector3(s.rocket.position_m[0], s.rocket.position_m[2], -s.rocket.position_m[1]),
      })),
    );
    showToast(`${label}: ${samples.length} frames · ${(samples.at(-1)?.outcome ?? 'complete').toUpperCase()}`);
  }

  el.planetSelect.addEventListener('change', () => {
    const p = PLANET_PRESETS[el.planetSelect.value];
    if (p) {
      el.slGravity.value = String(p.g0.toFixed(2));
      el.valGravity.textContent = `${p.g0.toFixed(2)} m/s²`;
    }
    resetSimulation();
  });

  el.padSelect.addEventListener('change', () => resetSimulation());
  el.materialSelect.addEventListener('change', () => resetSimulation());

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
    input.addEventListener('input', () => { output.textContent = fmt(input.value); });
    input.addEventListener('change', () => resetSimulation());
  }

  el.chkGlideslope.addEventListener('change', () => updateGlideSlopeOverlay());
  el.chkCutaway.addEventListener('change', () => rocket.setCutaway(el.chkCutaway.checked));
  el.chkVectors.addEventListener('change', () => vectors.setOptions({ comCop: el.chkVectors.checked, forces: el.chkVectors.checked }));
  el.chkParticles.addEventListener('change', () => particles.setEnabled(el.chkParticles.checked));
  el.chkTrail.addEventListener('change', () => vectors.setOptions({ trajectory: el.chkTrail.checked }));

  el.scrubber.addEventListener('input', () => {
    if (!samples.length) return;
    mode = 'replay';
    el.policySelect.value = 'replay';
    replayIdx = Math.min(samples.length - 1, Math.round((Number(el.scrubber.value) / 1000) * (samples.length - 1)));
    running = false;
    el.btnPlay.textContent = 'Play';
    applySampleToScene(samples[replayIdx], 0.016);
  });

  el.btnExport.addEventListener('click', () => {
    const payload = liveSim.exportRecordingV2();
    if (samples.length) payload.samples = samples;
    const blob = new Blob([JSON.stringify(payload, null, 2)], { type: 'application/json' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `apogee-telemetry-v2-${Date.now()}.json`;
    a.click();
    URL.revokeObjectURL(url);
    showToast(`Exported ${payload.samples.length} samples to Telemetry v2 JSON`);
  });

  el.btnImport.addEventListener('click', () => el.fileInput.click());
  el.fileInput.addEventListener('change', async () => {
    const file = el.fileInput.files?.[0];
    if (!file) return;
    try {
      const data = JSON.parse(await file.text());
      if (!Array.isArray(data.samples) || !data.samples.length) {
        throw new Error('JSON must contain a non-empty samples array');
      }
      loadReplaySamples(data.samples.map(normalizeSample), `Imported: ${file.name}`);
    } catch (err) {
      showToast(`Import failed: ${err.message}`);
    } finally {
      el.fileInput.value = '';
    }
  });

  const resize = () => {
    const w = el.viewport.clientWidth || 800;
    const h = el.viewport.clientHeight || 500;
    camera.aspect = w / h;
    camera.updateProjectionMatrix();
    renderer.setSize(w, h, false);
    particles.setViewportHeight(h);
  };
  new ResizeObserver(resize).observe(el.viewport);
  resize();

  applyUrlMissionParams();
  await resetSimulation();

  let lastTs = performance.now();
  let fpsAccum = 0;
  let fpsFrames = 0;
  let sparkTick = 0;
  let simAccum = 0;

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
          if (data.done) {
            running = false;
            el.btnPlay.textContent = 'Launch Again';
          }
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
    const rawDt = Math.max(0, Math.min(0.05, (now - lastTs) / 1000));
    lastTs = now;
    const speed = parseFloat(el.simSpeed.value) || 1;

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
        let manualAction = null;
        if (mode === 'manual') {
          if (keys.has('ShiftLeft') || keys.has('ShiftRight')) manualState.throttle = Math.min(1, manualState.throttle + rawDt * 0.7);
          if (keys.has('ControlLeft') || keys.has('ControlRight')) manualState.throttle = Math.max(0, manualState.throttle - rawDt * 0.7);
          const pitch = (keys.has('KeyW') ? 1 : 0) - (keys.has('KeyS') ? 1 : 0);
          const yaw = (keys.has('KeyD') ? 1 : 0) - (keys.has('KeyA') ? 1 : 0);
          const roll = (keys.has('KeyE') ? 1 : 0) - (keys.has('KeyQ') ? 1 : 0);
          manualAction = [manualState.throttle * 2 - 1, pitch * 0.75, yaw * 0.75, roll * 0.8];
        }

        const sc = PHASE2_SCENARIOS[el.scenarioSelect.value];
        const latestBefore = samples[samples.length - 1];
        if (sc?.autoEngineOutS && !autoFaultFired && (latestBefore?.time_s ?? 0) >= sc.autoEngineOutS) {
          autoFaultFired = true;
          triggerKillEngine();
        }

        if (serverOnline && sessionId) {
          if (!sseActive) stepServerIfReady(manualAction);
          applySampleToScene(samples[samples.length - 1], rawDt);
        } else if (!liveSim.getState()?.done) {
          simAccum += rawDt * speed;
          const fixedDt = 0.025;
          let latest = samples[samples.length - 1];
          while (simAccum >= fixedDt && !liveSim.getState()?.done) {
            simAccum -= fixedDt;
            const res = liveSim.step(fixedDt, mode, manualAction);
            latest = normalizeSample(res.sample);
            samples.push(latest);
            if (samples.length > 2400) samples.shift();
          }
          applySampleToScene(latest, rawDt);
          if (liveSim.getState()?.done) {
            running = false;
            el.btnPlay.textContent = 'Launch Again';
            showToast(`Flight terminated: ${(liveSim.getState().outcome ?? 'done').toUpperCase()}`);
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
