import {
  ACESFilmicToneMapping,
  PCFSoftShadowMap,
  PerspectiveCamera,
  Quaternion,
  Scene,
  SRGBColorSpace,
  Vector3,
  WebGLRenderer
} from 'three';
import { OrbitControls } from './OrbitControls.js';
import {
  createLandingComplex,
  createLiveSimulation,
  createParticleSystem,
  createPhysicsVectors,
  createRealisticRocket,
  formatNum,
  getZooBenchmarkFallback,
  renderNeuralNetworkGraph,
  renderSaliencyHeatmap,
  renderStressFrontierChart,
  simulatePolicyXRay
} from '@apogee/ui';

function simPosToThree(p, out = new Vector3()) {
  return out.set(p[0] || 0, p[2] || 0, -(p[1] || 0));
}

function simQuatToThree(q, out = new Quaternion()) {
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
  btnGustTop: $('btn-gust-top'),
  btnResetTop: $('btn-reset-top'),
  btnPlay: $('btn-play'),
  btnReset: $('btn-reset'),
  btnGust: $('btn-gust'),
  selPlanet: $('sel-planet'),
  slWind: $('sl-wind'), outWind: $('out-wind'),
  slTilt: $('sl-tilt'), outTilt: $('out-tilt'),
  slAlt: $('sl-alt'), outAlt: $('out-alt'),
  outcomeChip: $('outcome-chip'),
  xraySrcChip: $('xray-src-chip'),
  hudPolicyTitle: $('hud-policy-title'),
  hudTime: $('hud-time'),
  hudDominant: $('hud-dominant'),
  hudAlt: $('hud-alt'),
  hudVz: $('hud-vz'),
  hudTilt: $('hud-tilt'),
  hudWind: $('hud-wind'),
  barA0: $('bar-a0'), valA0: $('val-a0'),
  barA1: $('bar-a1'), valA1: $('val-a1'),
  barA2: $('bar-a2'), valA2: $('val-a2'),
  barA3: $('bar-a3'), valA3: $('val-a3'),
  topSensors: $('top-sensors'),
  zooSourceTag: $('zoo-source-tag'),
  zooTbody: $('zoo-tbody'),
  statPpo: $('stat-ppo'),
  statSac: $('stat-sac'),
  statTd3: $('stat-td3'),
  svgMlp: $('svg-mlp'),
  svgSaliency: $('svg-saliency'),
  svgFrontier: $('svg-frontier'),
  saliencyPeakChip: $('saliency-peak-chip')
};

// ============================================================================
// THREE.JS WEBGL2 SCENE
// ============================================================================
const scene = new Scene();
const camera = new PerspectiveCamera(46, 16 / 9, 0.25, 1800);
camera.position.set(20, 26, 26);

const renderer = new WebGLRenderer({ antialias: true, powerPreference: 'high-performance' });
renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
renderer.shadowMap.enabled = true;
renderer.shadowMap.type = PCFSoftShadowMap;
renderer.toneMapping = ACESFilmicToneMapping;
renderer.toneMappingExposure = 1.06;
renderer.outputColorSpace = SRGBColorSpace;
ui.viewport.appendChild(renderer.domElement);

const controls = new OrbitControls(camera, renderer.domElement);
controls.enableDamping = true;
controls.dampingFactor = 0.08;
controls.maxPolarAngle = Math.PI * 0.495;
controls.target.set(0, 22, 0);

const env = createLandingComplex(scene);
env.setEnvironmentMode({ planet: 'earth', padMode: 'fixed', timeOfDay: 'day' });
setTimeout(() => { try { env.attachPMREM(renderer); } catch { /* software fallback */ } }, 150);

const rocket = createRealisticRocket({ material_preset: 'al_li_2195', engine_count: 3 });
rocket.setPropellantType('methalox');
scene.add(rocket.root);

const particles = createParticleSystem(scene);
particles.setPropellantType('methalox');
const vectors = createPhysicsVectors(scene);

// ============================================================================
// STATE & ZOO BENCHMARK LOADING
// ============================================================================
const state = {
  policy: 'rl_ppo',
  sweep: 'wind',
  playing: true,
  serverOnline: false,
  zooData: getZooBenchmarkFallback(),
  sim: null,
  lastSample: null,
  lastInspectAt: 0,
  inspectInFlight: false,
  lastXray: null
};

const POLICY_TITLES = {
  rl_ppo: 'PPO · DIRECT MLP',
  rl_sac: 'SAC · SOFT ACTOR-CRITIC',
  rl_td3: 'TD3 · TWIN DELAYED DDPG'
};

function buildObs22(sample) {
  if (!sample) return new Array(22).fill(0);
  const pos = sample.rocket?.position_m ?? [0, 0, 50];
  const vel = sample.rocket?.linear_velocity_mps ?? [0, 0, -5];
  const quat = sample.rocket?.orientation_wxyz ?? [1, 0, 0, 0];
  const ang = sample.rocket?.angular_velocity_radps ?? [0, 0, 0];
  const phys = sample.physics ?? {};
  const wind = phys.wind_mps ?? [Number(ui.slWind.value), 0, 0];
  const act = sample.action ?? [0, 0, 0, 0];
  const agl = Math.max(0, (pos[2] || 0) - 7.2);
  return [
    pos[0] || 0, pos[1] || 0, pos[2] || 0,
    vel[0] || 0, vel[1] || 0, vel[2] || 0,
    quat[0] || 1, quat[1] || 0, quat[2] || 0, quat[3] || 0,
    ang[0] || 0, ang[1] || 0, ang[2] || 0,
    phys.propellant_fraction ?? 0.5,
    phys.com_body_m?.[2] ?? -0.3,
    wind[0] || 0, wind[1] || 0, wind[2] || 0,
    (act[1] || 0) * 0.2, (act[2] || 0) * 0.2,
    (phys.dynamic_pressure_pa ?? 0) / 1000,
    agl
  ];
}

function resetFlight() {
  const planet = ui.selPlanet.value;
  const wind = Number(ui.slWind.value);
  const tilt = Number(ui.slTilt.value);
  const alt = Number(ui.slAlt.value);

  env.setEnvironmentMode({ planet, padMode: 'fixed', timeOfDay: planet === 'moon' ? 'night' : 'day' });
  particles.reset();
  vectors.clearTrajectory();

  state.sim = createLiveSimulation({
    planet,
    policy: state.policy,
    wind_speed_mps: wind,
    wind_direction_deg: 35,
    turbulence: 0.25,
    initial_altitude_m: alt,
    initial_offset_x_m: 12,
    initial_offset_y_m: -6,
    initial_tilt_deg: tilt,
    propellant_type: 'methalox',
    engine_count: 3,
    seed: 42
  });

  const step0 = state.sim.step(0.02, state.policy);
  state.lastSample = step0.sample;
  ui.hudPolicyTitle.textContent = POLICY_TITLES[state.policy] ?? state.policy.toUpperCase();
  renderXRay(simulatePolicyXRay(state.policy, buildObs22(state.lastSample)));

  // Snap camera immediately onto booster on first frame
  const p0 = state.lastSample?.rocket?.position_m ?? [12, -6, 78];
  const p0Three = simPosToThree(p0);
  rocket.root.position.copy(p0Three);
  controls.target.set(p0Three.x * 0.5, Math.max(10, p0Three.y * 0.72), p0Three.z * 0.5);
  camera.position.set(p0Three.x + 22, Math.max(16, p0Three.y + 8), p0Three.z + 26);
  controls.update();
}

function renderZooTable() {
  const policies = state.zooData?.policies ?? {};
  const rows = [];
  const pct = v => (Number.isFinite(v) ? `${(v <= 1.01 ? v * 100 : v).toFixed(0)}%` : '—');
  for (const [key, p] of Object.entries(policies)) {
    const isAct = key === state.policy;
    const sizeStr = p.size_kb ? `${p.size_kb} KB` : 'Analytic';
    rows.push(`
      <tr class="${isAct ? 'active-row' : ''}">
        <td>${p.label || key.toUpperCase()}</td>
        <td>${sizeStr}</td>
        <td class="hi">${pct(p.windy_rate)}</td>
        <td>${pct(p.hard_windy_rate)}</td>
        <td>${pct(p.ekf_noisy_rate)}</td>
        <td>${pct(p.droneship_rate)}</td>
        <td>${formatNum(p.mean_err_m, 2)} m</td>
      </tr>
    `);
  }
  ui.zooTbody.innerHTML = rows.join('');

  if (policies.rl_ppo) ui.statPpo.textContent = pct(policies.rl_ppo.windy_rate);
  if (policies.rl_sac) ui.statSac.textContent = pct(policies.rl_sac.windy_rate);
  if (policies.rl_td3) ui.statTd3.textContent = pct(policies.rl_td3.windy_rate);
}

function renderFrontier() {
  const sweeps = state.zooData?.ood_sweeps ?? getZooBenchmarkFallback().ood_sweeps;
  const active = sweeps[state.sweep] ?? sweeps.wind;
  const titles = { wind: 'Crosswind OOD', tilt: 'Initial Tilt OOD', gravity: 'Planet Transfer' };
  renderStressFrontierChart(ui.svgFrontier, active.curves, {
    xLabels: active.x_labels,
    xTitle: titles[state.sweep] ?? 'OOD',
    yTitle: 'Landing Rate'
  });
}

function renderXRay(xray) {
  if (!xray) return;
  state.lastXray = xray;

  renderNeuralNetworkGraph(ui.svgMlp, xray.activations, xray.saliency);
  renderSaliencyHeatmap(ui.svgSaliency, xray.jacobian, xray.obs_labels, {
    actionLabels: ['Throttle', 'Gimbal P', 'Gimbal Y', 'RCS Roll'],
    groupAttribution: xray.saliency?.group_attribution
  });

  // Update action bars
  const out = xray.activations?.output ?? [0, 0, 0, 0];
  const barEls = [ui.barA0, ui.barA1, ui.barA2, ui.barA3];
  const valEls = [ui.valA0, ui.valA1, ui.valA2, ui.valA3];
  for (let i = 0; i < 4; i++) {
    const v = Number(out[i]) || 0;
    barEls[i].style.width = `${Math.max(4, Math.min(100, (v + 1) * 50)).toFixed(1)}%`;
    valEls[i].textContent = v.toFixed(2);
  }

  // Dominant physical channel
  const groups = xray.saliency?.group_pct ?? {};
  let bestKey = 'velocity';
  let bestVal = -1;
  for (const [k, v] of Object.entries(groups)) {
    if (v > bestVal) {
      bestVal = v;
      bestKey = k;
    }
  }
  ui.hudDominant.textContent = `FOCUS: ${bestKey.replace('_', ' ').toUpperCase()} (${bestVal.toFixed(0)}%)`;

  // Top 4 individual salient sensors
  const imp = xray.saliency?.channel_importance ?? [];
  const labels = xray.obs_labels ?? [];
  const ranked = imp
    .map((val, idx) => ({ label: labels[idx] ?? `s${idx}`, val }))
    .sort((a, b) => b.val - a.val)
    .slice(0, 4);
  ui.topSensors.innerHTML = ranked
    .map(r => `<div class="sensor-pill"><span>${r.label}</span><b>${r.val.toFixed(3)}</b></div>`)
    .join('');

  ui.saliencyPeakChip.textContent = xray.source === 'pytorch_autograd' ? 'PYTORCH AUTOGRAD' : 'ANALYTICAL ∂a/∂s';
}

async function detectServerAndZoo() {
  try {
    const resp = await fetch('/api/health', { signal: AbortSignal.timeout(1200) });
    if (resp.ok) {
      state.serverOnline = true;
      ui.backendBadge.className = 'status-pill online';
      ui.backendLabel.textContent = 'PyTorch Autograd API';
      try {
        const zResp = await fetch('/api/zoo/benchmark', { signal: AbortSignal.timeout(2000) });
        if (zResp.ok) {
          const zJson = await zResp.json();
          if (zJson && (zJson.policies || zJson.ood_sweeps)) {
            state.zooData = {
              ...getZooBenchmarkFallback(),
              ...zJson,
              ood_sweeps: zJson.ood_sweeps ?? getZooBenchmarkFallback().ood_sweeps
            };
            ui.zooSourceTag.textContent = 'Live Measured Zoo Benchmark';
            renderZooTable();
            renderFrontier();
          }
        }
      } catch {
        // Keep fallback zoo benchmark
      }
    }
  } catch {
    state.serverOnline = false;
    ui.backendBadge.className = 'status-pill offline';
    ui.backendLabel.textContent = 'Analytical X-Ray';
  }
}

async function queryXRay(obs) {
  if (!state.serverOnline || state.inspectInFlight) {
    renderXRay(simulatePolicyXRay(state.policy, obs));
    return;
  }
  state.inspectInFlight = true;
  try {
    const resp = await fetch('/api/xray/inspect', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ policy: state.policy, obs }),
      signal: AbortSignal.timeout(1200)
    });
    if (resp.ok) {
      const data = await resp.json();
      if (data?.activations && data?.jacobian) {
        renderXRay({ ...data, source: 'pytorch_autograd' });
        state.inspectInFlight = false;
        return;
      }
    }
  } catch {
    // fallback below
  }
  state.inspectInFlight = false;
  renderXRay(simulatePolicyXRay(state.policy, obs));
}

// ============================================================================
// UI EVENT LISTENERS
// ============================================================================
document.querySelectorAll('.zoo-card').forEach(card => {
  card.addEventListener('click', () => {
    state.policy = card.dataset.policy;
    document.querySelectorAll('.zoo-card').forEach(c => c.classList.toggle('active', c === card));
    renderZooTable();
    resetFlight();
  });
});

document.querySelectorAll('.sweep-tab').forEach(tab => {
  tab.addEventListener('click', () => {
    state.sweep = tab.dataset.sweep;
    document.querySelectorAll('.sweep-tab').forEach(t => t.classList.toggle('active', t === tab));
    renderFrontier();
  });
});

ui.btnPlay.addEventListener('click', () => {
  state.playing = !state.playing;
  ui.btnPlay.textContent = state.playing ? 'Pause' : 'Play';
});

const doReset = () => resetFlight();
ui.btnReset.addEventListener('click', doReset);
ui.btnResetTop.addEventListener('click', doReset);

const doGust = () => {
  state.sim?.injectFault?.('crosswind_gust', { speed_mps: 18 });
};
ui.btnGust.addEventListener('click', doGust);
ui.btnGustTop.addEventListener('click', doGust);

ui.selPlanet.addEventListener('change', resetFlight);
ui.slWind.addEventListener('input', () => { ui.outWind.textContent = `${Number(ui.slWind.value).toFixed(1)} m/s`; });
ui.slWind.addEventListener('change', resetFlight);
ui.slTilt.addEventListener('input', () => { ui.outTilt.textContent = `${ui.slTilt.value}°`; });
ui.slTilt.addEventListener('change', resetFlight);
ui.slAlt.addEventListener('input', () => { ui.outAlt.textContent = `${ui.slAlt.value} m`; });
ui.slAlt.addEventListener('change', resetFlight);

// ============================================================================
// RENDER LOOP
// ============================================================================
function onResize() {
  const w = Math.max(1, ui.viewport.clientWidth);
  const h = Math.max(1, ui.viewport.clientHeight);
  camera.aspect = w / h;
  camera.updateProjectionMatrix();
  renderer.setSize(w, h, false);
  particles.setViewportHeight(h);
}
window.addEventListener('resize', onResize);
onResize();

const tmpPos = new Vector3();
const tmpQuat = new Quaternion();
const tmpWind = new Vector3();
let lastNow = performance.now();
let simAccum = 0;

function animate(now) {
  requestAnimationFrame(animate);
  const dt = Math.min(0.05, Math.max(0.001, (now - lastNow) / 1000));
  lastNow = now;

  if (state.playing && state.sim) {
    simAccum += dt;
    while (simAccum >= 0.04) {
      simAccum -= 0.04;
      const stepRes = state.sim.step(0.04, state.policy);
      state.lastSample = stepRes.sample;
      if (stepRes.done) {
        // Auto-restart after brief pause so live X-Ray stays alive
        setTimeout(() => { if (state.playing) resetFlight(); }, 1800);
        state.sim = null;
        break;
      }
    }
  }

  const s = state.lastSample;
  if (s) {
    simPosToThree(s.rocket.position_m, tmpPos);
    simQuatToThree(s.rocket.orientation_wxyz, tmpQuat);
    rocket.root.position.copy(tmpPos);
    rocket.root.quaternion.copy(tmpQuat);

    const act = s.action ?? [-1, 0, 0, 0];
    const throttle = Math.max(0, Math.min(1, (act[0] + 1) * 0.5));
    const phys = s.physics ?? {};
    const alt = Math.max(0, s.rocket.position_m[2] - 7.2);
    const windArr = phys.wind_mps ?? [Number(ui.slWind.value), 0, 0];
    tmpWind.set(windArr[0] || 0, 0, -(windArr[1] || 0));

    rocket.updateActuators({
      gimbalRad: [(act[1] || 0) * 0.2, (act[2] || 0) * 0.2],
      nozzleTempK: phys.nozzle_temp_k ?? (320 + throttle * 1400),
      legDeploy: alt < 24 ? Math.max(0, Math.min(1, 1 - alt / 24)) : 0,
      timeS: s.time_s || 0
    });

    const noz = rocket.getNozzleWorldTransform();
    particles.step({
      dt,
      timeS: s.time_s || 0,
      throttle,
      nozzlePos: noz.position,
      exhaustDir: noz.exhaustDir,
      nozzleExitRadius: noz.exitRadius * 1.1,
      rocketPos: tmpPos,
      rocketVel: new Vector3(
        s.rocket.linear_velocity_mps?.[0] || 0,
        s.rocket.linear_velocity_mps?.[2] || 0,
        -(s.rocket.linear_velocity_mps?.[1] || 0)
      ),
      windThree: tmpWind,
      padY: 0,
      propellantType: 'methalox',
      pressureRatio: ui.selPlanet.value === 'moon' ? 0.02 : ui.selPlanet.value === 'mars' ? 0.08 : 1.0
    });

    // Update HUD readouts
    const vz = s.rocket.linear_velocity_mps?.[2] ?? 0;
    const upVec = new Vector3(0, 1, 0).applyQuaternion(tmpQuat);
    const tiltDeg = Math.acos(Math.max(-1, Math.min(1, upVec.y))) * (180 / Math.PI);
    ui.hudTime.textContent = `T+ ${(s.time_s || 0).toFixed(2).padStart(5, '0')} s`;
    ui.hudAlt.textContent = `${formatNum(alt, 1)} m`;
    ui.hudVz.textContent = `${formatNum(vz, 1)} m/s`;
    ui.hudTilt.textContent = `${formatNum(tiltDeg, 1)}°`;
    ui.hudWind.textContent = `${formatNum(Math.hypot(windArr[0] || 0, windArr[1] || 0), 1)} m/s`;
    ui.outcomeChip.textContent = (s.outcome || 'in_flight').replace('_', ' ').toUpperCase();
    ui.outcomeChip.className = s.outcome === 'landed' ? 'chip ok' : 'chip cyan';

    // Smooth camera tracking
    controls.target.lerp(new Vector3(tmpPos.x * 0.5, Math.max(8, tmpPos.y * 0.72), tmpPos.z * 0.5), 0.07);
    camera.position.lerp(new Vector3(tmpPos.x + 20, Math.max(14, tmpPos.y + 8), tmpPos.z + 24), 0.05);

    // Refresh Neural Policy X-Ray at ~10 Hz
    if (now - state.lastInspectAt > 100) {
      state.lastInspectAt = now;
      queryXRay(buildObs22(s));
    }
  }

  env.update({ windThree: tmpWind, timeS: now * 0.001, rocketPos: tmpPos });
  controls.update();
  renderer.render(scene, camera);
}

renderZooTable();
renderFrontier();
resetFlight();
detectServerAndZoo();
requestAnimationFrame(animate);
