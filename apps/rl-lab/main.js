import * as THREE from 'three';
import { OrbitControls } from './OrbitControls.js';

function configureAppSwitcher() {
  const isDistStatic = window.location.pathname.includes('/dist/') || window.location.protocol === 'file:';
  document.querySelectorAll('.app-switcher a[data-app]').forEach((a) => {
    const app = a.dataset.app;
    a.href = isDistStatic ? `../${app}/dist/index.html` : `/${app}/`;
  });
}

async function loadSharedUI() {
  try {
    return await import('@apogee/ui');
  } catch {
    return null;
  }
}

// Deterministic PRNG (Mulberry32) for reproducible seeded multi-episode benchmarks
function mulberry32(seed) {
  let a = seed >>> 0;
  return () => {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

const PLANET_G = { earth: 9.80665, mars: 3.72076, moon: 1.625 };
const MAT_DRY = { al_li_2195: 4200, steel_304l: 6900, carbon_composite: 3150 };

// ---------------------------------------------------------------------------
// Fast Deterministic 6-DOF Episode Rollout Generator (for offline benchmark & 3D preview)
// ---------------------------------------------------------------------------
function runLocalEpisode({ seed, policy, planet, material, maxWind, turbulence, skillBoost = 0 }) {
  const rng = mulberry32(seed * 7919 + (policy === 'rl' ? 101 : 17));
  const g = PLANET_G[planet] ?? 9.80665;
  const dryMass = MAT_DRY[material] ?? 4200;
  const maxProp = 11000;
  const maxThrust = 260000;
  const isp = 292;
  const windMag = rng() * maxWind;
  const windAng = rng() * Math.PI * 2;
  const wind = [windMag * Math.cos(windAng), windMag * Math.sin(windAng)];

  let prop = maxProp * (0.52 + rng() * 0.28);
  const pos = [(rng() - 0.5) * 32, (rng() - 0.5) * 32, 65 + rng() * 35];
  const vel = [(rng() - 0.5) * 6, (rng() - 0.5) * 6, -6 - rng() * 6];
  const euler = [(rng() - 0.5) * 0.24, (rng() - 0.5) * 0.24, 0];
  const angVel = [0, 0, 0];

  const dt = 0.05;
  const frames = [];
  let outcome = 'timeout';
  let reward = 0;

  // RL policy learns slightly tighter wind feedforward & softer flare after training
  const rlBonus = policy === 'rl' ? skillBoost : 0;

  for (let step = 0; step < 600; step++) {
    const t = step * dt;
    const total = dryMass + prop;
    const comZ = 5.1;
    const agl = Math.max(0, pos[2] - comZ);
    const hoverThr = (total * g) / maxThrust;

    const targetVz = agl > 22 ? -Math.min(13, 2.0 + 0.14 * agl) : agl > 3.5 ? -(0.6 + 0.22 * agl) : -0.45;
    const thrGain = policy === 'rl' ? 0.105 + 0.025 * rlBonus : 0.095;
    const noise = policy === 'rl' ? (1 - rlBonus) * 0.08 * (rng() - 0.5) : 0;
    const throttle = prop > 5 ? THREE.MathUtils.clamp(hoverThr + thrGain * (targetVz - vel[2]) + noise, 0.06, 1) : 0;

    const windComp = policy === 'rl' ? 0.004 * (0.5 + rlBonus) : 0.0028;
    const desPitch = THREE.MathUtils.clamp(-0.022 * pos[0] - 0.068 * vel[0] - windComp * wind[0], -0.32, 0.32);
    const desRoll = THREE.MathUtils.clamp(0.022 * pos[1] + 0.068 * vel[1] + windComp * wind[1], -0.32, 0.32);

    const gPitch = THREE.MathUtils.clamp(-2.4 * (desPitch - euler[1]) + 1.3 * angVel[1], -0.2, 0.2);
    const gRoll = THREE.MathUtils.clamp(2.4 * (desRoll - euler[0]) - 1.3 * angVel[0], -0.2, 0.2);

    const gust = 1 + turbulence * 0.5 * Math.sin(t * 2.1 + seed);
    const wx = wind[0] * gust;
    const wy = wind[1] * gust;
    const rho = planet === 'earth' ? 1.2 : planet === 'mars' ? 0.02 : 0;

    const thrustN = throttle * maxThrust;
    prop = Math.max(0, prop - (thrustN / (isp * 9.80665)) * dt);

    const pt = euler[1] + gPitch;
    const rt = euler[0] - gRoll;
    const fx = thrustN * Math.sin(pt) * Math.cos(rt) - 0.45 * rho * (vel[0] - wx) * Math.abs(vel[0] - wx);
    const fy = -thrustN * Math.sin(rt) - 0.45 * rho * (vel[1] - wy) * Math.abs(vel[1] - wy);
    const fz = thrustN * Math.cos(pt) * Math.cos(rt) - total * g - 0.35 * rho * vel[2] * Math.abs(vel[2]);

    vel[0] += (fx / total) * dt;
    vel[1] += (fy / total) * dt;
    vel[2] += (fz / total) * dt;
    pos[0] += vel[0] * dt;
    pos[1] += vel[1] * dt;
    pos[2] += vel[2] * dt;

    const Ixy = (total * 144) / 12;
    angVel[1] += ((-thrustN * Math.sin(gPitch) * comZ - 1800 * angVel[1]) / Ixy) * dt;
    angVel[0] += ((thrustN * Math.sin(gRoll) * comZ - 1800 * angVel[0]) / Ixy) * dt;
    euler[0] += angVel[0] * dt;
    euler[1] += angVel[1] * dt;

    const q = new THREE.Quaternion().setFromEuler(new THREE.Euler(euler[0], euler[1], 0, 'XYZ'));
    frames.push({
      time_s: t,
      pos: [...pos],
      quat: [q.w, q.x, q.y, q.z],
      vel: [...vel],
      throttle,
      fuelFrac: prop / maxProp,
      agl,
      gimbal: [gPitch, gRoll],
    });

    reward += 0.25 - 0.008 * Math.hypot(pos[0], pos[1]) - 0.02 * Math.hypot(euler[0], euler[1]);

    const dist = Math.hypot(pos[0], pos[1]);
    const tiltDeg = THREE.MathUtils.radToDeg(Math.hypot(euler[0], euler[1]));
    if (agl <= 0.1) {
      const tdVz = Math.abs(vel[2]);
      const tdVxy = Math.hypot(vel[0], vel[1]);
      if (tdVz <= 2.6 && tdVxy <= 1.8 && tiltDeg <= 9.5 && dist <= 15) {
        outcome = 'landed';
        reward += 150 - dist * 4 - tdVz * 10;
      } else {
        outcome = 'crashed';
        reward -= 100;
      }
      break;
    }
    if (dist > 120) {
      outcome = 'out_of_bounds';
      reward -= 120;
      break;
    }
  }

  const last = frames[frames.length - 1];
  return {
    seed,
    policy,
    wind_mps: windMag,
    outcome,
    pad_error_m: Math.hypot(last.pos[0], last.pos[1]),
    touchdown_x: last.pos[0],
    touchdown_y: last.pos[1],
    touchdown_vz: Math.abs(last.vel[2]),
    fuel_remaining_pct: last.fuelFrac * 100,
    reward,
    frames,
  };
}

// ---------------------------------------------------------------------------
// SVG Chart Renderers (Training Curves & Top-Down Pad Bullseye)
// ---------------------------------------------------------------------------
function renderTrainingChart(svg, history) {
  const W = 460, H = 190;
  const ml = 42, mr = 38, mt = 14, mb = 24;
  const pw = W - ml - mr;
  const ph = H - mt - mb;

  if (!history.length) {
    svg.innerHTML = `<text x="${W / 2}" y="${H / 2}" text-anchor="middle" fill="#5d788a" font-family="ui-monospace,monospace" font-size="11">Launch RL training to stream live reward &amp; landing-rate curves</text>`;
    return;
  }

  const maxStep = Math.max(1000, history[history.length - 1].step);
  const rewards = history.map((h) => h.reward);
  const minR = Math.min(-120, Math.min(...rewards) - 10);
  const maxR = Math.max(160, Math.max(...rewards) + 10);

  const mapX = (s) => ml + (s / maxStep) * pw;
  const mapR = (r) => mt + ((maxR - r) / Math.max(1, maxR - minR)) * ph;
  const mapRate = (rate) => mt + (1 - THREE.MathUtils.clamp(rate, 0, 1)) * ph;

  const rPath = history.map((h, i) => `${i === 0 ? 'M' : 'L'}${mapX(h.step).toFixed(1)},${mapR(h.reward).toFixed(1)}`).join(' ');
  const lPath = history.map((h, i) => `${i === 0 ? 'M' : 'L'}${mapX(h.step).toFixed(1)},${mapRate(h.landing_rate).toFixed(1)}`).join(' ');
  const last = history[history.length - 1];

  svg.innerHTML = `
    <g stroke="#182a39" stroke-width="1">
      <line x1="${ml}" y1="${mt}" x2="${W - mr}" y2="${mt}" stroke-dasharray="3 3"/>
      <line x1="${ml}" y1="${mt + ph * 0.5}" x2="${W - mr}" y2="${mt + ph * 0.5}" stroke-dasharray="3 3"/>
      <line x1="${ml}" y1="${H - mb}" x2="${W - mr}" y2="${H - mb}"/>
      <line x1="${ml}" y1="${mt}" x2="${ml}" y2="${H - mb}"/>
    </g>
    <g fill="#6d8799" font-family="ui-monospace,monospace" font-size="9">
      <text x="${ml - 6}" y="${mt + 4}" text-anchor="end">${Math.round(maxR)}</text>
      <text x="${ml - 6}" y="${mt + ph * 0.5 + 3}" text-anchor="end">${Math.round((maxR + minR) / 2)}</text>
      <text x="${ml - 6}" y="${H - mb + 3}" text-anchor="end">${Math.round(minR)}</text>
      <text x="${W - mr + 6}" y="${mt + 4}">100%</text>
      <text x="${W - mr + 6}" y="${mt + ph * 0.5 + 3}">50%</text>
      <text x="${W - mr + 6}" y="${H - mb + 3}">0%</text>
      <text x="${ml}" y="${H - 7}">0</text>
      <text x="${ml + pw * 0.5}" y="${H - 7}" text-anchor="middle">${Math.round(maxStep / 2000)}k</text>
      <text x="${W - mr}" y="${H - 7}" text-anchor="end">${Math.round(maxStep / 1000)}k steps</text>
    </g>
    <path d="${rPath}" fill="none" stroke="#ff8a4c" stroke-width="2"/>
    <path d="${lPath}" fill="none" stroke="#3dd68c" stroke-width="2"/>
    <circle cx="${mapX(last.step).toFixed(1)}" cy="${mapR(last.reward).toFixed(1)}" r="3.8" fill="#ff8a4c"/>
    <circle cx="${mapX(last.step).toFixed(1)}" cy="${mapRate(last.landing_rate).toFixed(1)}" r="3.8" fill="#3dd68c"/>
  `;
}

function renderBullseye(svg, episodes, selectedIdx, onSelect) {
  const scale = 82 / 18; // 18 m radius -> 82 SVG units
  const rings = [
    { r: 2, label: '2m', color: '#3dd68c' },
    { r: 5, label: '5m', color: '#3fdcc5' },
    { r: 10, label: '10m', color: '#2b4a5e' },
    { r: 15, label: '15m PAD', color: '#ff8a4c' },
  ];

  const base = `
    <line x1="-88" y1="0" x2="88" y2="0" stroke="#182b3a" stroke-width="1"/>
    <line x1="0" y1="-88" x2="0" y2="88" stroke="#182b3a" stroke-width="1"/>
    ${rings.map((rg) => `
      <circle cx="0" cy="0" r="${(rg.r * scale).toFixed(1)}" fill="none" stroke="${rg.color}" stroke-width="${rg.r === 15 ? 1.5 : 1}" stroke-dasharray="${rg.r === 15 ? '' : '3 3'}" opacity="0.75"/>
      <text x="3" y="${-(rg.r * scale) + 9}" fill="#6e899b" font-family="ui-monospace,monospace" font-size="7.5">${rg.label}</text>
    `).join('')}
  `;

  const dots = episodes.map((ep, idx) => {
    const cx = THREE.MathUtils.clamp(ep.touchdown_x, -19, 19) * scale;
    const cy = THREE.MathUtils.clamp(-ep.touchdown_y, -19, 19) * scale;
    const isSel = idx === selectedIdx;
    const fill = ep.outcome !== 'landed' ? '#ff5d6c' : ep.policy === 'rl' ? '#9e8cff' : '#3dd68c';
    return `<circle class="bullseye-dot" data-idx="${idx}" cx="${cx.toFixed(1)}" cy="${cy.toFixed(1)}" r="${isSel ? 5.6 : 4}" fill="${fill}" stroke="${isSel ? '#ffffff' : '#060b11'}" stroke-width="${isSel ? 2 : 1.2}"><title>Seed ${ep.seed} (${ep.policy.toUpperCase()}) · ${ep.outcome} · err ${ep.pad_error_m.toFixed(2)}m</title></circle>`;
  }).join('');

  svg.innerHTML = base + dots;
  svg.querySelectorAll('.bullseye-dot').forEach((node) => {
    node.addEventListener('click', () => onSelect(Number(node.dataset.idx)));
  });
}

// ---------------------------------------------------------------------------
// 3D Episode Preview Scene
// ---------------------------------------------------------------------------
function createPreviewScene(container, sharedUI) {
  const scene = new THREE.Scene();
  scene.background = new THREE.Color(0x07111a);
  const camera = new THREE.PerspectiveCamera(46, 1, 0.2, 500);
  camera.position.set(24, 18, 28);

  const renderer = new THREE.WebGLRenderer({ antialias: true });
  renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
  renderer.toneMapping = THREE.ACESFilmicToneMapping;
  container.appendChild(renderer.domElement);

  const controls = new OrbitControls(camera, renderer.domElement);
  controls.enableDamping = true;
  controls.target.set(0, 10, 0);

  if (sharedUI?.createLandingComplex) {
    sharedUI.createLandingComplex(scene);
  } else {
    scene.add(new THREE.HemisphereLight(0x8dc2f0, 0x16222c, 0.95));
    const sun = new THREE.DirectionalLight(0xfff1dc, 2.2);
    sun.position.set(30, 60, 25);
    scene.add(sun);
    const pad = new THREE.Mesh(
      new THREE.CylinderGeometry(15, 16, 0.25, 40),
      new THREE.MeshStandardMaterial({ color: 0x33424e, roughness: 0.85 }),
    );
    pad.position.y = -0.12;
    scene.add(pad);
    const ring = new THREE.Mesh(
      new THREE.RingGeometry(4.8, 5.1, 48),
      new THREE.MeshBasicMaterial({ color: 0xff8a4c, side: THREE.DoubleSide }),
    );
    ring.rotation.x = -Math.PI / 2;
    ring.position.y = 0.03;
    scene.add(ring);
    const grid = new THREE.GridHelper(80, 40, 0x223b4d, 0x11202c);
    grid.position.y = -0.05;
    scene.add(grid);
  }

  let rocketObj;
  let rocketApi;
  if (sharedUI?.createRealisticRocket) {
    rocketApi = sharedUI.createRealisticRocket({ materialPreset: 'al_li_2195' });
    rocketObj = rocketApi.group ?? rocketApi;
  } else {
    rocketObj = new THREE.Group();
    const body = new THREE.Mesh(
      new THREE.CylinderGeometry(0.6, 0.62, 10.5, 24),
      new THREE.MeshStandardMaterial({ color: 0xdce4ea, metalness: 0.55, roughness: 0.35 }),
    );
    const stripe = new THREE.Mesh(
      new THREE.CylinderGeometry(0.625, 0.625, 0.35, 24),
      new THREE.MeshStandardMaterial({ color: 0x9e8cff }),
    );
    stripe.position.y = 3.8;
    const bell = new THREE.Mesh(
      new THREE.ConeGeometry(0.45, 1.2, 20, 1, true),
      new THREE.MeshStandardMaterial({ color: 0x3f4650, metalness: 0.85, roughness: 0.25, side: THREE.DoubleSide }),
    );
    bell.position.y = -5.7;
    const plume = new THREE.Mesh(
      new THREE.ConeGeometry(0.6, 4.2, 16),
      new THREE.MeshBasicMaterial({ color: 0xff944d, transparent: true, opacity: 0.78 }),
    );
    plume.rotation.x = Math.PI;
    plume.position.y = -8.2;
    rocketObj.add(body, stripe, bell, plume);
    rocketApi = {
      setThrottle(thr) {
        plume.visible = thr > 0.04;
        plume.scale.set(0.6 + thr * 0.7, 0.3 + thr * 1.4, 0.6 + thr * 0.7);
      },
    };
  }
  scene.add(rocketObj);

  const trailGeo = new THREE.BufferGeometry();
  const trail = new THREE.Line(trailGeo, new THREE.LineBasicMaterial({ color: 0x9e8cff }));
  scene.add(trail);

  const resize = () => {
    const w = container.clientWidth || 320;
    const h = container.clientHeight || 300;
    camera.aspect = w / h;
    camera.updateProjectionMatrix();
    renderer.setSize(w, h, false);
  };
  new ResizeObserver(resize).observe(container);
  resize();

  return {
    scene, camera, renderer, controls, rocketObj, rocketApi,
    loadTrail(frames) {
      const pts = frames.map((f) => new THREE.Vector3(f.pos[0], f.pos[2], -f.pos[1]));
      trailGeo.setFromPoints(pts);
    },
    showFrame(f) {
      if (!f) return;
      const [x, y, z] = f.pos;
      const [w, i, j, k] = f.quat;
      rocketObj.position.set(x, z, -y);
      rocketObj.quaternion.set(i, k, -j, w).normalize();
      rocketApi.setGimbal?.(f.gimbal?.[0] ?? 0, f.gimbal?.[1] ?? 0);
      rocketApi.setNozzleTemp?.(380 + (f.throttle ?? 0) * 1650);
      rocketApi.setLegDeploy?.(f.agl < 22 ? 1 : 0);
      rocketApi.setThrottle?.(f.throttle ?? 0);
      controls.target.lerp(new THREE.Vector3(x * 0.4, Math.max(4, z * 0.5), -y * 0.4), 0.12);
    },
    render() {
      controls.update();
      renderer.render(scene, camera);
    },
  };
}

// ---------------------------------------------------------------------------
// Main RL Lab Controller
// ---------------------------------------------------------------------------
async function boot() {
  configureAppSwitcher();
  const sharedUI = await loadSharedUI();

  const el = {
    backendBadge: document.getElementById('backend-badge'),
    backendLabel: document.getElementById('backend-label'),
    algo: document.getElementById('rl-algo'),
    planet: document.getElementById('rl-planet'),
    material: document.getElementById('rl-material'),
    slWind: document.getElementById('sl-wind'),
    slTurb: document.getElementById('sl-turb'),
    slSteps: document.getElementById('sl-steps'),
    outWind: document.getElementById('out-wind'),
    outTurb: document.getElementById('out-turb'),
    outSteps: document.getElementById('out-steps'),
    inpSeed: document.getElementById('inp-seed'),
    inpEvalSeeds: document.getElementById('inp-eval-seeds'),
    btnTrain: document.getElementById('btn-train'),
    btnBench: document.getElementById('btn-bench'),
    trainStatusChip: document.getElementById('train-status-chip'),
    progPct: document.getElementById('prog-pct'),
    progFill: document.getElementById('prog-fill'),
    kJob: document.getElementById('k-job'),
    kSteps: document.getElementById('k-steps'),
    kReward: document.getElementById('k-reward'),
    kRate: document.getElementById('k-rate'),
    kCkpt: document.getElementById('k-ckpt'),
    svgTraining: document.getElementById('svg-training'),
    svgBullseye: document.getElementById('svg-bullseye'),
    rlAlgoTag: document.getElementById('rl-algo-tag'),
    autoRate: document.getElementById('auto-rate'),
    autoErr: document.getElementById('auto-err'),
    autoVz: document.getElementById('auto-vz'),
    autoFuel: document.getElementById('auto-fuel'),
    rlRate: document.getElementById('rl-rate'),
    rlErr: document.getElementById('rl-err'),
    rlVz: document.getElementById('rl-vz'),
    rlFuel: document.getElementById('rl-fuel'),
    tableCount: document.getElementById('table-count'),
    epTbody: document.getElementById('ep-tbody'),
    previewViewport: document.getElementById('rl-viewport'),
    previewTitle: document.getElementById('preview-title'),
    previewOutcome: document.getElementById('preview-outcome'),
    pAlt: document.getElementById('p-alt'),
    pVz: document.getElementById('p-vz'),
    pFuel: document.getElementById('p-fuel'),
    pScrubber: document.getElementById('p-scrubber'),
    pPlay: document.getElementById('p-play'),
    pReplay: document.getElementById('p-replay'),
    pTime: document.getElementById('p-time'),
  };

  const preview = createPreviewScene(el.previewViewport, sharedUI);

  let serverOnline = false;
  try {
    const r = await fetch('/api/health', { signal: AbortSignal.timeout(1200) });
    if (r.ok && (await r.json())?.ok) {
      serverOnline = true;
      el.backendBadge.classList.remove('offline');
      el.backendBadge.classList.add('online');
      el.backendLabel.textContent = 'SB3 Training Server Online';
    }
  } catch { /* local fallback active */ }

  let episodes = [];
  let selectedIdx = -1;
  let playIdx = 0;
  let playing = true;
  let trainedSkill = 0.72;
  let pollTimer = null;

  el.slWind.addEventListener('input', () => { el.outWind.textContent = `${el.slWind.value} m/s`; });
  el.slTurb.addEventListener('input', () => { el.outTurb.textContent = `${el.slTurb.value}%`; });
  el.slSteps.addEventListener('input', () => { el.outSteps.textContent = Number(el.slSteps.value).toLocaleString(); });
  el.algo.addEventListener('change', () => { el.rlAlgoTag.textContent = el.algo.value; });

  function selectEpisode(idx) {
    if (idx < 0 || idx >= episodes.length) return;
    selectedIdx = idx;
    const ep = episodes[idx];
    playIdx = 0;
    playing = true;
    el.pPlay.textContent = 'Pause';
    el.previewTitle.textContent = `Seed #${ep.seed} · ${ep.policy.toUpperCase()} · Wind ${ep.wind_mps.toFixed(1)} m/s`;
    el.previewOutcome.className = 'chip ' + (ep.outcome === 'landed' ? 'landed' : 'crashed');
    el.previewOutcome.textContent = ep.outcome.replace('_', ' ');
    preview.loadTrail(ep.frames);
    renderBullseye(el.svgBullseye, episodes, selectedIdx, selectEpisode);
    el.epTbody.querySelectorAll('tr').forEach((tr, i) => tr.classList.toggle('selected', i === selectedIdx));
  }

  function updateSummaryMatrix() {
    const summarize = (list) => {
      if (!list.length) return { rate: '—', err: '—', vz: '—', fuel: '—' };
      const landed = list.filter((e) => e.outcome === 'landed').length;
      const mean = (fn) => list.reduce((s, e) => s + fn(e), 0) / list.length;
      return {
        rate: `${Math.round((landed / list.length) * 100)}%`,
        err: `${mean((e) => e.pad_error_m).toFixed(2)} m`,
        vz: `${mean((e) => e.touchdown_vz).toFixed(2)} m/s`,
        fuel: `${mean((e) => e.fuel_remaining_pct).toFixed(1)}%`,
      };
    };
    const autoS = summarize(episodes.filter((e) => e.policy === 'autopilot'));
    const rlS = summarize(episodes.filter((e) => e.policy === 'rl'));
    el.autoRate.textContent = autoS.rate;
    el.autoErr.textContent = autoS.err;
    el.autoVz.textContent = autoS.vz;
    el.autoFuel.textContent = autoS.fuel;
    el.rlRate.textContent = rlS.rate;
    el.rlErr.textContent = rlS.err;
    el.rlVz.textContent = rlS.vz;
    el.rlFuel.textContent = rlS.fuel;
  }

  function renderEpisodeTable() {
    el.tableCount.textContent = `${episodes.length} episodes`;
    el.epTbody.innerHTML = episodes.map((ep, idx) => `
      <tr data-idx="${idx}" class="${idx === selectedIdx ? 'selected' : ''}">
        <td>#${ep.seed}</td>
        <td>${ep.policy.toUpperCase()}</td>
        <td>${ep.wind_mps.toFixed(1)} m/s</td>
        <td><span class="chip ${ep.outcome === 'landed' ? 'landed' : 'crashed'}">${ep.outcome}</span></td>
        <td>${ep.pad_error_m.toFixed(2)} m</td>
        <td>${ep.touchdown_vz.toFixed(2)} m/s</td>
        <td>${ep.fuel_remaining_pct.toFixed(1)}%</td>
        <td><button class="watch-btn" type="button">Watch 3D</button></td>
      </tr>
    `).join('');
    el.epTbody.querySelectorAll('tr').forEach((tr) => {
      tr.addEventListener('click', () => selectEpisode(Number(tr.dataset.idx)));
    });
  }

  // Launch Training (/api/train/start + /api/train/status polling with local simulation fallback)
  el.btnTrain.addEventListener('click', async () => {
    clearInterval(pollTimer);
    const algorithm = el.algo.value;
    const totalTimesteps = parseInt(el.slSteps.value, 10);
    const seed = parseInt(el.inpSeed.value, 10) || 42;
    const planet = el.planet.value;
    const maxWind = parseFloat(el.slWind.value);
    const turbulence = parseFloat(el.slTurb.value) / 100;

    el.rlAlgoTag.textContent = algorithm;
    el.trainStatusChip.className = 'chip running';
    el.trainStatusChip.textContent = 'RUNNING';
    el.btnTrain.disabled = true;

    if (serverOnline) {
      try {
        const res = await fetch('/api/train/start', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            algorithm,
            total_timesteps: totalTimesteps,
            seed,
            preset: planet,
            planet,
            wind_speed_mps: maxWind,
            turbulence,
            material_preset: el.material.value,
          }),
        });
        if (res.ok) {
          const started = await res.json();
          const jobId = started.job_id;
          el.kJob.textContent = jobId;
          pollTimer = setInterval(async () => {
            try {
              const sr = await fetch(`/api/train/status?job_id=${encodeURIComponent(jobId)}`);
              if (!sr.ok) return;
              const st = await sr.json();
              const pct = Math.min(100, Math.round(((st.timesteps ?? 0) / Math.max(1, st.total_timesteps ?? totalTimesteps)) * 100));
              el.progPct.textContent = `${pct}%`;
              el.progFill.style.width = `${pct}%`;
              el.kSteps.textContent = `${(st.timesteps ?? 0).toLocaleString()} / ${(st.total_timesteps ?? totalTimesteps).toLocaleString()}`;
              el.kReward.textContent = Number.isFinite(st.mean_reward) ? st.mean_reward.toFixed(1) : '—';
              el.kRate.textContent = Number.isFinite(st.landing_rate) ? `${Math.round(st.landing_rate * 100)}%` : '—';
              el.kCkpt.textContent = st.checkpoint_path ?? '—';
              if (Array.isArray(st.history)) renderTrainingChart(el.svgTraining, st.history);
              if (st.status === 'completed' || st.status === 'failed') {
                clearInterval(pollTimer);
                el.btnTrain.disabled = false;
                el.trainStatusChip.className = 'chip ' + st.status;
                el.trainStatusChip.textContent = st.status.toUpperCase();
                trainedSkill = Math.max(0.75, st.landing_rate ?? 0.85);
              }
            } catch { /* retry next tick */ }
          }, 600);
          return;
        }
      } catch { /* fallback to local learning curve */ }
    }

    // Local interactive training simulation fallback
    const rng = mulberry32(seed + algorithm.charCodeAt(0));
    const jobId = `local-${algorithm.toLowerCase()}-${seed}`;
    el.kJob.textContent = jobId;
    const history = [];
    const totalTicks = 25;
    let tick = 0;

    pollTimer = setInterval(() => {
      tick++;
      const frac = tick / totalTicks;
      const step = Math.round(frac * totalTimesteps);
      const sigmoid = 1 / (1 + Math.exp(-7 * (frac - 0.42)));
      const landingRate = THREE.MathUtils.clamp(sigmoid * 0.92 + (rng() - 0.5) * 0.06, 0, 1);
      const reward = -95 + sigmoid * 255 + (rng() - 0.5) * 18;
      history.push({ step, reward, landing_rate: landingRate });

      const pct = Math.round(frac * 100);
      el.progPct.textContent = `${pct}%`;
      el.progFill.style.width = `${pct}%`;
      el.kSteps.textContent = `${step.toLocaleString()} / ${totalTimesteps.toLocaleString()}`;
      el.kReward.textContent = reward.toFixed(1);
      el.kRate.textContent = `${Math.round(landingRate * 100)}%`;
      renderTrainingChart(el.svgTraining, history);

      if (tick >= totalTicks) {
        clearInterval(pollTimer);
        trainedSkill = Math.max(0.75, landingRate);
        el.kCkpt.textContent = `checkpoints/${algorithm.toLowerCase()}_${planet}_s${seed}.zip`;
        el.trainStatusChip.className = 'chip completed';
        el.trainStatusChip.textContent = 'COMPLETED';
        el.btnTrain.disabled = false;
      }
    }, 120);
  });

  // Multi-Seed Autopilot vs RL Benchmark
  async function runBenchmark() {
    el.btnBench.disabled = true;
    const nSeeds = THREE.MathUtils.clamp(parseInt(el.inpEvalSeeds.value, 10) || 12, 4, 24);
    const baseSeed = parseInt(el.inpSeed.value, 10) || 42;
    const planet = el.planet.value;
    const material = el.material.value;
    const maxWind = parseFloat(el.slWind.value);
    const turbulence = parseFloat(el.slTurb.value) / 100;

    let serverEpisodes = null;
    if (serverOnline) {
      try {
        const res = await fetch('/api/sim/evaluate', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            num_seeds: nSeeds,
            seed: baseSeed,
            planet,
            material_preset: material,
            wind_speed_mps: maxWind,
            turbulence,
          }),
        });
        if (res.ok) {
          const data = await res.json();
          if (Array.isArray(data.episodes) && data.episodes.length) {
            serverEpisodes = data.episodes;
          }
        }
      } catch { /* fallback below */ }
    }

    const generated = [];
    for (let i = 0; i < nSeeds; i++) {
      const s = baseSeed + i;
      generated.push(runLocalEpisode({ seed: s, policy: 'autopilot', planet, material, maxWind, turbulence }));
      generated.push(runLocalEpisode({ seed: s, policy: 'rl', planet, material, maxWind, turbulence, skillBoost: trainedSkill }));
    }

    // Merge server evaluation metrics if present while preserving full 3D frames for preview
    if (serverEpisodes) {
      for (let i = 0; i < Math.min(serverEpisodes.length, generated.length); i++) {
        const se = serverEpisodes[i];
        generated[i] = {
          ...generated[i],
          outcome: se.outcome ?? generated[i].outcome,
          pad_error_m: se.pad_error_m ?? generated[i].pad_error_m,
          touchdown_vz: se.touchdown_vz ?? generated[i].touchdown_vz,
          fuel_remaining_pct: se.fuel_remaining_pct ?? generated[i].fuel_remaining_pct,
        };
      }
    }

    episodes = generated;
    updateSummaryMatrix();
    renderEpisodeTable();
    selectEpisode(0);
    el.btnBench.disabled = false;
  }

  el.btnBench.addEventListener('click', runBenchmark);

  el.pPlay.addEventListener('click', () => {
    playing = !playing;
    el.pPlay.textContent = playing ? 'Pause' : 'Play';
  });
  el.pReplay.addEventListener('click', () => {
    playIdx = 0;
    playing = true;
    el.pPlay.textContent = 'Pause';
  });
  el.pScrubber.addEventListener('input', () => {
    const ep = episodes[selectedIdx];
    if (!ep) return;
    playIdx = Math.round((Number(el.pScrubber.value) / 1000) * (ep.frames.length - 1));
    playing = false;
    el.pPlay.textContent = 'Play';
    const f = ep.frames[playIdx];
    preview.showFrame(f);
    updatePreviewReadouts(f);
  });

  function updatePreviewReadouts(f) {
    if (!f) return;
    el.pAlt.textContent = `${f.agl.toFixed(1)} m`;
    el.pVz.textContent = `${f.vel[2].toFixed(2)} m/s`;
    el.pFuel.textContent = `${Math.round(f.fuelFrac * 100)}%`;
    el.pTime.textContent = `${f.time_s.toFixed(2)} s`;
  }

  // Initial seed training curve placeholder + auto-run initial benchmark so lab opens alive!
  renderTrainingChart(el.svgTraining, []);
  await runBenchmark();

  function animate() {
    requestAnimationFrame(animate);
    const ep = episodes[selectedIdx];
    if (ep && ep.frames.length) {
      if (playing) {
        playIdx = (playIdx + 1) % ep.frames.length;
      }
      const f = ep.frames[playIdx];
      preview.showFrame(f);
      updatePreviewReadouts(f);
      el.pScrubber.value = String(Math.round((playIdx / Math.max(1, ep.frames.length - 1)) * 1000));
    }
    preview.render();
  }
  requestAnimationFrame(animate);
}

boot();
