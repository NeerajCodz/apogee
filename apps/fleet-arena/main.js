import * as THREE from 'three';
import { OrbitControls } from './OrbitControls.js';
import {
  APP_CATALOG,
  VEHICLE_DEFAULTS,
  createLandingComplex,
  createParticleSystem,
  createPhysicsVectors,
  createRealisticRocket,
  resolveAppHref,
  runArenaComparison,
} from '@apogee/ui';

function configureAppSwitcher() {
  const byId = Object.fromEntries(APP_CATALOG.map((a) => [a.id, a]));
  document.querySelectorAll('.app-switcher a[data-app]').forEach((a) => {
    const entry = byId[a.dataset.app];
    if (entry) a.href = resolveAppHref(entry);
  });
}

const POLICIES = [
  { id: 'rl', label: 'Trained RL (PPO)', colorHex: 0x3fdcc5, colorCss: '#3fdcc5', opacity: 0.92 },
  { id: 'gfold', label: 'G-FOLD Optimal', colorHex: 0xffb838, colorCss: '#ffb838', opacity: 0.86 },
  { id: 'autopilot', label: 'Autopilot (PD-TVC)', colorHex: 0x3dd68c, colorCss: '#3dd68c', opacity: 0.80 },
];

const ARENA_SCENARIOS = {
  windy: {
    label: 'WINDY EARTH PAD',
    uiScenario: 'crosswind',
    planet: 'earth',
    pad_mode: 'fixed',
    wind_speed_mps: 11.5,
    wind_dir_deg: 55,
    turbulence: 0.55,
    initial_pos_m: [14, -10, 78],
    initial_vel_mps: [-3.0, 2.0, -14.5],
    initial_tilt_deg: 7.0,
    propellant_fraction: 0.72,
    auto_engine_out_time_s: null,
  },
  droneship: {
    label: 'OFFSHORE DRONE SHIP',
    uiScenario: 'droneship',
    planet: 'earth',
    pad_mode: 'droneship',
    wind_speed_mps: 9.5,
    wind_dir_deg: 115,
    turbulence: 0.45,
    initial_pos_m: [-16, 10, 84],
    initial_vel_mps: [3.0, -1.8, -14.8],
    initial_tilt_deg: 7.5,
    propellant_fraction: 0.74,
    auto_engine_out_time_s: null,
  },
  engine_out: {
    label: 'MID-FLIGHT ENGINE-OUT',
    uiScenario: 'engine_out',
    planet: 'earth',
    pad_mode: 'fixed',
    wind_speed_mps: 7.0,
    wind_dir_deg: 30,
    turbulence: 0.35,
    initial_pos_m: [12, 8, 86],
    initial_vel_mps: [-2.4, -1.6, -14.5],
    initial_tilt_deg: 6.0,
    propellant_fraction: 0.72,
    auto_engine_out_time_s: 3.5,
  },
  mars: {
    label: 'MARS ENTRY DESCENT',
    uiScenario: 'mars_landing',
    planet: 'mars',
    pad_mode: 'fixed',
    wind_speed_mps: 12.0,
    wind_dir_deg: 205,
    turbulence: 0.4,
    initial_pos_m: [18, -12, 88],
    initial_vel_mps: [-3.4, 2.2, -15.0],
    initial_tilt_deg: 6.5,
    propellant_fraction: 0.65,
    auto_engine_out_time_s: null,
  },
  moon: {
    label: 'LUNAR VACUUM DESCENT',
    uiScenario: 'lunar_hover_slam',
    planet: 'moon',
    pad_mode: 'fixed',
    wind_speed_mps: 0.0,
    wind_dir_deg: 0,
    turbulence: 0.0,
    initial_pos_m: [-18, 10, 80],
    initial_vel_mps: [3.0, -1.6, -11.0],
    initial_tilt_deg: 6.0,
    propellant_fraction: 0.56,
    auto_engine_out_time_s: null,
  },
};

function quatTiltDeg(qWxyz) {
  const [, x, y] = qWxyz;
  const upZ = THREE.MathUtils.clamp(1 - 2 * (x * x + y * y), -1, 1);
  return THREE.MathUtils.radToDeg(Math.acos(upZ));
}

function computeMissionScore(metrics) {
  if (metrics.outcome !== 'landed') {
    return Math.max(5, 32 - metrics.landing_error_m * 1.1 - metrics.touchdown_speed_mps * 1.8);
  }
  const errPenalty = metrics.landing_error_m * 3.8;
  const speedPenalty = Math.max(0, metrics.touchdown_speed_mps - 0.8) * 6.5;
  const fuelPenalty = metrics.fuel_used_kg * 0.032;
  const gPenalty = Math.max(0, metrics.peak_g - 2.6) * 4.0;
  return THREE.MathUtils.clamp(100 - errPenalty - speedPenalty - fuelPenalty - gPenalty, 0, 100);
}

function renderBullseye(svg, results) {
  const scale = 82 / 18;
  const rings = [
    { r: 2, label: '2m', color: '#3dd68c' },
    { r: 5, label: '5m', color: '#3fdcc5' },
    { r: 10, label: '10m', color: '#2b4a5e' },
    { r: 15, label: '15m PAD', color: '#ffb838' },
  ];

  const base = `
    <line x1="-88" y1="0" x2="88" y2="0" stroke="#182b3a" stroke-width="1"/>
    <line x1="0" y1="-88" x2="0" y2="88" stroke="#182b3a" stroke-width="1"/>
    ${rings.map((rg) => `
      <circle cx="0" cy="0" r="${(rg.r * scale).toFixed(1)}" fill="none" stroke="${rg.color}" stroke-width="${rg.r === 15 ? 1.5 : 1}" stroke-dasharray="${rg.r === 15 ? '' : '3 3'}" opacity="0.72"/>
      <text x="3" y="${-(rg.r * scale) + 8.5}" fill="#6e899b" font-family="ui-monospace,monospace" font-size="7.5">${rg.label}</text>
    `).join('')}
  `;

  const dots = POLICIES.map((pol) => {
    const r = results[pol.id];
    if (!r) return '';
    const m = r.metrics;
    const cx = THREE.MathUtils.clamp(m.touchdown_x ?? 0, -19, 19) * scale;
    const cy = THREE.MathUtils.clamp(-(m.touchdown_y ?? 0), -19, 19) * scale;
    return `
      <circle cx="${cx.toFixed(1)}" cy="${cy.toFixed(1)}" r="5.5" fill="${pol.colorCss}" stroke="#060b11" stroke-width="1.6"/>
      <text x="${(cx + 7).toFixed(1)}" y="${(cy + 3).toFixed(1)}" fill="${pol.colorCss}" font-family="ui-monospace,monospace" font-size="8" font-weight="700">${pol.id.toUpperCase()}</text>
    `;
  }).join('');

  svg.innerHTML = base + dots;
}

function renderComparisonChart(svg, results, cursorT, maxT, extractor, unit, maxFloor) {
  const W = 300;
  const H = 92;
  const ml = 34, mr = 12, mt = 8, mb = 18;
  const pw = W - ml - mr;
  const ph = H - mt - mb;

  let maxVal = maxFloor;
  for (const pol of POLICIES) {
    const r = results[pol.id];
    if (!r) continue;
    for (const s of r.samples) maxVal = Math.max(maxVal, extractor(s));
  }
  maxVal *= 1.08;

  const mapX = (t) => ml + (t / Math.max(1, maxT)) * pw;
  const mapY = (v) => mt + (1 - THREE.MathUtils.clamp(v / maxVal, 0, 1)) * ph;

  const paths = POLICIES.map((pol) => {
    const r = results[pol.id];
    if (!r || !r.samples.length) return '';
    const d = r.samples
      .filter((_, i) => i % 2 === 0 || i === r.samples.length - 1)
      .map((s, i) => `${i === 0 ? 'M' : 'L'}${mapX(s.time_s).toFixed(1)},${mapY(extractor(s)).toFixed(1)}`)
      .join(' ');
    return `<path d="${d}" fill="none" stroke="${pol.colorCss}" stroke-width="1.85" opacity="0.95"/>`;
  }).join('');

  const cx = mapX(cursorT).toFixed(1);
  svg.innerHTML = `
    <g stroke="#182a39" stroke-width="1">
      <line x1="${ml}" y1="${mt}" x2="${ml}" y2="${H - mb}"/>
      <line x1="${ml}" y1="${H - mb}" x2="${W - mr}" y2="${H - mb}"/>
      <line x1="${ml}" y1="${mt + ph * 0.5}" x2="${W - mr}" y2="${mt + ph * 0.5}" stroke-dasharray="3 3"/>
    </g>
    ${paths}
    <line x1="${cx}" y1="${mt}" x2="${cx}" y2="${H - mb}" stroke="#eaf3f8" stroke-width="1" stroke-dasharray="3 2" opacity="0.7"/>
    <g fill="#6d8799" font-family="ui-monospace,monospace" font-size="8.5">
      <text x="${ml - 5}" y="${mt + 4}" text-anchor="end">${Math.round(maxVal)}${unit}</text>
      <text x="${ml - 5}" y="${H - mb + 3}" text-anchor="end">0</text>
      <text x="${ml}" y="${H - 4}">0s</text>
      <text x="${W - mr}" y="${H - 4}" text-anchor="end">${maxT.toFixed(1)}s</text>
    </g>
  `;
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
    viewport: document.getElementById('fa-viewport'),
    backendBadge: document.getElementById('backend-badge'),
    backendLabel: document.getElementById('backend-label'),
    scenarioTag: document.getElementById('scenario-tag'),
    inpSeed: document.getElementById('inp-seed'),
    btnRandSeed: document.getElementById('btn-rand-seed'),
    material: document.getElementById('fa-material'),
    cluster: document.getElementById('fa-cluster'),
    rlAlgo: document.getElementById('fa-rl-algo'),
    btnRunTop: document.getElementById('btn-run-top'),
    btnRunMatch: document.getElementById('btn-run-match'),
    chkRl: document.getElementById('chk-rl'),
    chkGfold: document.getElementById('chk-gfold'),
    chkAuto: document.getElementById('chk-auto'),
    chkGhost: document.getElementById('chk-ghost'),
    chkTrails: document.getElementById('chk-trails'),
    chkPlumes: document.getElementById('chk-plumes'),
    hudClock: document.getElementById('hud-clock'),
    hudScenLabel: document.getElementById('hud-scen-label'),
    hudSeedLabel: document.getElementById('hud-seed-label'),
    liveRl: document.getElementById('live-rl'),
    liveGfold: document.getElementById('live-gfold'),
    liveAuto: document.getElementById('live-auto'),
    btnPlay: document.getElementById('btn-play'),
    btnRestart: document.getElementById('btn-restart'),
    playSpeed: document.getElementById('play-speed'),
    scrubber: document.getElementById('scrubber'),
    scrubInfo: document.getElementById('scrub-info'),
    winnerName: document.getElementById('winner-name'),
    winnerScore: document.getElementById('winner-score'),
    winnerDetail: document.getElementById('winner-detail'),
    svgBullseye: document.getElementById('svg-bullseye'),
    svgAltCmp: document.getElementById('svg-alt-cmp'),
    svgFuelCmp: document.getElementById('svg-fuel-cmp'),
  };

  // Three.js Scene with 3 side-by-side competing PBR rockets using @apogee/ui ghost/accent styling
  const scene = new THREE.Scene();
  const camera = new THREE.PerspectiveCamera(46, 1, 0.2, 5500);
  camera.position.set(58, 42, 68);

  const { renderer, isWebGL } = await createViewportRenderer(el.viewport);
  const controls = new OrbitControls(camera, renderer.domElement);
  controls.enableDamping = true;
  controls.maxPolarAngle = Math.PI * 0.495;
  controls.target.set(0, 22, 0);

  const env = createLandingComplex(scene);
  if (isWebGL) env.attachPMREM(renderer);
  env.setScaleMode('v2');

  const particles = createParticleSystem(scene);
  particles.setScaleMode('v2');

  const vectors = createPhysicsVectors(scene);
  vectors.setScaleMode('v2');
  vectors.setOptions({ comCop: false, forces: false, trajectory: false });

  const fleet = {};
  for (const pol of POLICIES) {
    const rocket = createRealisticRocket({ materialPreset: 'al_li_2195', accentColor: pol.colorHex });
    scene.add(rocket.root);

    const trailGeom = new THREE.BufferGeometry();
    const trailLine = new THREE.Line(
      trailGeom,
      new THREE.LineBasicMaterial({ color: pol.colorHex, transparent: true, opacity: 0.92 }),
    );
    scene.add(trailLine);

    fleet[pol.id] = { pol, rocket, trailGeom, trailLine };
  }

  let serverOnline = false;
  try {
    const r = await fetch('/api/health', { signal: AbortSignal.timeout(1200) });
    if (r.ok && (await r.json())?.ok) {
      serverOnline = true;
      el.backendBadge.classList.remove('offline');
      el.backendBadge.classList.add('online');
      el.backendLabel.textContent = 'Arena Compare API Online';
    }
  } catch { /* @apogee/ui runArenaComparison active */ }

  let currentScenario = 'windy';
  let camMode = 'overview';
  let playing = true;
  let currentTimeS = 0;
  let maxDurationS = 15;
  let results = {};

  function updateVisibility() {
    const vis = { rl: el.chkRl.checked, gfold: el.chkGfold.checked, autopilot: el.chkAuto.checked };
    for (const pol of POLICIES) {
      fleet[pol.id].rocket.root.visible = vis[pol.id];
      fleet[pol.id].trailLine.visible = vis[pol.id] && el.chkTrails.checked;
    }
    particles.setEnabled(el.chkPlumes.checked);
  }

  function applyLiveries() {
    const ghostOn = el.chkGhost.checked;
    for (const pol of POLICIES) {
      const rk = fleet[pol.id].rocket;
      rk.setMaterialPreset(el.material.value);
      rk.setEngineCluster(Number(el.cluster.value));
      rk.setAccentColor(pol.colorHex);
      rk.setGhostStyle(ghostOn ? pol.colorHex : null, ghostOn ? pol.opacity * 0.72 : 1.0);
    }
  }

  function updateScorecard() {
    const keyMap = { rl: 'rl', gfold: 'gfold', autopilot: 'auto' };
    const metricList = POLICIES.map((p) => results[p.id]?.metrics).filter(Boolean);
    if (!metricList.length) return;

    const bestErr = Math.min(...metricList.map((m) => m.landing_error_m));
    const bestFuel = Math.min(...metricList.map((m) => m.fuel_used_kg));
    const bestSpd = Math.min(...metricList.map((m) => m.touchdown_speed_mps));
    const bestG = Math.min(...metricList.map((m) => m.peak_g));
    const bestTilt = Math.min(...metricList.map((m) => m.max_tilt_deg));
    const winner = metricList.slice().sort((a, b) => b.score - a.score)[0];

    for (const pol of POLICIES) {
      const m = results[pol.id]?.metrics;
      if (!m) continue;
      const k = keyMap[pol.id];
      const outEl = document.getElementById(`sc-${k}-out`);
      const errEl = document.getElementById(`sc-${k}-err`);
      const fuelEl = document.getElementById(`sc-${k}-fuel`);
      const spdEl = document.getElementById(`sc-${k}-spd`);
      const gEl = document.getElementById(`sc-${k}-g`);
      const tiltEl = document.getElementById(`sc-${k}-tilt`);
      const scEl = document.getElementById(`sc-${k}-score`);

      outEl.textContent = (m.outcome ?? 'done').toUpperCase();
      outEl.className = m.outcome === 'landed' ? 'best-cell' : 'fail-cell';

      errEl.textContent = `${m.landing_error_m.toFixed(2)} m`;
      errEl.className = Math.abs(m.landing_error_m - bestErr) < 0.01 ? 'best-cell' : '';

      fuelEl.textContent = `${Math.round(m.fuel_used_kg)} kg`;
      fuelEl.className = Math.abs(m.fuel_used_kg - bestFuel) < 1 ? 'best-cell' : '';

      spdEl.textContent = `${m.touchdown_speed_mps.toFixed(2)} m/s`;
      spdEl.className = Math.abs(m.touchdown_speed_mps - bestSpd) < 0.02 ? 'best-cell' : '';

      gEl.textContent = `${m.peak_g.toFixed(2)} g`;
      gEl.className = Math.abs(m.peak_g - bestG) < 0.02 ? 'best-cell' : '';

      tiltEl.textContent = `${m.max_tilt_deg.toFixed(1)}°`;
      tiltEl.className = Math.abs(m.max_tilt_deg - bestTilt) < 0.2 ? 'best-cell' : '';

      scEl.textContent = `${m.score.toFixed(1)}`;
      scEl.className = m.policy === winner.policy ? 'best-cell' : '';
    }

    const winPol = POLICIES.find((p) => p.id === winner.policy) ?? POLICIES[0];
    el.winnerName.textContent = `★ ${winPol.label}`;
    el.winnerName.style.color = winPol.colorCss;
    el.winnerScore.textContent = `${winner.score.toFixed(1)} / 100`;
    el.winnerDetail.textContent = `${winner.outcome.toUpperCase()} · ${winner.landing_error_m.toFixed(2)}m error · ${Math.round(winner.fuel_used_kg)} kg fuel · ${winner.touchdown_speed_mps.toFixed(2)} m/s`;
    renderBullseye(el.svgBullseye, results);
  }

  function renderCharts() {
    renderComparisonChart(
      el.svgAltCmp,
      results,
      currentTimeS,
      maxDurationS,
      (s) => Math.max(0, s.rocket.position_m[2] + VEHICLE_DEFAULTS.foot_z_m),
      'm',
      20,
    );
    renderComparisonChart(
      el.svgFuelCmp,
      results,
      currentTimeS,
      maxDurationS,
      (s) => (s.physics.propellant_fraction ?? 0) * 100,
      '%',
      100,
    );
  }

  async function runMatch() {
    el.btnRunTop.disabled = true;
    el.btnRunMatch.disabled = true;

    const scen = ARENA_SCENARIOS[currentScenario] ?? ARENA_SCENARIOS.windy;
    const seed = parseInt(el.inpSeed.value, 10) || 42;
    const materialPreset = el.material.value;
    const engineCluster = Number(el.cluster.value);

    el.scenarioTag.textContent = scen.label;
    el.hudScenLabel.textContent = scen.label;
    el.hudSeedLabel.textContent = `SEED #${seed}`;

    env.setEnvironmentMode({
      planet: scen.planet,
      padMode: scen.pad_mode,
      timeOfDay: scen.pad_mode === 'droneship' ? 'golden' : scen.planet === 'moon' ? 'night' : 'day',
    });
    particles.setPlanet(scen.planet);
    particles.setPadMode?.(scen.pad_mode);
    particles.reset();

    let serverOk = false;
    const nextResults = {};

    const rlAlgo = el.rlAlgo?.value || 'rl_ppo';
    const rlTag = rlAlgo === 'rl_sac' ? 'RL Zoo (SAC)' : rlAlgo === 'rl_td3' ? 'RL Zoo (TD3)' : 'RL Zoo (PPO)';
    POLICIES[0].label = rlTag;

    if (serverOnline) {
      try {
        const res = await fetch('/api/arena/compare', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            scenario: currentScenario,
            seed,
            planet: scen.planet,
            pad_mode: scen.pad_mode,
            material_preset: materialPreset,
            engine_cluster: engineCluster,
            policies: [rlAlgo, 'gfold', 'autopilot'],
          }),
        });
        if (res.ok) {
          const data = await res.json();
          const runs = data.runs ?? data.results ?? (data.policies ? Object.values(data.policies) : []);
          if (Array.isArray(runs) && runs.length) {
            for (const run of runs) {
              const rawId = run.policy;
              const id = rawId === rlAlgo ? 'rl' : rawId;
              if (!id || !Array.isArray(run.samples) || !run.samples.length) continue;
              const last = run.samples[run.samples.length - 1];
              const m = {
                policy: id,
                outcome: run.outcome ?? last.outcome ?? 'done',
                landing_error_m: run.landing_error_m ?? run.metrics?.touchdown_error_m ?? Math.hypot(last.rocket.position_m[0], last.rocket.position_m[1]),
                fuel_used_kg: run.fuel_used_kg ?? run.metrics?.propellant_burned_kg ?? 0,
                touchdown_speed_mps: run.touchdown_speed_mps ?? run.metrics?.touchdown_speed_mps ?? 0,
                peak_g: run.peak_g ?? run.metrics?.peak_g ?? 1.5,
                max_tilt_deg: run.max_tilt_deg ?? run.metrics?.max_tilt_deg ?? Math.max(...run.samples.map((s) => quatTiltDeg(s.rocket.orientation_wxyz))),
                touchdown_x: last.rocket.position_m[0],
                touchdown_y: last.rocket.position_m[1],
                score: run.score ?? run.metrics?.mission_score ?? 0,
              };
              if (!m.score) m.score = computeMissionScore(m);
              nextResults[id] = { policy: id, samples: run.samples, metrics: m };
            }
            serverOk = Object.keys(nextResults).length >= 2;
          }
        }
      } catch { /* fallback to @apogee/ui runArenaComparison */ }
    }

    if (!serverOk) {
      const cmp = runArenaComparison({
        scenario: scen.uiScenario,
        planet: scen.planet,
        pad_mode: scen.pad_mode,
        material_preset: materialPreset,
        engine_count: engineCluster,
        wind_speed_mps: scen.wind_speed_mps,
        wind_dir_deg: scen.wind_dir_deg,
        turbulence: scen.turbulence,
        initial_pos_m: scen.initial_pos_m,
        initial_vel_mps: scen.initial_vel_mps,
        initial_tilt_deg: scen.initial_tilt_deg,
        propellant_fraction: scen.propellant_fraction,
        auto_engine_out_time_s: scen.auto_engine_out_time_s,
        seed,
        policies: [rlAlgo, 'gfold', 'autopilot'],
      });
      for (const pol of POLICIES) {
        const entry = cmp.policies[pol.id === 'rl' ? rlAlgo : pol.id] ?? cmp.policies[pol.id];
        if (!entry) continue;
        const last = entry.samples[entry.samples.length - 1];
        const m = {
          policy: pol.id,
          outcome: entry.outcome,
          landing_error_m: entry.metrics.touchdown_error_m,
          fuel_used_kg: entry.metrics.propellant_burned_kg,
          touchdown_speed_mps: entry.metrics.touchdown_speed_mps,
          peak_g: entry.metrics.peak_g,
          max_tilt_deg: entry.metrics.max_tilt_deg,
          touchdown_x: last?.rocket?.position_m?.[0] ?? 0,
          touchdown_y: last?.rocket?.position_m?.[1] ?? 0,
          score: entry.metrics.mission_score,
        };
        nextResults[pol.id] = { policy: pol.id, samples: entry.samples, metrics: m };
      }
    }

    results = nextResults;
    maxDurationS = Math.max(
      4,
      ...POLICIES.map((p) => results[p.id]?.samples?.at(-1)?.time_s ?? 0),
    );
    currentTimeS = 0;
    playing = true;
    el.btnPlay.textContent = 'Pause';

    for (const pol of POLICIES) {
      const r = results[pol.id];
      const pts = (r?.samples ?? []).map((s) => new THREE.Vector3(s.rocket.position_m[0], s.rocket.position_m[2], -s.rocket.position_m[1]));
      fleet[pol.id].trailGeom.setFromPoints(pts);
    }

    applyLiveries();
    updateVisibility();
    updateScorecard();
    renderCharts();

    const p0 = results.rl?.samples?.[0]?.rocket?.position_m ?? [15, 0, 80];
    controls.target.set(p0[0] * 0.3, Math.max(20, p0[2] * 0.42), -p0[1] * 0.3);
    camera.position.set(controls.target.x + 58, Math.max(35, p0[2] * 0.58), controls.target.z + 66);

    el.btnRunTop.disabled = false;
    el.btnRunMatch.disabled = false;
  }

  function sampleAtTime(samples, t) {
    if (!samples || !samples.length) return null;
    if (t <= samples[0].time_s) return samples[0];
    const last = samples[samples.length - 1];
    if (t >= last.time_s) return last;
    let lo = 0;
    let hi = samples.length - 1;
    while (lo + 1 < hi) {
      const mid = (lo + hi) >> 1;
      if (samples[mid].time_s <= t) lo = mid;
      else hi = mid;
    }
    return samples[lo];
  }

  document.querySelectorAll('.scen-btn[data-scenario]').forEach((btn) => {
    btn.addEventListener('click', () => {
      currentScenario = btn.dataset.scenario;
      document.querySelectorAll('.scen-btn').forEach((b) => b.classList.toggle('active', b === btn));
      runMatch();
    });
  });

  document.querySelectorAll('.cam-pill[data-cam]').forEach((btn) => {
    btn.addEventListener('click', () => {
      camMode = btn.dataset.cam;
      document.querySelectorAll('.cam-pill').forEach((b) => b.classList.toggle('active', b === btn));
    });
  });

  el.btnRandSeed.addEventListener('click', () => {
    el.inpSeed.value = String(Math.floor(10 + Math.random() * 9900));
    runMatch();
  });

  el.btnRunTop.addEventListener('click', runMatch);
  el.btnRunMatch.addEventListener('click', runMatch);
  el.material.addEventListener('change', runMatch);
  el.cluster.addEventListener('change', runMatch);
  [el.chkRl, el.chkGfold, el.chkAuto, el.chkTrails, el.chkPlumes].forEach((c) => c.addEventListener('change', updateVisibility));
  el.chkGhost.addEventListener('change', applyLiveries);

  el.btnPlay.addEventListener('click', () => {
    playing = !playing;
    el.btnPlay.textContent = playing ? 'Pause' : 'Play';
  });

  el.btnRestart.addEventListener('click', () => {
    currentTimeS = 0;
    playing = true;
    el.btnPlay.textContent = 'Pause';
  });

  el.scrubber.addEventListener('input', () => {
    playing = false;
    el.btnPlay.textContent = 'Play';
    currentTimeS = (Number(el.scrubber.value) / 1000) * maxDurationS;
    renderCharts();
  });

  const resize = () => {
    const w = el.viewport.clientWidth || 720;
    const h = el.viewport.clientHeight || 500;
    camera.aspect = w / h;
    camera.updateProjectionMatrix();
    renderer.setSize(w, h, false);
    particles.setViewportHeight(h);
  };
  new ResizeObserver(resize).observe(el.viewport);
  resize();

  await runMatch();

  const _nozzlePos = new THREE.Vector3();
  const _exhaustDir = new THREE.Vector3();
  const _windVec = new THREE.Vector3();
  const _velVec = new THREE.Vector3();
  const _packCenter = new THREE.Vector3();

  let lastTs = performance.now();
  let chartTick = 0;

  function animate(now) {
    requestAnimationFrame(animate);
    const dt = Math.max(0, Math.min(0.05, (now - lastTs) / 1000));
    lastTs = now;

    const speed = parseFloat(el.playSpeed.value) || 1;
    if (playing) {
      currentTimeS += dt * speed;
      if (currentTimeS > maxDurationS + 1.4) currentTimeS = 0;
      el.scrubber.value = String(Math.min(1000, Math.round((currentTimeS / maxDurationS) * 1000)));
    }

    el.hudClock.textContent = `T+ ${Math.min(currentTimeS, maxDurationS).toFixed(2).padStart(5, '0')} s`;

    let countVis = 0;
    _packCenter.set(0, 0, 0);
    let activeLeadSample = null;
    let activeLeadRocket = null;

    const liveEls = { rl: el.liveRl, gfold: el.liveGfold, autopilot: el.liveAuto };
    const scen = ARENA_SCENARIOS[currentScenario] ?? ARENA_SCENARIOS.windy;

    for (const pol of POLICIES) {
      const r = results[pol.id];
      const f = fleet[pol.id];
      if (!r || !r.samples.length) continue;

      const s = sampleAtTime(r.samples, currentTimeS);
      const [x, y, z] = s.rocket.position_m;
      const [w, i, j, k] = s.rocket.orientation_wxyz;
      const posThree = new THREE.Vector3(x, z, -y);
      f.rocket.root.position.copy(posThree);
      f.rocket.root.quaternion.set(i, k, -j, w).normalize();

      const p = s.physics ?? {};
      f.rocket.updateActuators({
        gimbalRad: p.gimbal_rad ?? [0, 0],
        nozzleTempK: p.nozzle_temp_k ?? 420,
        hullTempK: p.hull_temp_k ?? 300,
        legDeploy: p.leg_deploy ?? (z < 28 ? 1 : 0),
        loxFraction: p.lox_fraction ?? p.propellant_fraction ?? 0.5,
        fuelFraction: p.fuel_fraction ?? p.propellant_fraction ?? 0.5,
        engineHealth: p.engine_health ?? null,
        rcsTorque: p.rcs_torque_body_nm ?? [0, 0, 0],
        timeS: s.time_s,
      });

      const agl = Math.max(0, z + VEHICLE_DEFAULTS.foot_z_m);
      const fuelPct = Math.round((p.propellant_fraction ?? 0) * 100);
      liveEls[pol.id].textContent = `ALT ${agl.toFixed(1)}m · FUEL ${fuelPct}%`;

      if (f.rocket.root.visible) {
        _packCenter.add(posThree);
        countVis++;
        if (!activeLeadSample) {
          activeLeadSample = s;
          activeLeadRocket = f.rocket;
        }
      }
    }

    if (activeLeadSample && activeLeadRocket) {
      const nozzle = activeLeadRocket.getNozzleWorldTransform(_nozzlePos, _exhaustDir);
      const p = activeLeadSample.physics ?? {};
      const ww = p.wind_world_mps ?? [0, 0, 0];
      _windVec.set(ww[0], ww[2], -ww[1]);
      _velVec.set(0, -6, 0);
      const throttle = THREE.MathUtils.clamp((p.thrust_n ?? 0) / 75000, 0, 1);

      env.update({
        windThree: _windVec,
        timeS: currentTimeS,
        exhaustPos: nozzle.position,
        throttle,
        rocketPos: activeLeadRocket.root.position,
        padPose: activeLeadSample.pad ?? null,
      });

      particles.step({
        dt,
        timeS: currentTimeS,
        nozzlePos: nozzle.position,
        exhaustDir: nozzle.exhaustDir,
        nozzleExitRadius: nozzle.exitRadius,
        rocketPos: activeLeadRocket.root.position,
        rocketVel: _velVec,
        rocketGroup: activeLeadRocket.root,
        rcsPods: activeLeadRocket.rcsPods,
        failedNozzles: activeLeadRocket.getFailedEngineWorldPositions(),
        throttle,
        airDensity: p.air_density_kgm3 ?? 1.225,
        windThree: _windVec,
        rcsTorque: p.rcs_torque_body_nm ?? [0, 0, 0],
        padY: activeLeadSample.pad?.position_m?.[2] ?? 0,
        padMode: scen.pad_mode,
      });
    }

    if (countVis > 0) {
      _packCenter.divideScalar(countVis);
      if (camMode === 'chase') {
        camera.position.lerp(_packCenter.clone().add(new THREE.Vector3(24, 9, 28)), 0.1);
        controls.target.lerp(_packCenter, 0.16);
      } else if (camMode === 'pad') {
        camera.position.lerp(new THREE.Vector3(24, 4.2, 26), 0.1);
        controls.target.lerp(_packCenter, 0.16);
      }
    }

    el.scrubInfo.textContent = `T+ ${Math.min(currentTimeS, maxDurationS).toFixed(2)} s / ${maxDurationS.toFixed(2)} s`;
    if (++chartTick % 4 === 0) renderCharts();

    controls.update();
    renderer.render(scene, camera);
  }

  requestAnimationFrame(animate);
}

boot();
