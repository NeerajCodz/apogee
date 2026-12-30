import * as THREE from 'three';
import { OrbitControls } from './OrbitControls.js';
import {
  APP_CATALOG,
  MATERIAL_SPECS,
  VEHICLE_DEFAULTS,
  createLandingComplex,
  createParticleSystem,
  createPhysicsVectors,
  createRealisticRocket,
  planTrajectory,
  resolveAppHref,
} from '@apogee/ui';

function getAppEntry(id) {
  return APP_CATALOG.find((a) => a.id === id);
}

function configureAppSwitcher() {
  document.querySelectorAll('.app-switcher a[data-app]').forEach((a) => {
    const entry = getAppEntry(a.dataset.app);
    if (entry) a.href = resolveAppHref(entry);
  });
}

const MISSION_PRESETS = {
  earth_rtls: {
    x: 24, y: -14, alt: 95, speed: 18, glideslope: 55,
    planet: 'earth', pad: 'fixed', wind: 6.0, material: 'al_li_2195', cluster: 3, fuel: 70,
  },
  asds_sea: {
    x: 28, y: 14, alt: 110, speed: 20, glideslope: 52,
    planet: 'earth', pad: 'droneship', wind: 9.5, material: 'steel_304l', cluster: 9, fuel: 78,
  },
  mars_edl: {
    x: -26, y: 14, alt: 115, speed: 20, glideslope: 55,
    planet: 'mars', pad: 'fixed', wind: 11.0, material: 'carbon_composite', cluster: 3, fuel: 65,
  },
  lunar_pdi: {
    x: 28, y: -14, alt: 100, speed: 14, glideslope: 58,
    planet: 'moon', pad: 'fixed', wind: 0.0, material: 'carbon_composite', cluster: 1, fuel: 58,
  },
};

function solveClientGFOLD(params) {
  const plan = planTrajectory({
    downrange_m: params.x_m,
    crossrange_m: params.y_m,
    altitude_m: params.alt_m,
    entry_speed_mps: params.entry_speed_mps,
    glide_slope_deg: params.glideslope_deg,
    planet: params.planet,
    pad_mode: params.pad_mode,
    material_preset: params.material_preset,
    engine_count: params.engine_cluster,
    propellant_fraction: params.propellant_fraction,
    wind_speed_mps: params.wind_speed_mps,
    policy: 'gfold',
  });

  const maxThrustN = MATERIAL_SPECS[params.material_preset]?.max_thrust_n ?? 75000;
  const profile = plan.profile.map((pt, idx) => {
    const pos = plan.points_sim[idx] ?? [0, 0, 7.2];
    const samp = plan.samples[Math.min(plan.samples.length - 1, idx * 2)] ?? plan.samples[plan.samples.length - 1];
    const tVec = samp?.physics?.thrust_vector_world_n ?? [0, 0, 1];
    const tNorm = Math.hypot(tVec[0], tVec[1], tVec[2]) || 1;
    return {
      t: pt.time_s,
      pos,
      quat: samp?.rocket?.orientation_wxyz ?? [1, 0, 0, 0],
      pad: samp?.pad ?? null,
      thrustDir: [tVec[0] / tNorm, tVec[1] / tNorm, tVec[2] / tNorm],
      alt: pt.alt_m,
      downrange: pt.downrange_m,
      speed: pt.speed_mps ?? 0,
      vz: pt.vz_mps ?? 0,
      thrust_kn: pt.thrust_kn,
      throttle: THREE.MathUtils.clamp((pt.thrust_kn * 1000) / maxThrustN, 0, 1),
      g_load: pt.g_load,
      q_kpa: (pt.dynamic_pressure_pa ?? 0) / 1000,
      prop_frac: (pt.propellant_kg ?? 0) / VEHICLE_DEFAULTS.max_propellant_kg,
      mass_kg: pt.mass_kg,
    };
  });

  const s = plan.summary;
  const marginKg = s.remaining_propellant_kg;
  return {
    source: '@APOGEE/UI G-FOLD',
    points_m: plan.points_sim,
    profile,
    time_to_go_s: s.flight_time_s,
    est_fuel_kg: s.propellant_burned_kg,
    prop_initial_kg: s.propellant_burned_kg + marginKg,
    fuel_margin_kg: marginKg,
    fuel_margin_pct: s.fuel_margin_pct,
    est_delta_v_mps: s.delta_v_mps,
    max_g_load: s.peak_g,
    max_q_pa: s.max_q_pa,
    feasible: s.feasible,
    marginal: !s.feasible && s.fuel_margin_pct > 2 && s.touchdown_error_m < 18,
    max_thrust_n: maxThrustN,
    cone: plan.glide_slope_cone,
  };
}

function renderAltRangeChart(svg, solution, cursorFrac, glideslopeDeg) {
  const W = 300;
  const H = 105;
  const ml = 34, mr = 12, mt = 10, mb = 20;
  const pw = W - ml - mr;
  const ph = H - mt - mb;
  const prof = solution.profile;
  if (!prof.length) return;

  const maxR = Math.max(15, ...prof.map((p) => p.downrange)) * 1.1;
  const maxAlt = Math.max(30, ...prof.map((p) => p.alt)) * 1.1;
  const mapX = (r) => ml + (1 - r / maxR) * pw;
  const mapY = (a) => mt + (1 - a / maxAlt) * ph;

  const path = prof.map((p, i) => `${i === 0 ? 'M' : 'L'}${mapX(p.downrange).toFixed(1)},${mapY(p.alt).toFixed(1)}`).join(' ');

  const tanGs = Math.tan(THREE.MathUtils.degToRad(glideslopeDeg));
  const gsR = Math.min(maxR, maxAlt / Math.max(0.2, tanGs));
  const gsAlt = gsR * tanGs;
  const cur = prof[THREE.MathUtils.clamp(Math.round(cursorFrac * (prof.length - 1)), 0, prof.length - 1)];

  svg.innerHTML = `
    <g stroke="#182a39" stroke-width="1">
      <line x1="${ml}" y1="${mt}" x2="${ml}" y2="${H - mb}"/>
      <line x1="${ml}" y1="${H - mb}" x2="${W - mr}" y2="${H - mb}"/>
      <line x1="${ml}" y1="${mt + ph * 0.5}" x2="${W - mr}" y2="${mt + ph * 0.5}" stroke-dasharray="3 3"/>
    </g>
    <line x1="${mapX(0).toFixed(1)}" y1="${mapY(0).toFixed(1)}" x2="${mapX(gsR).toFixed(1)}" y2="${mapY(gsAlt).toFixed(1)}" stroke="#ffb838" stroke-width="1.3" stroke-dasharray="4 3" opacity="0.8"/>
    <path d="${path}" fill="none" stroke="#3fdcc5" stroke-width="2.1"/>
    <circle cx="${mapX(cur.downrange).toFixed(1)}" cy="${mapY(cur.alt).toFixed(1)}" r="4.2" fill="#eaf3f8" stroke="#3fdcc5" stroke-width="2"/>
    <g fill="#6d8799" font-family="ui-monospace,monospace" font-size="8.5">
      <text x="${ml - 5}" y="${mt + 4}" text-anchor="end">${Math.round(maxAlt)}m</text>
      <text x="${ml - 5}" y="${H - mb + 3}" text-anchor="end">0m</text>
      <text x="${ml}" y="${H - 5}">${Math.round(maxR)}m</text>
      <text x="${W - mr}" y="${H - 5}" text-anchor="end">PAD 0m</text>
    </g>
  `;
}

function renderDualProfileChart(svg, prof, cursorFrac, { keyA, keyB, colorA, colorB, unitA, maxFloorA = 10, maxFloorB = 1 }) {
  const W = 300;
  const H = 96;
  const ml = 34, mr = 12, mt = 10, mb = 18;
  const pw = W - ml - mr;
  const ph = H - mt - mb;
  if (!prof.length) return;

  const tMax = Math.max(1, prof[prof.length - 1].t);
  const valsA = prof.map((p) => Math.abs(p[keyA] ?? 0));
  const valsB = keyB ? prof.map((p) => Math.abs(p[keyB] ?? 0)) : [];
  const maxA = Math.max(maxFloorA, ...valsA) * 1.12;
  const maxB = keyB ? Math.max(maxFloorB, ...valsB) * 1.15 : 1;

  const mapX = (t) => ml + (t / tMax) * pw;
  const mapYA = (v) => mt + (1 - v / maxA) * ph;
  const mapYB = (v) => mt + (1 - v / maxB) * ph;

  const pathA = prof.map((p, i) => `${i === 0 ? 'M' : 'L'}${mapX(p.t).toFixed(1)},${mapYA(valsA[i]).toFixed(1)}`).join(' ');
  const pathB = keyB
    ? prof.map((p, i) => `${i === 0 ? 'M' : 'L'}${mapX(p.t).toFixed(1)},${mapYB(valsB[i]).toFixed(1)}`).join(' ')
    : '';

  const curIdx = THREE.MathUtils.clamp(Math.round(cursorFrac * (prof.length - 1)), 0, prof.length - 1);
  const curX = mapX(prof[curIdx].t).toFixed(1);

  svg.innerHTML = `
    <g stroke="#182a39" stroke-width="1">
      <line x1="${ml}" y1="${mt}" x2="${ml}" y2="${H - mb}"/>
      <line x1="${ml}" y1="${H - mb}" x2="${W - mr}" y2="${H - mb}"/>
      <line x1="${ml}" y1="${mt + ph * 0.5}" x2="${W - mr}" y2="${mt + ph * 0.5}" stroke-dasharray="3 3"/>
    </g>
    <path d="${pathA}" fill="none" stroke="${colorA}" stroke-width="2"/>
    ${pathB ? `<path d="${pathB}" fill="none" stroke="${colorB}" stroke-width="1.6" opacity="0.9"/>` : ''}
    <line x1="${curX}" y1="${mt}" x2="${curX}" y2="${H - mb}" stroke="#eaf3f8" stroke-width="1" stroke-dasharray="3 2" opacity="0.65"/>
    <circle cx="${curX}" cy="${mapYA(valsA[curIdx]).toFixed(1)}" r="3.6" fill="${colorA}" stroke="#060b11" stroke-width="1.2"/>
    <g fill="#6d8799" font-family="ui-monospace,monospace" font-size="8.5">
      <text x="${ml - 5}" y="${mt + 4}" text-anchor="end">${maxA.toFixed(maxA < 5 ? 1 : 0)}${unitA}</text>
      <text x="${ml - 5}" y="${H - mb + 3}" text-anchor="end">0</text>
      <text x="${ml}" y="${H - 4}">0s</text>
      <text x="${W - mr}" y="${H - 4}" text-anchor="end">${tMax.toFixed(1)}s</text>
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
    viewport: document.getElementById('mp-viewport'),
    backendBadge: document.getElementById('backend-badge'),
    backendLabel: document.getElementById('backend-label'),
    feasibilityPill: document.getElementById('feasibility-pill'),
    summaryVerdict: document.getElementById('summary-verdict'),
    rangeChip: document.getElementById('range-chip'),
    slX: document.getElementById('sl-x'),
    slY: document.getElementById('sl-y'),
    slAlt: document.getElementById('sl-alt'),
    slSpeed: document.getElementById('sl-speed'),
    slGlideslope: document.getElementById('sl-glideslope'),
    slWind: document.getElementById('sl-wind'),
    slFuel: document.getElementById('sl-fuel'),
    outX: document.getElementById('out-x'),
    outY: document.getElementById('out-y'),
    outAlt: document.getElementById('out-alt'),
    outSpeed: document.getElementById('out-speed'),
    outGlideslope: document.getElementById('out-glideslope'),
    outWind: document.getElementById('out-wind'),
    outFuel: document.getElementById('out-fuel'),
    planet: document.getElementById('mp-planet'),
    pad: document.getElementById('mp-pad'),
    material: document.getElementById('mp-material'),
    chkCone: document.getElementById('chk-cone'),
    chkVectors: document.getElementById('chk-vectors'),
    chkCutaway: document.getElementById('chk-cutaway'),
    btnOptimize: document.getElementById('btn-optimize'),
    btnLaunchTop: document.getElementById('btn-launch-top'),
    btnLaunchSim: document.getElementById('btn-launch-sim'),
    btnPlay: document.getElementById('btn-play'),
    playSpeed: document.getElementById('play-speed'),
    scrubber: document.getElementById('scrubber'),
    scrubTime: document.getElementById('scrub-time'),
    scrubState: document.getElementById('scrub-state'),
    hudTgo: document.getElementById('hud-tgo'),
    hudStatus: document.getElementById('hud-status'),
    hudSolverSrc: document.getElementById('hud-solver-src'),
    hudDv: document.getElementById('hud-dv'),
    hudFuelUsed: document.getElementById('hud-fuel-used'),
    hudMargin: document.getElementById('hud-margin'),
    hudPeakG: document.getElementById('hud-peak-g'),
    sDv: document.getElementById('s-dv'),
    sTof: document.getElementById('s-tof'),
    sBurn: document.getElementById('s-burn'),
    sMargin: document.getElementById('s-margin'),
    sG: document.getElementById('s-g'),
    sMaxq: document.getElementById('s-maxq'),
    sReservePct: document.getElementById('s-reserve-pct'),
    barReserve: document.getElementById('bar-reserve'),
    svgAltRange: document.getElementById('svg-alt-range'),
    svgVelTime: document.getElementById('svg-vel-time'),
    svgThrustG: document.getElementById('svg-thrust-g'),
    svgMaxq: document.getElementById('svg-maxq'),
  };

  // Three.js Scene using reusable @apogee/ui Phase 2 components
  const scene = new THREE.Scene();
  const camera = new THREE.PerspectiveCamera(46, 1, 0.2, 5500);
  camera.position.set(85, 65, 95);

  const { renderer, isWebGL } = await createViewportRenderer(el.viewport);
  const controls = new OrbitControls(camera, renderer.domElement);
  controls.enableDamping = true;
  controls.maxPolarAngle = Math.PI * 0.495;
  controls.target.set(12, 42, 0);

  const env = createLandingComplex(scene);
  if (isWebGL) env.attachPMREM(renderer);
  env.setScaleMode('v2');

  const rocket = createRealisticRocket({ materialPreset: 'al_li_2195' });
  scene.add(rocket.root);

  const particles = createParticleSystem(scene);
  particles.setScaleMode('v2');

  const vectors = createPhysicsVectors(scene);
  vectors.setScaleMode('v2');
  vectors.setOptions({ comCop: true, forces: true, trajectory: false, predictedTrajectory: true, glideSlope: true });

  // Detect live APOGEE guidance server
  let serverOnline = false;
  try {
    const res = await fetch('/api/health', { signal: AbortSignal.timeout(1200) });
    if (res.ok && (await res.json())?.ok) {
      serverOnline = true;
      el.backendBadge.classList.remove('offline');
      el.backendBadge.classList.add('online');
      el.backendLabel.textContent = 'G-FOLD Guidance API Online';
    }
  } catch { /* @apogee/ui G-FOLD solver active */ }

  let engineCluster = 3;
  let camMode = 'overview';
  let playing = true;
  let playFrac = 0;
  let solution = null;
  let apiTimer = null;

  // Apply default preset values so initial trajectory is cleanly feasible
  const initPreset = MISSION_PRESETS.earth_rtls;
  el.slX.value = String(initPreset.x);
  el.slY.value = String(initPreset.y);
  el.slAlt.value = String(initPreset.alt);
  el.slSpeed.value = String(initPreset.speed);
  el.slGlideslope.value = String(initPreset.glideslope);
  el.slWind.value = String(initPreset.wind);
  el.slFuel.value = String(initPreset.fuel);
  document.querySelectorAll('.seg-btn[data-cluster]').forEach((b) => b.classList.toggle('active', Number(b.dataset.cluster) === engineCluster));

  function readParams() {
    return {
      x_m: parseFloat(el.slX.value),
      y_m: parseFloat(el.slY.value),
      alt_m: parseFloat(el.slAlt.value),
      entry_speed_mps: parseFloat(el.slSpeed.value),
      glideslope_deg: parseFloat(el.slGlideslope.value),
      planet: el.planet.value,
      pad_mode: el.pad.value,
      wind_speed_mps: parseFloat(el.slWind.value),
      material_preset: el.material.value,
      engine_cluster: engineCluster,
      propellant_fraction: parseFloat(el.slFuel.value) / 100,
    };
  }

  function updateGlideSlopeCone(heightM, glideslopeDeg) {
    const h = Math.max(55, heightM * 1.15);
    const radius = h / Math.tan(THREE.MathUtils.degToRad(THREE.MathUtils.clamp(glideslopeDeg, 18, 80)));
    vectors.setGlideSlopeCone(el.chkCone.checked, radius, h);
  }

  function applySolution(params, sol) {
    solution = sol;
    vectors.setPredictedTrajectory(sol.points_m, { coordFrame: 'sim', color: 0xffb838, visible: true, showWaypoints: true });
    updateGlideSlopeCone(params.alt_m, params.glideslope_deg);

    env.setEnvironmentMode({
      planet: params.planet,
      padMode: params.pad_mode,
      timeOfDay: params.pad_mode === 'droneship' ? 'golden' : 'day',
    });
    particles.setPlanet(params.planet);
    particles.setPadMode?.(params.pad_mode);
    rocket.setMaterialPreset(params.material_preset);
    rocket.setEngineCluster(params.engine_cluster);

    const statusClass = sol.feasible ? 'feasible' : sol.marginal ? 'marginal' : 'infeasible';
    const statusText = sol.feasible ? 'FEASIBLE' : sol.marginal ? 'MARGINAL' : 'INFEASIBLE';
    el.feasibilityPill.className = `chip ${statusClass}`;
    el.feasibilityPill.textContent = statusText;
    el.summaryVerdict.className = `chip ${statusClass}`;
    el.summaryVerdict.textContent = sol.feasible ? 'GO FOR LAUNCH' : sol.marginal ? 'LOW MARGIN' : 'NO-GO';

    el.hudStatus.textContent = sol.feasible ? 'MINIMUM-FUEL SOLUTION' : 'CONSTRAINT VIOLATION';
    el.hudSolverSrc.textContent = sol.source ?? 'G-FOLD SOLVER';
    el.hudTgo.textContent = `T-GO ${sol.time_to_go_s.toFixed(1)} s`;
    el.hudDv.textContent = `${sol.est_delta_v_mps.toFixed(1)} m/s`;
    el.hudFuelUsed.textContent = `${Math.round(sol.est_fuel_kg)} kg`;
    el.hudMargin.textContent = `${sol.fuel_margin_pct.toFixed(1)}%`;
    el.hudPeakG.textContent = `${sol.max_g_load.toFixed(2)} g`;

    el.sDv.textContent = `${sol.est_delta_v_mps.toFixed(1)} m/s`;
    el.sTof.textContent = `${sol.time_to_go_s.toFixed(2)} s`;
    el.sBurn.textContent = `${Math.round(sol.est_fuel_kg)} kg`;
    el.sMargin.textContent = `${Math.round(sol.fuel_margin_kg)} kg (${sol.fuel_margin_pct.toFixed(0)}%)`;
    el.sG.textContent = `${sol.max_g_load.toFixed(2)} g`;
    el.sMaxq.textContent = `${(sol.max_q_pa / 1000).toFixed(2)} kPa`;

    const resPct = THREE.MathUtils.clamp(sol.fuel_margin_pct, 0, 100);
    el.sReservePct.textContent = `${Math.max(0, sol.fuel_margin_pct).toFixed(1)}%`;
    el.barReserve.style.width = `${resPct}%`;
    el.barReserve.className = 'bar-fill ' + (resPct > 20 ? 'emerald' : resPct > 6 ? 'amber' : 'crimson');

    if (camMode === 'overview') {
      const span = Math.max(params.alt_m, Math.hypot(params.x_m, params.y_m) * 1.4, 70);
      controls.target.set(params.x_m * 0.35, params.alt_m * 0.42, -params.y_m * 0.35);
      camera.position.set(controls.target.x + span * 0.85, params.alt_m * 0.62 + 12, controls.target.z + span * 0.92);
    }
    renderCharts();
  }

  function renderCharts() {
    if (!solution) return;
    const params = readParams();
    renderAltRangeChart(el.svgAltRange, solution, playFrac, params.glideslope_deg);
    renderDualProfileChart(el.svgVelTime, solution.profile, playFrac, {
      keyA: 'speed', keyB: 'vz', colorA: '#3fdcc5', colorB: '#3dd68c', unitA: 'm/s', maxFloorA: 15, maxFloorB: 15,
    });
    renderDualProfileChart(el.svgThrustG, solution.profile, playFrac, {
      keyA: 'thrust_kn', keyB: 'g_load', colorA: '#ff8a4c', colorB: '#9e8cff', unitA: 'kN', maxFloorA: 40, maxFloorB: 3,
    });
    renderDualProfileChart(el.svgMaxq, solution.profile, playFrac, {
      keyA: 'q_kpa', keyB: null, colorA: '#ff5d6c', colorB: null, unitA: 'kPa', maxFloorA: 0.5,
    });
  }

  function recomputeTrajectory() {
    const params = readParams();
    el.outX.textContent = `${params.x_m >= 0 ? '+' : ''}${Math.round(params.x_m)} m`;
    el.outY.textContent = `${params.y_m >= 0 ? '+' : ''}${Math.round(params.y_m)} m`;
    el.outAlt.textContent = `${Math.round(params.alt_m)} m`;
    el.outSpeed.textContent = `${params.entry_speed_mps.toFixed(1)} m/s`;
    el.outGlideslope.textContent = `${Math.round(params.glideslope_deg)}°`;
    el.outWind.textContent = `${params.wind_speed_mps.toFixed(1)} m/s`;
    el.outFuel.textContent = `${Math.round(params.propellant_fraction * 100)}%`;
    el.rangeChip.textContent = `${Math.hypot(params.x_m, params.y_m).toFixed(1)} m slant`;

    const localSol = solveClientGFOLD(params);
    applySolution(params, localSol);

    if (serverOnline) {
      clearTimeout(apiTimer);
      apiTimer = setTimeout(async () => {
        try {
          const res = await fetch('/api/guidance/trajectory', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({
              initial_pos_m: [params.x_m, params.y_m, params.alt_m],
              initial_vel_mps: [0, 0, -params.entry_speed_mps],
              planet: params.planet,
              pad_mode: params.pad_mode,
              material_preset: params.material_preset,
              engine_cluster: params.engine_cluster,
              propellant_fraction: params.propellant_fraction,
              wind_speed_mps: params.wind_speed_mps,
              glideslope_deg: params.glideslope_deg,
            }),
          });
          if (res.ok) {
            const data = await res.json();
            if (Array.isArray(data.points_m) && data.points_m.length > 2) {
              const merged = {
                ...localSol,
                source: 'SERVER G-FOLD API',
                points_m: data.points_m,
                time_to_go_s: data.time_to_go_s ?? localSol.time_to_go_s,
                est_fuel_kg: data.est_fuel_kg ?? localSol.est_fuel_kg,
                est_delta_v_mps: data.est_delta_v_mps ?? localSol.est_delta_v_mps,
                max_g_load: data.max_g_load ?? localSol.max_g_load,
                max_q_pa: data.max_q_pa ?? localSol.max_q_pa,
                feasible: data.feasible ?? localSol.feasible,
              };
              merged.fuel_margin_kg = merged.prop_initial_kg - merged.est_fuel_kg;
              merged.fuel_margin_pct = (merged.fuel_margin_kg / Math.max(1, merged.prop_initial_kg)) * 100;
              if (Array.isArray(data.profile) && data.profile.length === data.points_m.length) {
                merged.profile = data.profile.map((pt, idx) => ({
                  ...localSol.profile[Math.min(idx, localSol.profile.length - 1)],
                  t: pt.t ?? (idx / Math.max(1, data.profile.length - 1)) * merged.time_to_go_s,
                  pos: data.points_m[idx],
                  alt: pt.alt ?? Math.max(0, data.points_m[idx][2] + VEHICLE_DEFAULTS.foot_z_m),
                  downrange: Math.hypot(data.points_m[idx][0], data.points_m[idx][1]),
                  speed: pt.speed ?? 0,
                  vz: -(pt.speed ?? 0) * 0.85,
                  thrust_kn: pt.thrust_kn ?? 0,
                  throttle: THREE.MathUtils.clamp(((pt.thrust_kn ?? 0) * 1000) / merged.max_thrust_n, 0, 1),
                  g_load: pt.g_load ?? 1,
                  q_kpa: pt.q_kpa ?? 0,
                }));
              }
              applySolution(params, merged);
            }
          }
        } catch { /* keep client G-FOLD */ }
      }, 90);
    }
  }

  function launchInSimulator() {
    const p = readParams();
    const qs = new URLSearchParams({
      planet: p.planet,
      padMode: p.pad_mode,
      material: p.material_preset,
      cluster: String(p.engine_cluster),
      fuel: String(Math.round(p.propellant_fraction * 100)),
      alt: String(Math.round(p.alt_m)),
      x: String(Math.round(p.x_m)),
      y: String(Math.round(p.y_m)),
      wind: String(p.wind_speed_mps),
      policy: 'gfold',
    });
    const simEntry = getAppEntry('apogee');
    const baseHref = simEntry ? resolveAppHref(simEntry) : '/apogee/';
    window.location.href = `${baseHref}?${qs.toString()}`;
  }

  document.querySelectorAll('.preset-btn[data-preset]').forEach((btn) => {
    btn.addEventListener('click', () => {
      document.querySelectorAll('.preset-btn').forEach((b) => b.classList.remove('active'));
      btn.classList.add('active');
      const p = MISSION_PRESETS[btn.dataset.preset];
      if (!p) return;
      el.slX.value = String(p.x);
      el.slY.value = String(p.y);
      el.slAlt.value = String(p.alt);
      el.slSpeed.value = String(p.speed);
      el.slGlideslope.value = String(p.glideslope);
      el.planet.value = p.planet;
      el.pad.value = p.pad;
      el.slWind.value = String(p.wind);
      el.material.value = p.material;
      el.slFuel.value = String(p.fuel);
      engineCluster = p.cluster;
      document.querySelectorAll('.seg-btn[data-cluster]').forEach((b) => b.classList.toggle('active', Number(b.dataset.cluster) === engineCluster));
      recomputeTrajectory();
    });
  });

  document.querySelectorAll('.seg-btn[data-cluster]').forEach((btn) => {
    btn.addEventListener('click', () => {
      engineCluster = Number(btn.dataset.cluster);
      document.querySelectorAll('.seg-btn[data-cluster]').forEach((b) => b.classList.toggle('active', b === btn));
      recomputeTrajectory();
    });
  });

  document.querySelectorAll('.cam-pill[data-cam]').forEach((btn) => {
    btn.addEventListener('click', () => {
      camMode = btn.dataset.cam;
      document.querySelectorAll('.cam-pill').forEach((b) => b.classList.toggle('active', b === btn));
    });
  });

  [el.slX, el.slY, el.slAlt, el.slSpeed, el.slGlideslope, el.slWind, el.slFuel, el.planet, el.pad, el.material].forEach((c) => {
    c.addEventListener('input', recomputeTrajectory);
    c.addEventListener('change', recomputeTrajectory);
  });

  el.chkCone.addEventListener('change', () => updateGlideSlopeCone(parseFloat(el.slAlt.value), parseFloat(el.slGlideslope.value)));
  el.chkVectors.addEventListener('change', () => vectors.setOptions({ comCop: el.chkVectors.checked, forces: el.chkVectors.checked }));
  el.chkCutaway.addEventListener('change', () => rocket.setCutaway(el.chkCutaway.checked));
  el.btnOptimize.addEventListener('click', recomputeTrajectory);
  el.btnLaunchTop.addEventListener('click', launchInSimulator);
  el.btnLaunchSim.addEventListener('click', launchInSimulator);

  el.btnPlay.addEventListener('click', () => {
    playing = !playing;
    el.btnPlay.textContent = playing ? 'Pause' : 'Play';
  });

  el.scrubber.addEventListener('input', () => {
    playing = false;
    el.btnPlay.textContent = 'Play';
    playFrac = Number(el.scrubber.value) / 1000;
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

  recomputeTrajectory();

  const _nozzlePos = new THREE.Vector3();
  const _exhaustDir = new THREE.Vector3();
  const _windVec = new THREE.Vector3();
  const _velVec = new THREE.Vector3();

  let lastTs = performance.now();
  let chartTick = 0;

  function animate(now) {
    requestAnimationFrame(animate);
    const dt = Math.max(0, Math.min(0.05, (now - lastTs) / 1000));
    lastTs = now;

    if (solution && solution.profile.length > 1) {
      const speed = parseFloat(el.playSpeed.value) || 1;
      if (playing) {
        playFrac = (playFrac + (dt * speed) / Math.max(4, solution.time_to_go_s)) % 1.0;
        if (playFrac < 0) playFrac = 0;
        el.scrubber.value = String(Math.round(playFrac * 1000));
      }

      const maxIdx = solution.profile.length - 1;
      const fIdx = THREE.MathUtils.clamp(playFrac, 0, 1) * maxIdx;
      const i0 = THREE.MathUtils.clamp(Math.floor(fIdx), 0, maxIdx);
      const i1 = Math.min(maxIdx, i0 + 1);
      const a = fIdx - i0;
      const p0 = solution.profile[i0];
      const p1 = solution.profile[i1];

      const x = THREE.MathUtils.lerp(p0.pos[0], p1.pos[0], a);
      const y = THREE.MathUtils.lerp(p0.pos[1], p1.pos[1], a);
      const z = THREE.MathUtils.lerp(p0.pos[2], p1.pos[2], a);
      const posThree = new THREE.Vector3(x, z, -y);
      rocket.root.position.copy(posThree);

      if (p0.quat) {
        const [qw, qi, qj, qk] = p0.quat;
        rocket.root.quaternion.set(qi, qk, -qj, qw).normalize();
      }

      const throttle = THREE.MathUtils.lerp(p0.throttle, p1.throttle, a);
      const alt = THREE.MathUtils.lerp(p0.alt, p1.alt, a);
      const propFrac = THREE.MathUtils.lerp(p0.prop_frac ?? 0.5, p1.prop_frac ?? 0.5, a);
      const tCur = THREE.MathUtils.lerp(p0.t, p1.t, a);
      const legDeploy = alt < 28 ? THREE.MathUtils.clamp((28 - alt) / 14, 0, 1) : 0;

      rocket.updateActuators({
        gimbalRad: [0, 0],
        nozzleTempK: 340 + throttle * 1750,
        legDeploy,
        loxFraction: propFrac,
        fuelFraction: propFrac,
        rcsTorque: [0, 0, 0],
        timeS: tCur,
      });

      const nozzle = rocket.getNozzleWorldTransform(_nozzlePos, _exhaustDir);
      const windMps = parseFloat(el.slWind.value);
      _windVec.set(windMps, 0, 0);
      _velVec.set(0, p0.vz ?? -5, 0);

      env.update({ windThree: _windVec, timeS: tCur, exhaustPos: nozzle.position, throttle, rocketPos: posThree, padPose: p0.pad ?? null });
      particles.step({
        dt,
        timeS: tCur,
        nozzlePos: nozzle.position,
        exhaustDir: nozzle.exhaustDir,
        nozzleExitRadius: nozzle.exitRadius,
        rocketPos: posThree,
        rocketVel: _velVec,
        rocketGroup: rocket.root,
        rcsPods: rocket.rcsPods,
        throttle,
        airDensity: el.planet.value === 'moon' ? 0 : el.planet.value === 'mars' ? 0.02 : 1.225,
        windThree: _windVec,
        rcsTorque: [0, 0, 0],
        padY: p0.pad?.position_m?.[2] ?? 0,
        padMode: el.pad.value,
      });

      const td = p0.thrustDir ?? [0, 0, 1];
      const thrustN = throttle * solution.max_thrust_n;
      vectors.update({
        rocketGroup: rocket.root,
        nozzlePos: nozzle.position,
        physics: {
          com_body_m: [0, 0, -0.4],
          cop_body_m: [0, 0, 1.65],
          thrust_n: thrustN,
          thrust_vector_world_n: [td[0] * thrustN, td[1] * thrustN, td[2] * thrustN],
          drag_world_n: [0, 0, p0.q_kpa * 800],
          wind_world_mps: [windMps, 0, 0],
        },
      });

      if (camMode === 'chase') {
        camera.position.lerp(posThree.clone().add(new THREE.Vector3(24, 9, 26)), 0.1);
        controls.target.lerp(posThree, 0.16);
      } else if (camMode === 'pad') {
        camera.position.lerp(new THREE.Vector3(26, 4.5, 28), 0.1);
        controls.target.lerp(posThree, 0.16);
      }

      el.scrubTime.textContent = `T+ ${tCur.toFixed(2)} s / ${solution.time_to_go_s.toFixed(2)} s`;
      el.scrubState.textContent = `ALT ${alt.toFixed(1)} m · V ${p0.speed.toFixed(1)} m/s · THR ${p0.thrust_kn.toFixed(1)} kN`;

      if (++chartTick % 3 === 0) renderCharts();
    }

    controls.update();
    renderer.render(scene, camera);
  }

  requestAnimationFrame(animate);
}

boot();
