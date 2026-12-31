import * as THREE from 'three';
import { OrbitControls } from './OrbitControls.js';
import {
  APP_CATALOG,
  SCENARIO_PRESETS,
  VEHICLE_DEFAULTS,
  analyzeFlightRecording,
  createLandingComplex,
  createLiveSimulation,
  createParticleSystem,
  createPhysicsVectors,
  createRealisticRocket,
  exportRecordingCsv,
  renderDeltaVWaterfall,
  renderMonteCarloEllipse,
  renderStripChart,
  resolveAppHref,
  runMonteCarloClient,
} from '@apogee/ui';

function configureAppSwitcher() {
  const byId = Object.fromEntries(APP_CATALOG.map((a) => [a.id, a]));
  document.querySelectorAll('.app-switcher a[data-app]').forEach((a) => {
    const entry = byId[a.dataset.app];
    if (entry) a.href = resolveAppHref(entry);
  });
}

function quatTiltDeg(qWxyz) {
  const [, x, y] = qWxyz ?? [1, 0, 0, 0];
  const upZ = THREE.MathUtils.clamp(1 - 2 * (x * x + y * y), -1, 1);
  return THREE.MathUtils.radToDeg(Math.acos(upZ));
}

function renderHistogram(svgEl, values, { color = '#3fd8f4', bins = 8, unit = '' } = {}) {
  if (!svgEl || !values.length) return;
  const w = 340;
  const h = 104;
  const padL = 26;
  const padR = 10;
  const padT = 12;
  const padB = 20;
  const pw = w - padL - padR;
  const ph = h - padT - padB;
  const lo = Math.min(...values);
  const hi = Math.max(lo + 1e-3, Math.max(...values));
  const counts = new Array(bins).fill(0);
  for (const v of values) {
    const idx = Math.min(bins - 1, Math.floor(((v - lo) / (hi - lo)) * bins));
    counts[idx]++;
  }
  const maxC = Math.max(1, ...counts);
  const bw = pw / bins;

  const bars = counts.map((c, i) => {
    const bh = (c / maxC) * ph;
    const x = padL + i * bw + 2;
    const y = padT + ph - bh;
    return `<rect x="${x.toFixed(1)}" y="${y.toFixed(1)}" width="${Math.max(4, bw - 4).toFixed(1)}" height="${bh.toFixed(1)}" rx="2" fill="${color}" fill-opacity="0.82"/>
      ${c > 0 ? `<text x="${(x + (bw - 4) * 0.5).toFixed(1)}" y="${Math.max(10, y - 3).toFixed(1)}" text-anchor="middle" fill="#dceaf4" font-size="8.5" font-family="monospace">${c}</text>` : ''}`;
  }).join('');

  svgEl.setAttribute('viewBox', `0 0 ${w} ${h}`);
  svgEl.innerHTML = `
    <line x1="${padL}" y1="${padT + ph}" x2="${w - padR}" y2="${padT + ph}" stroke="#274054"/>
    ${bars}
    <text x="${padL}" y="${h - 5}" fill="#7f99ac" font-size="8.5" font-family="monospace">${lo.toFixed(1)}${unit}</text>
    <text x="${w - padR}" y="${h - 5}" text-anchor="end" fill="#7f99ac" font-size="8.5" font-family="monospace">${hi.toFixed(1)}${unit}</text>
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
    viewport: document.getElementById('viewport'),
    backendBadge: document.getElementById('backend-badge'),
    backendLabel: document.getElementById('backend-label'),
    tabFdr: document.getElementById('tab-fdr'),
    tabMc: document.getElementById('tab-mc'),
    ctrlFdr: document.getElementById('ctrl-panel-fdr'),
    ctrlMc: document.getElementById('ctrl-panel-mc'),
    vizFdr: document.getElementById('viz-panel-fdr'),
    vizMc: document.getElementById('viz-panel-mc'),
    fdrScenario: document.getElementById('fdr-scenario'),
    fdrPolicy: document.getElementById('fdr-policy'),
    fdrSampleCount: document.getElementById('fdr-sample-count'),
    btnRunFdr: document.getElementById('btn-run-fdr'),
    btnImportJson: document.getElementById('btn-import-json'),
    fileJson: document.getElementById('file-json'),
    btnExportCsv: document.getElementById('btn-export-csv'),
    btnExportJson: document.getElementById('btn-export-json'),
    fdrOutcomePill: document.getElementById('fdr-outcome-pill'),
    gradeBadge: document.getElementById('grade-badge'),
    gradeScoreVal: document.getElementById('grade-score-val'),
    gradeSub: document.getElementById('grade-sub'),
    dvTotalChip: document.getElementById('dv-total-chip'),
    svgDvWaterfall: document.getElementById('svg-dv-waterfall'),
    massOkChip: document.getElementById('mass-ok-chip'),
    auMass: document.getElementById('au-mass'),
    auDisc: document.getElementById('au-disc'),
    auGq: document.getElementById('au-gq'),
    auTemp: document.getElementById('au-temp'),
    auStress: document.getElementById('au-stress'),
    auTd: document.getElementById('au-td'),
    auEkfPos: document.getElementById('au-ekf-pos'),
    auGpsOut: document.getElementById('au-gps-out'),
    anomCount: document.getElementById('anom-count'),
    anomalyList: document.getElementById('anomaly-list'),
    stripCh1: document.getElementById('strip-ch1'),
    stripCh2: document.getElementById('strip-ch2'),
    stripCh3: document.getElementById('strip-ch3'),
    stripCh4: document.getElementById('strip-ch4'),
    mcPolicy: document.getElementById('mc-policy'),
    mcScenario: document.getElementById('mc-scenario'),
    mcStatusChip: document.getElementById('mc-status-chip'),
    btnRunMc: document.getElementById('btn-run-mc'),
    mcRateChip: document.getElementById('mc-rate-chip'),
    mcCep50: document.getElementById('mc-cep50'),
    mcCep90: document.getElementById('mc-cep90'),
    mcEllA: document.getElementById('mc-ell-a'),
    mcEllB: document.getElementById('mc-ell-b'),
    mcFuelP: document.getElementById('mc-fuel-p'),
    mcVzP: document.getElementById('mc-vz-p'),
    mcFailureBody: document.getElementById('mc-failure-body'),
    mcTrialsBody: document.getElementById('mc-trials-body'),
    mcSelTrial: document.getElementById('mc-sel-trial'),
    svgMcBullseye: document.getElementById('svg-mc-bullseye'),
    svgHistFuel: document.getElementById('svg-hist-fuel'),
    svgHistVz: document.getElementById('svg-hist-vz'),
    vpEyebrow: document.getElementById('vp-eyebrow'),
    vpTitle: document.getElementById('vp-title'),
    vpSub1: document.getElementById('vp-sub1'),
    vpSub2: document.getElementById('vp-sub2'),
    btnVpPlay: document.getElementById('btn-vp-play'),
    btnVpEkf: document.getElementById('btn-vp-ekf'),
    scrubber: document.getElementById('scrubber'),
    scrubLabel: document.getElementById('scrub-label'),
    scrubTime: document.getElementById('scrub-time'),
  };

  let serverOnline = false;
  try {
    const res = await fetch('/api/health', { signal: AbortSignal.timeout(1000) });
    if (res.ok) {
      serverOnline = true;
      el.backendBadge.classList.remove('offline');
      el.backendBadge.classList.add('online');
      el.backendLabel.textContent = 'Forensics API Live';
    }
  } catch { /* Offline client forensics & MC engine */ }

  // 3D Synced Replay Viewport
  const scene = new THREE.Scene();
  const camera = new THREE.PerspectiveCamera(46, 1, 0.2, 4500);
  camera.position.set(34, 24, 38);

  const { renderer, isWebGL } = await createViewportRenderer(el.viewport);
  const controls = new OrbitControls(camera, renderer.domElement);
  controls.enableDamping = true;
  controls.maxPolarAngle = Math.PI * 0.495;
  controls.target.set(0, 14, 0);

  const env = createLandingComplex(scene);
  if (isWebGL) env.attachPMREM(renderer);
  env.setScaleMode('v2');
  env.setEnvironmentMode({ planet: 'earth', padMode: 'fixed', timeOfDay: 'day' });

  const rocket = createRealisticRocket({ materialPreset: 'al_li_2195' });
  scene.add(rocket.root);

  const particles = createParticleSystem(scene);
  particles.setScaleMode('v2');

  const vectors = createPhysicsVectors(scene);
  vectors.setScaleMode('v2');
  vectors.setOptions({ comCop: false, forces: false, trajectory: true, predictedTrajectory: false, glideSlope: false, ekf: true });

  // Monte Carlo scatter pad markers in 3D
  const mcMarkersGroup = new THREE.Group();
  mcMarkersGroup.name = 'mc_pad_markers';
  scene.add(mcMarkersGroup);

  let activeTab = 'fdr';
  let currentRecording = null;
  let currentReport = null;
  let currentMcResult = null;
  let selectedTrialIdx = -1;
  let mcTrialCount = 12;
  let playing = true;
  let showEkf = true;
  let replayIdx = 0;
  let fdrSeries = null;

  function switchTab(tab) {
    activeTab = tab;
    const isFdr = tab === 'fdr';
    el.tabFdr.classList.toggle('active', isFdr);
    el.tabFdr.setAttribute('aria-selected', String(isFdr));
    el.tabMc.classList.toggle('active', !isFdr);
    el.tabMc.setAttribute('aria-selected', String(!isFdr));
    el.ctrlFdr.hidden = !isFdr;
    el.vizFdr.hidden = !isFdr;
    el.ctrlMc.hidden = isFdr;
    el.vizMc.hidden = isFdr;
    mcMarkersGroup.visible = !isFdr;

    if (!isFdr && !currentMcResult) {
      runMonteCarloSweep();
    }
  }

  function extractFdrSeries(recording) {
    const samples = recording?.samples ?? [];
    const times = [];
    const alts = [];
    const vzs = [];
    const tilts = [];
    const gimbals = [];
    const thrusts = [];
    const fuels = [];
    const ekfErrs = [];
    const gloads = [];
    const footZ = recording?.vehicle?.foot_z_m ?? VEHICLE_DEFAULTS.foot_z_m;

    for (let i = 0; i < samples.length; i++) {
      const s = samples[i];
      const t = Number(s.time_s ?? i * 0.05);
      const pos = s.rocket?.position_m ?? [0, 0, 0];
      const p = s.physics ?? {};
      times.push(t);
      alts.push(Math.max(0, pos[2] + footZ));
      let vz = 0;
      if (i > 0) {
        const prev = samples[i - 1];
        const dt = Math.max(1e-4, t - Number(prev.time_s ?? (i - 1) * 0.05));
        vz = (pos[2] - (prev.rocket?.position_m?.[2] ?? pos[2])) / dt;
      }
      vzs.push(vz);
      tilts.push(quatTiltDeg(s.rocket?.orientation_wxyz));
      const gRad = Array.isArray(p.gimbal_rad) ? Math.hypot(p.gimbal_rad[0] || 0, p.gimbal_rad[1] || 0) : 0;
      gimbals.push(THREE.MathUtils.radToDeg(gRad));
      thrusts.push((p.thrust_n ?? 0) / 1000);
      fuels.push((p.propellant_fraction ?? 0) * 100);
      ekfErrs.push(p.ekf_pos_error_m ?? 0);
      gloads.push(p.g_load ?? 1.0);
    }
    return { times, alts, vzs, tilts, gimbals, thrusts, fuels, ekfErrs, gloads };
  }

  function renderFdrCharts(currentTimeS = null) {
    if (!fdrSeries) return;
    const anomalies = currentReport?.anomalies ?? [];
    renderStripChart(el.stripCh1, [
      { label: 'Alt (m)', values: fdrSeries.alts, color: '#3fd8f4' },
      { label: 'Vz (m/s)', values: fdrSeries.vzs, color: '#ff8a4c' },
    ], { times: fdrSeries.times, currentTimeS, anomalies, unit: 'm | m/s' });

    renderStripChart(el.stripCh2, [
      { label: 'Tilt (°)', values: fdrSeries.tilts, color: '#38e0a8' },
      { label: 'Gimbal (°)', values: fdrSeries.gimbals, color: '#ffb838' },
    ], { times: fdrSeries.times, currentTimeS, anomalies, unit: 'deg' });

    renderStripChart(el.stripCh3, [
      { label: 'Thrust (kN)', values: fdrSeries.thrusts, color: '#ff7a3d' },
      { label: 'Fuel (%)', values: fdrSeries.fuels, color: '#5ef2c8' },
    ], { times: fdrSeries.times, currentTimeS, anomalies, unit: 'kN | %' });

    renderStripChart(el.stripCh4, [
      { label: 'EKF Err (m)', values: fdrSeries.ekfErrs, color: '#9b8aff' },
      { label: 'G-Load (g)', values: fdrSeries.gloads, color: '#3fd8f4' },
    ], { times: fdrSeries.times, currentTimeS, anomalies, unit: 'm | g' });
  }

  function applyForensicsReport(report, recording) {
    currentReport = report;
    currentRecording = recording;
    fdrSeries = extractFdrSeries(recording);
    replayIdx = 0;

    const samples = recording.samples ?? [];
    el.fdrSampleCount.textContent = `${samples.length} pts`;
    const grade = report.grade ?? 'C';
    el.gradeBadge.textContent = grade;
    el.gradeBadge.className = 'grade-badge ' + (grade.startsWith('A') ? 'grade-a' : grade === 'B' ? 'grade-b' : grade === 'C' ? 'grade-c' : 'grade-f');
    el.gradeScoreVal.textContent = String(Math.round(report.score ?? 0));
    el.gradeSub.textContent = `Duration ${(report.duration_s ?? 0).toFixed(2)} s · ${samples.length} samples`;

    const outcome = (report.outcome ?? 'unknown').toUpperCase();
    el.fdrOutcomePill.textContent = outcome;
    el.fdrOutcomePill.className = 'chip ' + (outcome === 'LANDED' ? 'ok' : outcome === 'CRASHED' ? 'bad' : 'warn');

    const dv = report.delta_v ?? {};
    el.dvTotalChip.textContent = `${Math.round(dv.total_expended_mps ?? 0)} m/s`;
    renderDeltaVWaterfall(el.svgDvWaterfall, dv);

    const ma = report.mass_audit ?? {};
    const envM = report.envelope ?? {};
    const ekf = report.ekf ?? {};

    el.massOkChip.className = 'chip ' + (ma.monotonic_ok !== false && (ma.discrepancy_pct ?? 0) < 15 ? 'ok' : 'warn');
    el.massOkChip.textContent = ma.monotonic_ok !== false ? 'CONSERVED' : 'CHECK MASS';

    el.auMass.textContent = `${Math.round(ma.recorded_delta_m_kg ?? 0)} kg`;
    el.auDisc.textContent = `${(ma.discrepancy_pct ?? 0).toFixed(1)}%`;
    el.auGq.textContent = `${(envM.peak_g_load ?? 0).toFixed(2)}g / ${((envM.max_q_pa ?? 0) / 1000).toFixed(1)}kPa`;
    el.auTemp.textContent = `${Math.round(envM.peak_nozzle_temp_k ?? 300)}K / ${Math.round(envM.peak_hull_temp_k ?? 300)}K`;
    el.auStress.textContent = `${((envM.peak_stress_ratio ?? 0) * 100).toFixed(0)}% / ${Math.round((envM.peak_slosh_m ?? 0) * 1000)}mm`;
    el.auTd.textContent = `${(envM.touchdown_error_m ?? 0).toFixed(2)}m / ${(envM.touchdown_speed_mps ?? 0).toFixed(2)}m/s`;
    el.auEkfPos.textContent = ekf.has_ekf ? `${(ekf.pos_rmse_m ?? 0).toFixed(2)} m` : 'N/A (Truth)';
    el.auGpsOut.textContent = ekf.has_ekf ? `${(ekf.gps_blackout_s ?? 0).toFixed(1)} s` : '0.0 s';

    const anoms = report.anomalies ?? [];
    el.anomCount.textContent = `${anoms.length} FLAG${anoms.length === 1 ? '' : 'S'}`;
    if (!anoms.length) {
      el.anomalyList.innerHTML = '<div class="anom-desc" style="padding:4px 2px">No flight anomalies detected — nominal trajectory &amp; loads.</div>';
    } else {
      el.anomalyList.innerHTML = anoms.map((a, idx) => `
        <button class="anom-item ${a.severity || 'medium'}" data-anom-idx="${idx}">
          <div class="anom-head"><span>${(a.code || 'ANOMALY').toUpperCase()}</span><span>T+ ${(a.time_s ?? 0).toFixed(2)}s</span></div>
          <div class="anom-desc">${a.detail || ''}</div>
        </button>
      `).join('');
      el.anomalyList.querySelectorAll('.anom-item').forEach((btn) => {
        btn.addEventListener('click', () => {
          const anom = anoms[Number(btn.dataset.anomIdx)];
          if (!anom || !samples.length) return;
          const targetIdx = samples.findIndex((s) => (s.time_s ?? 0) >= (anom.time_s ?? 0));
          replayIdx = targetIdx >= 0 ? targetIdx : 0;
          playing = false;
          el.btnVpPlay.textContent = 'Play';
          applyReplayFrame(replayIdx, 0.016);
        });
      });
    }

    // Configure 3D scene for this flight
    const envMeta = recording.environment ?? {};
    const vehMeta = recording.vehicle ?? {};
    env.setEnvironmentMode({
      planet: envMeta.planet ?? 'earth',
      padMode: envMeta.pad_mode ?? 'fixed',
      timeOfDay: 'day',
    });
    rocket.setMaterialPreset(vehMeta.material_preset ?? 'al_li_2195');
    rocket.setEngineCluster(vehMeta.engine_count ?? 1);
    rocket.setPropellantType(vehMeta.propellant_type ?? 'kerolox');
    particles.setPropellantType(vehMeta.propellant_type ?? 'kerolox');
    particles.reset();

    vectors.setTrajectoryFromFrames(
      samples.map((s) => ({
        time: s.time_s ?? 0,
        position: new THREE.Vector3(s.rocket.position_m[0], s.rocket.position_m[2], -s.rocket.position_m[1]),
      })),
    );
    vectors.setPredictedTrajectory([], { visible: false });
    renderFdrCharts(samples[0]?.time_s ?? 0);
    applyReplayFrame(0, 0.016);
  }

  async function analyzeAndLoadRecording(recording) {
    let report = analyzeFlightRecording(recording);
    if (serverOnline) {
      try {
        const res = await fetch('/api/forensics/analyze', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify(recording),
        });
        if (res.ok) {
          const srv = await res.json();
          if (srv?.grade && srv?.delta_v) report = srv;
        }
      } catch { /* keep client forensics report */ }
    }
    applyForensicsReport(report, recording);
  }

  async function runFreshFlightAndAudit() {
    const scen = el.fdrScenario.value;
    const policy = el.fdrPolicy.value;
    let simCfg = { ...SCENARIO_PRESETS.nominal, use_ekf: true, policy, seed: 42 };
    let blackoutAtS = null;

    if (scen === 'gps_blackout') {
      simCfg = { ...SCENARIO_PRESETS.nominal, wind_speed_mps: 7.5, turbulence: 0.4, use_ekf: true, policy, seed: 84 };
      blackoutAtS = 2.0;
    } else if (scen === 'engine_out') {
      simCfg = { ...SCENARIO_PRESETS.engine_out, use_ekf: true, policy, seed: 55 };
    } else if (scen === 'droneship') {
      simCfg = { ...SCENARIO_PRESETS.droneship, use_ekf: true, policy, seed: 63 };
    } else if (scen === 'crosswind') {
      simCfg = { ...SCENARIO_PRESETS.crosswind, propellant_type: 'methalox', use_ekf: true, policy, seed: 71 };
    }

    const sim = createLiveSimulation(simCfg);
    let blackoutInjected = false;
    for (let i = 0; i < 820; i++) {
      const r = sim.step(0.05, policy);
      if (blackoutAtS !== null && !blackoutInjected && sim.getState().time >= blackoutAtS) {
        blackoutInjected = true;
        sim.injectFault('gps_blackout');
      }
      if (blackoutInjected && sim.getState().time >= blackoutAtS + 3.2) {
        sim.injectFault('restore');
        blackoutAtS = null;
      }
      if (r.done) break;
    }
    const recording = sim.exportRecordingV2();
    await analyzeAndLoadRecording(recording);
  }

  function renderMc3DMarkers(mcResult) {
    while (mcMarkersGroup.children.length > 0) {
      const ch = mcMarkersGroup.children[0];
      mcMarkersGroup.remove(ch);
      ch.geometry?.dispose?.();
    }
    const runs = mcResult?.runs ?? [];
    runs.forEach((r, idx) => {
      const color = r.outcome === 'landed' ? 0x38e0a8 : r.outcome === 'crashed' ? 0xff5647 : 0xffb838;
      const dot = new THREE.Mesh(
        new THREE.CylinderGeometry(idx === selectedTrialIdx ? 0.65 : 0.38, idx === selectedTrialIdx ? 0.65 : 0.38, 0.28, 12),
        new THREE.MeshBasicMaterial({ color }),
      );
      dot.position.set(r.x_m || 0, 0.16, -(r.y_m || 0));
      mcMarkersGroup.add(dot);
    });
  }

  function previewMcTrial(idx) {
    if (!currentMcResult || !currentMcResult.runs?.[idx]) return;
    selectedTrialIdx = idx;
    const run = currentMcResult.runs[idx];
    el.mcSelTrial.textContent = `TRIAL #${idx + 1} · ${(run.outcome || '').toUpperCase()}`;
    renderMonteCarloEllipse(el.svgMcBullseye, currentMcResult, { selectedIndex: idx });
    bindBullseyeClicks();
    renderMc3DMarkers(currentMcResult);

    el.mcTrialsBody.querySelectorAll('tr').forEach((tr) => {
      tr.classList.toggle('selected', Number(tr.dataset.runIdx) === idx);
    });

    if (Array.isArray(run.trail_sim) && run.trail_sim.length >= 2) {
      vectors.setPredictedTrajectory(run.trail_sim, {
        coordFrame: 'sim',
        color: run.outcome === 'landed' ? 0x38e0a8 : 0xff5647,
        visible: true,
      });
      const last = run.trail_sim.at(-1);
      rocket.root.position.set(last[0], Math.max(7.2, last[2]), -last[1]);
      rocket.root.quaternion.identity();
      controls.target.set(last[0] * 0.5, 6, -last[1] * 0.5);
    }

    el.vpEyebrow.textContent = `MONTE CARLO TRIAL #${idx + 1} (SEED ${run.seed})`;
    el.vpTitle.textContent = `${(run.outcome || '').toUpperCase()} · ${run.error_m.toFixed(2)} m`;
    el.vpSub1.textContent = `FUEL ${run.fuel_pct.toFixed(1)}%`;
    el.vpSub2.textContent = `TD Vz ${run.vz_mps.toFixed(2)} m/s`;
  }

  function bindBullseyeClicks() {
    el.svgMcBullseye.querySelectorAll('.mc-dot').forEach((dot) => {
      dot.addEventListener('click', () => previewMcTrial(Number(dot.dataset.runIdx)));
    });
  }

  function applyMonteCarloResult(mc) {
    const runs = Array.isArray(mc.runs) ? mc.runs : Array.isArray(mc.trials) ? mc.trials : [];
    const normalizedMc = { ...mc, runs, n_trials: mc.n_trials ?? mc.num_trials ?? runs.length };
    currentMcResult = normalizedMc;
    selectedTrialIdx = 0;
    const ratePct = (normalizedMc.landing_rate ?? 0) * 100;
    el.mcStatusChip.textContent = `${normalizedMc.n_trials} RUNS`;
    el.mcRateChip.textContent = `${ratePct.toFixed(0)}% LANDED`;
    el.mcRateChip.className = 'chip ' + (ratePct >= 85 ? 'ok' : ratePct >= 60 ? 'warn' : 'bad');

    el.mcCep50.textContent = `${(normalizedMc.cep50_m ?? 0).toFixed(2)} m`;
    el.mcCep90.textContent = `${(normalizedMc.cep90_m ?? 0).toFixed(2)} m`;
    el.mcEllA.textContent = `${(normalizedMc.error_ellipse_95?.semi_major_m ?? 0).toFixed(2)} m`;
    el.mcEllB.textContent = `${(normalizedMc.error_ellipse_95?.semi_minor_m ?? 0).toFixed(2)} m`;
    el.mcFuelP.textContent = `${(normalizedMc.fuel_percentiles?.p10 ?? 0).toFixed(0)}% / ${(normalizedMc.fuel_percentiles?.p50 ?? 0).toFixed(0)}%`;
    const vzStats = normalizedMc.touchdown_speed_mps ?? normalizedMc.touchdown_vz_stats ?? {};
    el.mcVzP.textContent = `${(vzStats.mean ?? 0).toFixed(2)} / ${(vzStats.p90 ?? 0).toFixed(2)}`;

    renderMonteCarloEllipse(el.svgMcBullseye, normalizedMc, { selectedIndex: 0 });
    bindBullseyeClicks();

    renderHistogram(el.svgHistFuel, runs.map((r) => r.fuel_pct ?? 0), { color: '#38e0a8', bins: 7, unit: '%' });
    renderHistogram(el.svgHistVz, runs.map((r) => r.vz_mps ?? 0), { color: '#ff8a4c', bins: 7, unit: 'm/s' });

    const tax = normalizedMc.failure_taxonomy ?? {};
    const failEntries = Object.entries(tax).sort((a, b) => b[1] - a[1]);
    if (!failEntries.length) {
      el.mcFailureBody.innerHTML = '<tr><td colspan="3" class="muted">Zero failures — 100% mission success!</td></tr>';
    } else {
      el.mcFailureBody.innerHTML = failEntries.map(([cause, count]) =>
        `<tr><td>${cause.replace(/_/g, ' ')}</td><td>${count}</td><td>${((count / Math.max(1, runs.length)) * 100).toFixed(0)}%</td></tr>`
      ).join('');
    }

    el.mcTrialsBody.innerHTML = runs.map((r, i) => `
      <tr data-run-idx="${i}" class="${i === 0 ? 'selected' : ''}">
        <td>#${i + 1}</td>
        <td style="color:${r.outcome === 'landed' ? '#38e0a8' : '#ff5647'}">${r.outcome}</td>
        <td>${(r.error_m ?? 0).toFixed(2)}m</td>
        <td>${(r.fuel_pct ?? 0).toFixed(0)}%</td>
        <td>${(r.vz_mps ?? 0).toFixed(2)}</td>
      </tr>
    `).join('');
    el.mcTrialsBody.querySelectorAll('tr').forEach((tr) => {
      tr.addEventListener('click', () => previewMcTrial(Number(tr.dataset.runIdx)));
    });

    env.setEnvironmentMode({
      planet: 'earth',
      padMode: (normalizedMc.scenario ?? normalizedMc.config?.scenario) === 'droneship' ? 'droneship' : 'fixed',
      timeOfDay: 'day',
    });
    renderMc3DMarkers(normalizedMc);
    if (runs.length) previewMcTrial(0);
  }

  async function runMonteCarloSweep() {
    el.mcStatusChip.textContent = 'RUNNING...';
    const payload = {
      policy: el.mcPolicy.value,
      scenario: el.mcScenario.value,
      n_trials: mcTrialCount,
      num_trials: mcTrialCount,
      seed: 1000,
    };
    let result = null;
    if (serverOnline) {
      try {
        const res = await fetch('/api/montecarlo/run', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify(payload),
        });
        if (res.ok) {
          const data = await res.json();
          const list = Array.isArray(data?.runs) ? data.runs : Array.isArray(data?.trials) ? data.trials : [];
          if (list.length) result = data;
        }
      } catch { /* fallback below */ }
    }
    if (!result) {
      result = runMonteCarloClient(payload);
    }
    applyMonteCarloResult(result);
  }

  const _nozzlePos = new THREE.Vector3();
  const _exhaustDir = new THREE.Vector3();
  const _windThree = new THREE.Vector3();

  function applyReplayFrame(idx, dt) {
    const samples = currentRecording?.samples ?? [];
    if (!samples.length) return;
    const safeIdx = Math.max(0, Math.min(samples.length - 1, idx));
    const s = samples[safeIdx];
    const [x, y, z] = s.rocket?.position_m ?? [0, 0, 12];
    const [w, i, j, k] = s.rocket?.orientation_wxyz ?? [1, 0, 0, 0];
    const posThree = new THREE.Vector3(x, z, -y);
    const quatThree = new THREE.Quaternion(i, k, -j, w).normalize();

    rocket.root.position.copy(posThree);
    rocket.root.quaternion.copy(quatThree);

    const p = s.physics ?? {};
    const maxThrust = currentRecording?.vehicle?.max_thrust_n ?? 75000;
    const throttle = THREE.MathUtils.clamp((p.thrust_n ?? 0) / maxThrust, 0, 1);

    rocket.updateActuators({
      gimbalRad: p.gimbal_rad ?? [0, 0],
      nozzleTempK: p.nozzle_temp_k ?? 310,
      hullTempK: p.hull_temp_k ?? 300,
      mach: p.mach ?? 0,
      dynamicPressurePa: p.dynamic_pressure_pa ?? 0,
      stressRatio: p.stress_ratio ?? 0,
      legDeploy: p.leg_deploy ?? 1,
      loxFraction: p.lox_fraction ?? p.propellant_fraction ?? 0.5,
      fuelFraction: p.fuel_fraction ?? p.propellant_fraction ?? 0.5,
      sloshXY: p.slosh_xy_m ?? [0, 0],
      engineHealth: p.engine_health,
      rcsTorque: p.rcs_torque_body_nm ?? [0, 0, 0],
      timeS: s.time_s ?? 0,
    });

    const nozzle = rocket.getNozzleWorldTransform(_nozzlePos, _exhaustDir);
    const ww = p.wind_world_mps ?? [0, 0, 0];
    _windThree.set(ww[0], ww[2], -ww[1]);
    env.update({
      windThree: _windThree,
      timeS: s.time_s ?? 0,
      exhaustPos: nozzle.position,
      throttle,
      rocketPos: posThree,
      padPose: s.pad ?? null,
    });

    particles.step({
      dt,
      timeS: s.time_s ?? 0,
      nozzlePos: nozzle.position,
      exhaustDir: nozzle.exhaustDir,
      nozzleExitRadius: nozzle.exitRadius,
      rocketPos: posThree,
      rocketGroup: rocket.root,
      throttle,
      airDensity: p.air_density_kgm3 ?? 1.225,
      propellantType: currentRecording?.vehicle?.propellant_type ?? 'kerolox',
      padY: s.pad?.position_m?.[2] ?? 0,
      outcome: s.outcome,
    });

    if (showEkf && Array.isArray(p.ekf_pos_m)) {
      const estThree = new THREE.Vector3(p.ekf_pos_m[0], p.ekf_pos_m[2], -p.ekf_pos_m[1]);
      vectors.setEkfEstimate(estThree, p.ekf_sigma_m ?? 0.5, true, posThree);
    } else {
      vectors.setEkfEstimate(null, 0, false);
    }

    const footZ = currentRecording?.vehicle?.foot_z_m ?? VEHICLE_DEFAULTS.foot_z_m;
    const agl = Math.max(0, z + footZ);
    const dur = samples.at(-1)?.time_s ?? 0;
    if (activeTab === 'fdr') {
      el.vpEyebrow.textContent = p.gps_healthy === false ? 'BLACK-BOX REPLAY · GPS BLACKOUT' : 'BLACK-BOX 3D REPLAY';
      el.vpTitle.textContent = `T+ ${(s.time_s ?? 0).toFixed(2).padStart(5, '0')} s`;
      el.vpSub1.textContent = `ALT ${agl.toFixed(1)} m`;
      el.vpSub2.textContent = `EKF ERR ${(p.ekf_pos_error_m ?? 0).toFixed(2)} m · 3σ ${((p.ekf_sigma_m ?? 0) * 3).toFixed(2)} m`;
    }
    el.scrubber.value = String(Math.round((safeIdx / Math.max(1, samples.length - 1)) * 1000));
    el.scrubTime.textContent = `${(s.time_s ?? 0).toFixed(2)} s / ${dur.toFixed(2)} s`;
    renderFdrCharts(s.time_s ?? 0);
  }

  // Event bindings
  el.tabFdr.addEventListener('click', () => switchTab('fdr'));
  el.tabMc.addEventListener('click', () => switchTab('mc'));
  el.btnRunFdr.addEventListener('click', () => runFreshFlightAndAudit());
  el.btnRunMc.addEventListener('click', () => runMonteCarloSweep());

  document.querySelectorAll('.seg-btn[data-trials]').forEach((btn) => {
    btn.addEventListener('click', () => {
      mcTrialCount = Number(btn.dataset.trials);
      document.querySelectorAll('.seg-btn[data-trials]').forEach((b) => b.classList.toggle('active', b === btn));
    });
  });

  el.btnImportJson.addEventListener('click', () => el.fileJson.click());
  el.fileJson.addEventListener('change', async () => {
    const file = el.fileJson.files?.[0];
    if (!file) return;
    try {
      const data = JSON.parse(await file.text());
      if (Array.isArray(data.samples) && data.samples.length >= 2) {
        await analyzeAndLoadRecording(data);
      }
    } finally {
      el.fileJson.value = '';
    }
  });

  el.btnExportCsv.addEventListener('click', () => {
    if (!currentRecording) return;
    const csv = exportRecordingCsv(currentRecording);
    const blob = new Blob([csv], { type: 'text/csv' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `apogee-fdr-${Date.now()}.csv`;
    a.click();
    URL.revokeObjectURL(url);
  });

  el.btnExportJson.addEventListener('click', () => {
    if (!currentReport) return;
    const blob = new Blob([JSON.stringify(currentReport, null, 2)], { type: 'application/json' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `apogee-forensics-report-${Date.now()}.json`;
    a.click();
    URL.revokeObjectURL(url);
  });

  el.btnVpPlay.addEventListener('click', () => {
    playing = !playing;
    el.btnVpPlay.textContent = playing ? 'Pause' : 'Play';
  });

  el.btnVpEkf.addEventListener('click', () => {
    showEkf = !showEkf;
    el.btnVpEkf.classList.toggle('active', showEkf);
    el.btnVpEkf.textContent = showEkf ? 'EKF 3σ: ON' : 'EKF 3σ: OFF';
    applyReplayFrame(replayIdx, 0.016);
  });

  el.scrubber.addEventListener('input', () => {
    const samples = currentRecording?.samples ?? [];
    if (!samples.length) return;
    replayIdx = Math.round((Number(el.scrubber.value) / 1000) * (samples.length - 1));
    playing = false;
    el.btnVpPlay.textContent = 'Play';
    applyReplayFrame(replayIdx, 0.016);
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

  await runFreshFlightAndAudit();

  let lastTs = performance.now();
  let accum = 0;
  function frame(now) {
    requestAnimationFrame(frame);
    const dt = Math.max(0.001, Math.min(0.05, (now - lastTs) / 1000));
    lastTs = now;

    if (activeTab === 'fdr' && playing && currentRecording?.samples?.length > 1) {
      accum += dt;
      if (accum >= 0.045) {
        accum = 0;
        replayIdx = (replayIdx + 1) % currentRecording.samples.length;
        applyReplayFrame(replayIdx, dt);
      }
    }

    controls.update();
    renderer.render(scene, camera);
  }

  requestAnimationFrame(frame);
}

boot();
