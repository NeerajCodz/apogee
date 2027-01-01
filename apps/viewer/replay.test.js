import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import test from 'node:test';
import { Vector3 } from 'three';
import {
  APP_CATALOG,
  PROPELLANT_SPECS,
  SCENARIO_PRESETS,
  TIME_OF_DAY_PRESETS,
  analyzeFlightRecording,
  computeMassProperties,
  computeWindTunnelAnalysis,
  createCatchTower,
  createFloodlightConeMaterial,
  createGerstnerOceanMaterial,
  createLandingComplex,
  createLiveSimulation,
  createParticleSystem,
  createPhysicsVectors,
  createRealisticRocket,
  createReentryPlasmaMaterial,
  createRocketAudio,
  createStage2Mesh,
  createVolumetricPlumeMaterial,
  designCustomVehicle,
  exportRecordingCsv,
  getZooBenchmarkFallback,
  planTrajectory,
  renderNeuralNetworkGraph,
  renderSaliencyHeatmap,
  renderStressFrontierChart,
  runArenaComparison,
  runMonteCarloClient,
  sampleGerstnerWaveHeight,
  simulateCatchTower,
  simulateDualBooster,
  simulateFullOrbitalMission,
  simulatePolicyXRay
} from '@apogee/ui';
import { Scene } from 'three';
import { recording, atTime } from './replay.js';
import { createScene } from './scene.js';

const fixture = () => JSON.parse(readFileSync(
  new URL('../../tests/fixtures/telemetry/landing-v1.json', import.meta.url), 'utf8'));

function near(v, expected) {
  assert.ok(v.distanceTo(new Vector3(...expected)) < 1e-8, v.toArray().join(' '));
}

// ============================================================================
// EXISTING TELEMETRY V1 CONTRACT TESTS (100% PRESERVED)
// ============================================================================

test('fixture poses reach the scene in metres, with body +X rotating toward world +Y', () => {
  const data = fixture();
  const original = structuredClone(data);
  const replay = recording(data);
  const view = createScene();
  view.load(replay);
  view.show(atTime(replay, 0.05));
  near(view.rocket.position, [1, 2.9, 0]);
  near(new Vector3(1, 0, 0).applyQuaternion(view.rocket.quaternion), [0, 0, -1]);
  const body = view.rocket.getObjectByName('rocket_body').geometry.parameters;
  assert.equal(body.height, 2);
  assert.equal(body.radiusTop, 0.25);
  const feet = view.rocket.children.filter(x => x.name === 'foot');
  assert.equal(feet.length, 4);
  for (const foot of feet) {
    assert.equal(foot.position.y, -1.1);
    assert.equal(Math.hypot(foot.position.x, foot.position.z), 0.45);
    assert.equal(foot.geometry.parameters.radius, 0.1);
  }
  const pad = view.pad.getObjectByName('pad');
  const { width, depth, height } = pad.geometry.parameters;
  assert.deepEqual([width, depth, height, pad.position.y], [10, 10, 0.05, -0.025]);
  assert.deepEqual(data, original);
});

test('pad conversion includes signed mixed-axis orientation and translation', () => {
  const data = fixture();
  data.pad.position_m = [1, 2, 3];
  data.pad.orientation_wxyz = [0.5, -0.5, 0.5, -0.5];
  const view = createScene();
  view.load(recording(data));
  near(view.pad.position, [1, 3, -2]);
  assert.deepEqual(view.pad.quaternion.toArray(), [-0.5, -0.5, -0.5, 0.5]);
});

test('nonzero starts, uneven gaps, held commands and clamped endpoints', () => {
  const data = fixture();
  data.samples.forEach((s, i) => { s.time_s = [8, 10, 50][i]; });
  const replay = recording(data);
  assert.equal(atTime(replay, -1).time, 8);
  const mid = atTime(replay, 30);
  assert.equal(mid.index, 1);
  near(mid.position, [0.5, 1.7, 0]);
  assert.deepEqual(mid.action, [0.1, 0, 0, 0]);
  assert.equal(mid.status, 'in progress');
  assert.equal(atTime(replay, 10).index, 1);
  assert.equal(atTime(replay, 50).action, null);
  assert.equal(atTime(replay, 51).status, 'landed');
  assert.equal(atTime(replay, 51).time, 50);
  assert.throws(() => atTime(replay, NaN), /finite/);
});

test('shortest quaternion interpolation and equivalent opposite signs', () => {
  const data = fixture();
  const axis = new Vector3(1, 0, 0);
  const half = Math.SQRT1_2;
  data.samples[1].rocket.orientation_wxyz = [-half, 0, 0, -half];
  const mid = atTime(recording(data), 0.025);
  near(axis.clone().applyQuaternion(mid.rotation), [half, 0, -half]);
  data.samples[1].rocket.orientation_wxyz = [-1, 0, 0, 0];
  near(axis.applyQuaternion(atTime(recording(data), 0.025).rotation), [1, 0, 0]);
});

test('single incomplete sample and independent playback snapshots', () => {
  const data = fixture();
  data.samples.length = 1;
  const replay = recording(data);
  const first = atTime(replay, 0);
  first.action[0] = 1;
  first.position.x = 9;
  first.rotation.w = -1;
  const last = atTime(replay, 1);
  assert.equal(last.status, 'incomplete');
  assert.equal(last.action[0], 0);
  assert.equal(last.rotation.w, 1);
  near(last.position, [1, 3, 0]);
  assert.equal(data.samples[0].action[0], 0);
});

test('reject invalid and unsupported recordings before rendering', () => {
  for (const change of [
    r => { r.schema_version = 2; },
    r => { r.frame = 'unknown'; },
    r => { r.units = 'cm'; },
    r => { r.pad.extra = true; },
    r => { r.samples = []; },
    r => { r.samples[1].time_s = 0; },
    r => { r.samples[1].time_s = -1; },
    r => { r.samples[1].time_s = Infinity; },
    r => { r.samples[1].rocket.position_m = [1, 2, NaN]; },
    r => { r.pad.orientation_wxyz = [1, 0, 0, 1]; },
    r => { r.samples[0].action = [0, 0, 0, false]; },
    r => { r.samples[0].action = [-2, 0, 0, 0]; },
    r => { r.samples[0].outcome = 'landed'; },
    r => { r.samples[2].outcome = 'unknown'; },
    r => { delete r.samples[0].action; }
  ]) {
    const data = fixture();
    change(data);
    assert.throws(() => recording(data), TypeError, change.toString());
  }
});

test('bundled PID episode reaches its recorded touchdown at pad height', () => {
  const data = JSON.parse(readFileSync(new URL('./pid-debug-v1.json', import.meta.url), 'utf8'));
  const replay = recording(data);
  const view = createScene();
  view.load(replay);
  assert.equal(replay.start, 0);
  assert.equal(replay.frames.length, 71);
  assert.ok(Math.abs(replay.end - 3.5) < 1e-8);
  near(replay.frames[0].position, [0, 3, 0]);
  for (const [i, frame] of replay.frames.entries()) {
    assert.ok(Math.abs(frame.time - i * 0.05) < 1e-8);
    assert.equal(frame.action === null, i === replay.frames.length - 1);
  }
  assert.equal(atTime(replay, replay.end - 0.001).status, 'in progress');
  const final = atTime(replay, replay.end);
  assert.equal(final.status, 'landed');
  view.show(final);
  const feet = view.rocket.children.filter(part => part.name === 'foot');
  assert.equal(feet.length, 4);
  for (const foot of feet) {
    // The soft MuJoCo contact model permits a small amount of compression.
    const bottom = foot.getWorldPosition(new Vector3()).y - foot.geometry.parameters.radius;
    assert.ok(Math.abs(bottom - view.pad.position.y) < 0.001);
  }
});

// ============================================================================
// TELEMETRY V2, REALISTIC SCENE, MATERIAL DENSITY & 6-DOF LIVE PHYSICS TESTS
// ============================================================================

test('material density presets alter dry mass, CoM shift with burn, and inertia tensor', () => {
  const carbon = computeMassProperties('carbon_composite', 0.6);
  const alLi = computeMassProperties('al_li_2195', 0.6);
  const steel = computeMassProperties('steel_304l', 0.6);
  assert.ok(carbon.dry_mass_kg < alLi.dry_mass_kg);
  assert.ok(alLi.dry_mass_kg < steel.dry_mass_kg);

  const full = computeMassProperties('al_li_2195', 1.0);
  const empty = computeMassProperties('al_li_2195', 0.0);
  assert.ok(full.total_mass_kg > empty.total_mass_kg + 1700);
  // As upper LOX + lower RP-1 drain, CoM shifts downward toward aft engine/octaweb
  assert.ok(empty.com_body_m[2] < full.com_body_m[2]);
  assert.ok(full.inertia_diag_kgm2.every(v => v > 0));
});

test('standalone 6-DOF live simulation lands across Earth/Mars/Moon and exports valid Telemetry v2', () => {
  for (const scenarioName of ['nominal', 'mars_landing', 'lunar_hover_slam']) {
    const sim = createLiveSimulation(SCENARIO_PRESETS[scenarioName]);
    let res;
    for (let i = 0; i < 900; i++) {
      res = sim.step(0.05, 'autopilot');
      if (res.done) break;
    }
    assert.equal(res.outcome, 'landed', `${scenarioName} should land cleanly`);
    const v2Json = sim.exportRecordingV2();
    const parsed = recording(v2Json);
    assert.equal(parsed.schemaVersion, 2);
    assert.equal(parsed.environment.planet, SCENARIO_PRESETS[scenarioName].planet);
    assert.ok(parsed.frames.length > 10);

    // Mid-flight physics interpolation
    const mid = atTime(parsed, (parsed.start + parsed.end) * 0.5);
    assert.ok(mid.physics && Number.isFinite(mid.physics.mass_kg));
    assert.ok(mid.physics.propellant_kg < parsed.frames[0].physics.propellant_kg);
  }
});

test('scene dynamically mounts realistic 12m v2 booster, material presets, cutaway, and overlays', () => {
  const sim = createLiveSimulation(SCENARIO_PRESETS.nominal);
  for (let i = 0; i < 20; i++) sim.step(0.05, 'autopilot');
  const v2 = recording(sim.exportRecordingV2());
  const view = createScene();
  view.load(v2);

  const body = view.rocket.getObjectByName('rocket_body').geometry.parameters;
  assert.equal(body.height, 12);
  assert.equal(body.radiusTop, 0.6);

  view.setMaterialPreset('steel_304l');
  view.setMaterialPreset('carbon_composite');
  view.setOverlayOptions({ comCop: true, forces: true, cutaway: true, trail: true, particles: true });

  const mid = atTime(v2, v2.end * 0.5);
  view.show(mid, { stepParticles: true, dt: 0.05 });
  assert.equal(view.rocket.getObjectByName('propellant_tanks').visible, true);

  // Switching back to v1 restores exact 2m hull geometry
  view.load(recording(fixture()));
  const v1Body = view.rocket.getObjectByName('rocket_body').geometry.parameters;
  assert.equal(v1Body.height, 2);
  assert.equal(v1Body.radiusTop, 0.25);
});

test('reject malformed Telemetry v2 recordings cleanly', () => {
  const sim = createLiveSimulation(SCENARIO_PRESETS.nominal);
  sim.step(0.05, 'autopilot');
  const valid = sim.exportRecordingV2();

  for (const mutate of [
    r => { delete r.vehicle; },
    r => { delete r.environment; },
    r => { delete r.samples[0].physics; },
    r => { r.samples[0].physics.mass_kg = NaN; },
    r => { r.samples[0].physics.com_body_m = [0, 0]; }
  ]) {
    const copy = structuredClone(valid);
    mutate(copy);
    assert.throws(() => recording(copy), TypeError, mutate.toString());
  }
});

test('wind-tunnel aerodynamic analyzer returns physically consistent drag, lift, margin, and polar sweep', () => {
  const wtZero = computeWindTunnelAnalysis({ aoa_deg: 0, airspeed_mps: 60, planet: 'earth' });
  const wtTilt = computeWindTunnelAnalysis({ aoa_deg: 15, airspeed_mps: 60, planet: 'earth' });
  const wtMoon = computeWindTunnelAnalysis({ aoa_deg: 15, airspeed_mps: 60, planet: 'moon' });
  assert.ok(wtTilt.drag_n > wtZero.drag_n);
  assert.ok(Math.abs(wtTilt.lift_n) > Math.abs(wtZero.lift_n));
  assert.equal(wtMoon.drag_n, 0);
  assert.equal(wtTilt.polar_sweep.length, 21);
});

// ============================================================================
// PHASE 2 ADVANCED 3D GRAPHICS, SHADERS, ENVIRONMENTS, AUDIO & G-FOLD TESTS
// ============================================================================

test('custom GLSL shaders instantiate cleanly and procedural audio degrades safely headless', () => {
  const plume = createVolumetricPlumeMaterial({ layer: 1.0 });
  const plasma = createReentryPlasmaMaterial();
  const ocean = createGerstnerOceanMaterial();
  const flood = createFloodlightConeMaterial();
  assert.ok(plume.uniforms.uPressureRatio && plume.uniforms.uThrottle);
  assert.ok(plasma.uniforms.uIntensity);
  assert.ok(ocean.uniforms.uWaveScale && ocean.uniforms.uPadPos);
  assert.ok(flood.uniforms.uOpacity);

  const waveH = sampleGerstnerWaveHeight(10, -5, 2.5, 1.0);
  assert.ok(Number.isFinite(waveH) && Math.abs(waveH) < 3.0);

  const audio = createRocketAudio();
  assert.equal(audio.isEnabled(), false);
  // Headless Node has no AudioContext: toggling and updating must be safe no-ops
  assert.equal(audio.setEnabled(true), false);
  audio.update({ throttle: 0.8, legDeploy: 0.5, groundContactN: 1200, outcome: 'landed' });
  audio.dispose();
});

test('multi-planet, droneship ASDS, lunar earth, and time-of-day environment modes switch cleanly', () => {
  const scene = new Scene();
  const env = createLandingComplex(scene);

  assert.deepEqual(Object.keys(TIME_OF_DAY_PRESETS), ['day', 'golden', 'night']);
  env.setEnvironmentMode({ planet: 'earth', padMode: 'droneship', timeOfDay: 'golden' });
  assert.deepEqual(env.getEnvironmentMode(), { planet: 'earth', padMode: 'droneship', timeOfDay: 'golden' });
  assert.equal(env.droneship.visible, true);
  assert.equal(env.oceanMesh.visible, true);

  env.setPadPose({ position_m: [0, 0, 0.5], orientation_wxyz: [1, 0, 0, 0] });
  assert.ok(Math.abs(env.pad.position.y - 0.5) < 1e-8);

  env.setEnvironmentMode({ planet: 'moon', padMode: 'fixed', timeOfDay: 'night' });
  assert.equal(env.droneship.visible, false);
  assert.equal(env.oceanMesh.visible, false);
  assert.equal(scene.getObjectByName('lunar_earth_globe').visible, true);
  assert.equal(env.pad.getObjectByName('night_floodlights').visible, true);
});

test('multi-engine cluster (1/3/9), engine-out health, reentry plasma, slosh cutaway, and ghost styling', () => {
  const rocket = createRealisticRocket({ engine_count: 3 });
  assert.equal(rocket.getEngineCount(), 3);
  assert.equal(rocket.getEngineNozzlesWorld().length, 3);

  rocket.setEngineCluster(9);
  assert.equal(rocket.getEngineCount(), 9);
  assert.equal(rocket.getEngineNozzlesWorld().length, 9);

  rocket.setEngineHealth([1, 1, 0, 1, 1, 1, 1, 1, 1]);
  assert.equal(rocket.getFailedEngineWorldPositions().length, 1);

  rocket.setCutaway(true);
  rocket.updateActuators({
    gimbalRad: [0.08, -0.05],
    nozzleTempK: 1750,
    hullTempK: 820,
    mach: 2.1,
    dynamicPressurePa: 18000,
    stressRatio: 0.9,
    sloshXY: [0.22, -0.14],
    timeS: 3.2
  });
  assert.equal(rocket.plasmaSheath.visible, true);

  rocket.setGhostStyle(0x3fd8f4, 0.45);
  assert.equal(rocket.root.getObjectByName('rocket_body').material.opacity, 0.45);
  rocket.setGhostStyle(null, 1.0);
  assert.equal(rocket.root.getObjectByName('rocket_body').material.opacity, 0.24); // cutaway remains active
});

test('vectors support G-FOLD predicted trajectory, glide-slope corridor, EKF 3-sigma ellipsoid, and HUD lists all 10 apps', () => {
  const scene = new Scene();
  const vectors = createPhysicsVectors(scene);

  vectors.setPredictedTrajectory([[10, 0, 60], [5, 0, 30], [0, 0, 7]], { coordFrame: 'sim', color: 0xffb838 });
  assert.equal(vectors.predictedLine.parent.visible, true);

  vectors.setGlideSlopeCone(true, 42, 100);
  assert.equal(vectors.glideSlopeGroup.visible, true);

  vectors.setEkfEstimate(new Vector3(1, 25, -2), 1.4, true, new Vector3(0, 25, 0));
  assert.equal(vectors.ekfGroup.visible, true);

  const ids = APP_CATALOG.map(a => a.id);
  assert.deepEqual(ids, [
    'apogee',
    'launch-tower',
    'policy-xray',
    'vehicle-lab',
    'flight-forensics',
    'fleet-arena',
    'mission-planner',
    'wind-tunnel',
    'rl-lab',
    'viewer'
  ]);
});

test('Phase 4 UI: Catch Tower, Stage 2 mesh, SVG X-Ray renderers, and orbital/catch/dual/X-Ray simulators', () => {
  const tower = createCatchTower({ heightM: 32, catchHeightM: 16, showOLM: true });
  tower.setArmState({ heightM: 18.5, openAngleRad: 0.08, clamping: true, pinLoadKn: 145, timeS: 2.0 });
  assert.equal(tower.getState().clamping, true);
  assert.equal(tower.getState().heightM, 18.5);
  assert.equal(tower.getClampWorldPoints().length, 2);
  tower.setOLMVisible(false);
  assert.equal(tower.olmGroup.visible, false);

  const s2 = createStage2Mesh({ materialPreset: 'steel_304l', propellantType: 'methalox' });
  s2.setSeparated(true);
  s2.setVacuumThrust(0.95, 1.5);
  assert.equal(s2.isSeparated(), true);
  assert.equal(s2.plumeGroup.visible, true);
  s2.setFairingOpen(0.5);
  s2.setVacuumThrust(0, 2.0);
  assert.equal(s2.plumeGroup.visible, false);

  // Full 6-phase orbital mission simulator
  const orbital = simulateFullOrbitalMission({ target_mode: 'rtls', seed: 42 });
  assert.equal(orbital.mission_type, 'full_orbital');
  assert.equal(orbital.summary.outcome, 'landed');
  assert.equal(orbital.phases.length, 6);
  assert.ok(Number.isFinite(orbital.summary.max_altitude_m) && orbital.summary.max_altitude_m > 40);
  assert.ok(Number.isFinite(orbital.summary.max_q_pa) && orbital.summary.max_q_pa > 0);
  assert.ok(orbital.samples.some(s => s.stage2.separated && s.stage2.throttle > 0.5));

  // Mechazilla catch tower simulator
  const catchRun = simulateCatchTower({ seed: 42 });
  assert.equal(catchRun.mission_type, 'catch_tower');
  assert.equal(catchRun.summary.outcome, 'caught');
  assert.ok(catchRun.samples.some(s => s.tower_state.clamping));

  // Dual-booster synchronized landing simulator
  const dualRun = simulateDualBooster({ seed: 42 });
  assert.equal(dualRun.mission_type, 'dual_booster');
  assert.equal(dualRun.summary.both_landed, true);
  assert.ok(dualRun.summary.min_separation_m > 10);
  assert.ok(dualRun.samples[0].booster_b?.rocket);

  // Neural policy X-Ray + RL Zoo fallback + SVG renderers
  const obs = new Array(22).fill(0);
  obs[0] = 8.0; obs[2] = 42.0; obs[5] = -9.5; obs[15] = 7.5; obs[21] = 35.0;
  const xray = simulatePolicyXRay('rl_sac', obs);
  assert.equal(xray.activations.layer_0.length, 64);
  assert.equal(xray.activations.layer_1.length, 64);
  assert.equal(xray.jacobian.length, 4);
  assert.equal(xray.jacobian[0].length, 22);

  const mockSvg = { attrs: {}, innerHTML: '', setAttribute(k, v) { this.attrs[k] = v; } };
  renderNeuralNetworkGraph(mockSvg, xray.activations, xray.saliency);
  assert.ok(mockSvg.innerHTML.includes('<circle'));
  renderSaliencyHeatmap(mockSvg, xray.jacobian, xray.obs_labels);
  assert.ok(mockSvg.innerHTML.includes('<rect'));
  const zoo = getZooBenchmarkFallback();
  renderStressFrontierChart(mockSvg, zoo.ood_sweeps.wind.curves, { xLabels: zoo.ood_sweeps.wind.x_labels });
  assert.ok(mockSvg.innerHTML.includes('<polyline'));
});

test('Phase 3 UI: Methalox plume shader, parametric rocket morphing, Vehicle Architect, Forensics, and Monte Carlo CEP', () => {
  const scene = new Scene();
  const methPlume = createVolumetricPlumeMaterial({ layer: 1.0, propellantType: 'methalox' });
  assert.equal(methPlume.uniforms.uPropellantMode.value, 1.0);
  const keroPlume = createVolumetricPlumeMaterial({ layer: 0.0, propellantType: 'kerolox' });
  assert.equal(keroPlume.uniforms.uPropellantMode.value, 0.0);

  const rocket = createRealisticRocket();
  rocket.setVehicleGeometry({
    hullLengthM: 18.0,
    hullRadiusM: 1.1,
    legSpanM: 4.2,
    engineCluster: 9,
    materialPreset: 'steel_304l',
    propellantType: 'methalox',
    gridFinAreaM2: 1.5,
    expansionRatio: 28
  });
  assert.equal(rocket.spec.hull_length_m, 18.0);
  assert.equal(rocket.spec.hull_radius_m, 1.1);
  assert.equal(rocket.getEngineCount(), 9);

  const particles = createParticleSystem(scene);
  particles.setPropellantType('methalox');
  assert.ok(PROPELLANT_SPECS.methalox.isp_vac_s > PROPELLANT_SPECS.kerolox.isp_vac_s);

  const vehicle = designCustomVehicle({
    hull_length_m: 16,
    hull_radius_m: 0.9,
    wall_thickness_mm: 5.0,
    material_preset: 'steel_304l',
    propellant_type: 'methalox',
    engine_cluster: 3,
    expansion_ratio: 24,
    leg_span_m: 3.4,
    grid_fin_area_m2: 1.2,
    propellant_fraction: 0.85,
    planet: 'earth'
  });
  assert.ok(vehicle.delta_v_mps > 300);
  assert.ok(vehicle.wet_mass_kg > vehicle.dry_mass_kg);
  assert.ok(vehicle.twr_wet > 1.0);
  assert.ok(vehicle.max_bending_safety_factor > 1.0);

  const ekfSim = createLiveSimulation({ ...SCENARIO_PRESETS.nominal, use_ekf: true, propellant_type: 'methalox', policy: 'gfold' });
  ekfSim.injectFault('gps_blackout');
  for (let i = 0; i < 40; i++) ekfSim.step(0.05, 'gfold');
  const rec = ekfSim.exportRecordingV2();
  const report = analyzeFlightRecording(rec);
  assert.ok(['A+', 'A', 'B', 'C', 'F'].includes(report.grade));
  assert.equal(report.ekf.has_ekf, true);
  assert.ok(report.ekf.gps_blackout_s > 0.5);
  assert.ok(report.delta_v.total_expended_mps > 0);
  const csv = exportRecordingCsv(rec);
  assert.ok(csv.startsWith('time_s,'));

  const mc = runMonteCarloClient({ policy: 'gfold', scenario: 'windy_earth', n_trials: 6, seed: 77 });
  assert.equal(mc.runs.length, 6);
  assert.ok(mc.cep50_m >= 0 && mc.cep90_m >= mc.cep50_m);
  assert.ok(mc.error_ellipse_95.semi_major_m >= mc.error_ellipse_95.semi_minor_m);
});

test('offline 6-DOF physics lands on offshore droneship, survives engine-out, plans G-FOLD trajectory, and runs arena comparison', () => {
  // 1. Offshore Drone Ship landing with moving deck heave/pitch
  const asdsSim = createLiveSimulation({ ...SCENARIO_PRESETS.droneship, policy: 'mpc' });
  let res;
  for (let i = 0; i < 900; i++) {
    res = asdsSim.step(0.05, 'mpc');
    if (res.done) break;
  }
  assert.equal(res.outcome, 'landed', 'MPC should land cleanly on moving offshore drone ship');
  assert.ok(Array.isArray(res.sample.pad.position_m));
  assert.ok(Number.isFinite(res.sample.physics.hull_temp_k));
  assert.ok(Array.isArray(res.sample.physics.slosh_xy_m));

  // 2. Mid-flight engine-out fault injection & recovery
  const eoSim = createLiveSimulation({ ...SCENARIO_PRESETS.engine_out, policy: 'mpc' });
  for (let i = 0; i < 900; i++) {
    res = eoSim.step(0.05, 'mpc');
    if (res.done) break;
  }
  assert.equal(res.outcome, 'landed', '3-engine booster should recover from mid-flight engine-out');
  assert.ok(res.sample.physics.engine_health.some(h => h === 0), 'engine-out fault should have triggered');

  // 3. Offline G-FOLD trajectory planner
  const plan = planTrajectory({ planet: 'earth', downrange_m: 16, crossrange_m: -8, altitude_m: 78 });
  assert.equal(plan.summary.feasible, true);
  assert.ok(plan.points_three.length > 10);
  assert.ok(plan.summary.delta_v_mps > 10);
  assert.ok(plan.glide_slope_cone.radius_m > 10);

  // 4. Multi-policy Fleet Arena comparison
  const arena = runArenaComparison({ scenario: 'nominal', seed: 42 });
  assert.ok(arena.winner && ['rl', 'gfold', 'autopilot'].includes(arena.winner));
  assert.equal(arena.policies.rl.outcome, 'landed');
  assert.equal(arena.policies.gfold.outcome, 'landed');
  assert.equal(arena.policies.autopilot.outcome, 'landed');
});
