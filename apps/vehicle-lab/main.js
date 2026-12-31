import * as THREE from 'three';
import { OrbitControls } from './OrbitControls.js';
import {
  APP_CATALOG,
  createEnvironment,
  createParticleSystem,
  createPhysicsVectors,
  createRealisticRocket,
  designCustomVehicle,
  renderDonutChart,
  resolveAppHref,
} from '@apogee/ui';

function configureAppSwitcher() {
  const byId = Object.fromEntries(APP_CATALOG.map((a) => [a.id, a]));
  document.querySelectorAll('.app-switcher a[data-app]').forEach((a) => {
    const entry = byId[a.dataset.app];
    if (entry) a.href = resolveAppHref(entry);
  });
}

const VEHICLE_PRESETS = {
  mk2: {
    name: 'APOGEE Mk-II',
    hull_length_m: 12.0,
    hull_radius_m: 0.60,
    wall_thickness_mm: 5.5,
    leg_span_m: 2.4,
    grid_fin_area_m2: 0.85,
    material_preset: 'al_li_2195',
    propellant_type: 'kerolox',
    engine_cluster: 1,
    expansion_ratio: 16,
    propellant_fraction: 0.72,
    planet: 'earth',
  },
  octaweb: {
    name: 'Heavy Octaweb Booster',
    hull_length_m: 19.5,
    hull_radius_m: 1.05,
    wall_thickness_mm: 6.5,
    leg_span_m: 4.1,
    grid_fin_area_m2: 1.65,
    material_preset: 'al_li_2195',
    propellant_type: 'kerolox',
    engine_cluster: 9,
    expansion_ratio: 16,
    propellant_fraction: 0.82,
    planet: 'earth',
  },
  starship: {
    name: 'Starship Methalox',
    hull_length_m: 22.0,
    hull_radius_m: 1.25,
    wall_thickness_mm: 4.5,
    leg_span_m: 4.4,
    grid_fin_area_m2: 1.85,
    material_preset: 'steel_304l',
    propellant_type: 'methalox',
    engine_cluster: 3,
    expansion_ratio: 28,
    propellant_fraction: 0.86,
    planet: 'mars',
  },
  lunar: {
    name: 'Lunar Hopper',
    hull_length_m: 8.5,
    hull_radius_m: 0.55,
    wall_thickness_mm: 3.5,
    leg_span_m: 3.1,
    grid_fin_area_m2: 0.35,
    material_preset: 'carbon_composite',
    propellant_type: 'methalox',
    engine_cluster: 1,
    expansion_ratio: 36,
    propellant_fraction: 0.64,
    planet: 'moon',
  },
};

async function createViewportRenderer(container) {
  try {
    const renderer = new THREE.WebGLRenderer({ antialias: true, powerPreference: 'high-performance' });
    renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    renderer.shadowMap.enabled = true;
    renderer.shadowMap.type = THREE.PCFSoftShadowMap;
    renderer.toneMapping = THREE.ACESFilmicToneMapping;
    renderer.toneMappingExposure = 1.12;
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
    presetChip: document.getElementById('preset-chip'),
    slendernessChip: document.getElementById('slenderness-chip'),
    slLength: document.getElementById('sl-length'),
    slRadius: document.getElementById('sl-radius'),
    slWall: document.getElementById('sl-wall'),
    slLegspan: document.getElementById('sl-legspan'),
    slGridfin: document.getElementById('sl-gridfin'),
    slExpansion: document.getElementById('sl-expansion'),
    slFill: document.getElementById('sl-fill'),
    valLength: document.getElementById('val-length'),
    valRadius: document.getElementById('val-radius'),
    valWall: document.getElementById('val-wall'),
    valLegspan: document.getElementById('val-legspan'),
    valGridfin: document.getElementById('val-gridfin'),
    valExpansion: document.getElementById('val-expansion'),
    valFill: document.getElementById('val-fill'),
    selMaterial: document.getElementById('sel-material'),
    selPropellant: document.getElementById('sel-propellant'),
    selCluster: document.getElementById('sel-cluster'),
    selPlanet: document.getElementById('sel-planet'),
    btnStaticFire: document.getElementById('btn-static-fire'),
    btnCutaway: document.getElementById('btn-cutaway'),
    btnComcop: document.getElementById('btn-comcop'),
    btnTurntable: document.getElementById('btn-turntable'),
    btnTestFlyTop: document.getElementById('btn-test-fly-top'),
    btnTestFly: document.getElementById('btn-test-fly'),
    btnExportSpec: document.getElementById('btn-export-spec'),
    hudName: document.getElementById('hud-name'),
    hudDims: document.getElementById('hud-dims'),
    hudChem: document.getElementById('hud-chem'),
    hudEngines: document.getElementById('hud-engines'),
    hudDv: document.getElementById('hud-dv'),
    hudTwr: document.getElementById('hud-twr'),
    hudSf: document.getElementById('hud-sf'),
    fireBanner: document.getElementById('static-fire-banner'),
    fireChemLabel: document.getElementById('fire-chem-label'),
    svgMassDonut: document.getElementById('svg-mass-donut'),
    massRatioChip: document.getElementById('mass-ratio-chip'),
    valDry: document.getElementById('val-dry'),
    valWet: document.getElementById('val-wet'),
    valProp: document.getElementById('val-prop'),
    valThrust: document.getElementById('val-thrust'),
    twrStatus: document.getElementById('twr-status'),
    valTwrWet: document.getElementById('val-twr-wet'),
    valTwrDry: document.getElementById('val-twr-dry'),
    barTwrWet: document.getElementById('bar-twr-wet'),
    barTwrDry: document.getElementById('bar-twr-dry'),
    valDv: document.getElementById('val-dv'),
    valIsp: document.getElementById('val-isp'),
    stabStatus: document.getElementById('stab-status'),
    valMarginWet: document.getElementById('val-margin-wet'),
    valMarginDry: document.getElementById('val-margin-dry'),
    valCom: document.getElementById('val-com'),
    valSf: document.getElementById('val-sf'),
    valInertia: document.getElementById('val-inertia'),
  };

  let serverOnline = false;
  try {
    const res = await fetch('/api/health', { signal: AbortSignal.timeout(1000) });
    if (res.ok) {
      serverOnline = true;
      el.backendBadge.classList.remove('offline');
      el.backendBadge.classList.add('online');
      el.backendLabel.textContent = 'Vehicle Lab API Live';
    }
  } catch { /* Offline client CAD solver */ }

  const scene = new THREE.Scene();
  const camera = new THREE.PerspectiveCamera(44, 1, 0.2, 4000);
  camera.position.set(16, 12, 19);

  const { renderer, isWebGL } = await createViewportRenderer(el.viewport);
  const controls = new OrbitControls(camera, renderer.domElement);
  controls.enableDamping = true;
  controls.maxPolarAngle = Math.PI * 0.495;
  controls.target.set(0, 7.5, 0);

  const env = createEnvironment(scene);
  if (isWebGL) env.attachPMREM(renderer);
  env.setScaleMode('v2');
  env.setEnvironmentMode({ planet: 'earth', padMode: 'fixed', timeOfDay: 'golden' });

  const rocket = createRealisticRocket({ materialPreset: 'al_li_2195' });
  scene.add(rocket.root);

  const particles = createParticleSystem(scene);
  particles.setScaleMode('v2');

  const vectors = createPhysicsVectors(scene);
  vectors.setScaleMode('v2');
  vectors.setOptions({ comCop: true, forces: false, trajectory: false, predictedTrajectory: false, glideSlope: false });

  // Static test hold-down clamp pedestal ring
  const standGeo = new THREE.CylinderGeometry(3.2, 3.6, 0.45, 32);
  const standMat = new THREE.MeshStandardMaterial({ color: 0x1a2633, metalness: 0.7, roughness: 0.45 });
  const testStand = new THREE.Mesh(standGeo, standMat);
  testStand.position.y = 0.22;
  testStand.receiveShadow = true;
  scene.add(testStand);

  let activePresetName = 'APOGEE Mk-II';
  let staticFire = false;
  let cutaway = false;
  let showComCop = true;
  let turntable = true;
  let currentReport = null;
  let designReqSeq = 0;

  function readParams() {
    return {
      hull_length_m: parseFloat(el.slLength.value),
      hull_radius_m: parseFloat(el.slRadius.value),
      wall_thickness_mm: parseFloat(el.slWall.value),
      leg_span_m: parseFloat(el.slLegspan.value),
      grid_fin_area_m2: parseFloat(el.slGridfin.value),
      material_preset: el.selMaterial.value,
      propellant_type: el.selPropellant.value,
      engine_cluster: Number(el.selCluster.value),
      expansion_ratio: parseFloat(el.slExpansion.value),
      propellant_fraction: parseFloat(el.slFill.value) / 100,
      planet: el.selPlanet.value,
    };
  }

  function syncOutputs() {
    const p = readParams();
    el.valLength.textContent = `${p.hull_length_m.toFixed(1)} m`;
    el.valRadius.textContent = `${p.hull_radius_m.toFixed(2)} m`;
    el.valWall.textContent = `${p.wall_thickness_mm.toFixed(1)} mm`;
    el.valLegspan.textContent = `${p.leg_span_m.toFixed(1)} m`;
    el.valGridfin.textContent = `${p.grid_fin_area_m2.toFixed(2)} m²`;
    el.valExpansion.textContent = `${Math.round(p.expansion_ratio)} : 1`;
    el.valFill.textContent = `${Math.round(p.propellant_fraction * 100)}%`;
    el.slendernessChip.textContent = `L/D ${(p.hull_length_m / (2 * p.hull_radius_m)).toFixed(1)}`;
  }

  function applyReportToUI(report, params) {
    currentReport = report;
    const mb = report.mass_breakdown_kg ?? report.mass_breakdown ?? report;
    const dryKg = report.dry_mass_kg ?? 1;
    const wetKg = report.wet_mass_kg ?? 1;
    const propKg = report.propellant_kg ?? 0;

    renderDonutChart(el.svgMassDonut, [
      { label: 'Propellant', value: propKg, color: params.propellant_type === 'methalox' ? '#5ef2c8' : '#ff8a4c' },
      { label: 'Hull', value: mb.hull_kg ?? 0, color: '#3fd8f4' },
      { label: 'Engines', value: mb.engines_kg ?? 0, color: '#9b8aff' },
      { label: 'Tanks', value: mb.tanks_kg ?? 0, color: '#38e0a8' },
      { label: 'Legs', value: mb.legs_kg ?? 0, color: '#ffb838' },
      { label: 'Avion/Fins', value: (mb.avionics_kg ?? 0) + (mb.grid_fins_kg ?? 0), color: '#6b94b8' },
    ], {
      centerLabel: `${(wetKg / 1000).toFixed(2)} t`,
      centerSub: 'WET MASS',
    });

    el.massRatioChip.textContent = `PMF ${((propKg / Math.max(1, wetKg)) * 100).toFixed(1)}%`;
    el.valDry.textContent = `${Math.round(dryKg).toLocaleString()} kg`;
    el.valWet.textContent = `${Math.round(wetKg).toLocaleString()} kg`;
    el.valProp.textContent = `${Math.round(propKg).toLocaleString()} kg`;
    el.valThrust.textContent = `${((report.max_thrust_n ?? 75000) / 1000).toFixed(1)} kN`;

    const twrWet = report.twr_wet ?? 1.0;
    const twrDry = report.twr_dry ?? 2.0;
    el.valTwrWet.textContent = `${twrWet.toFixed(2)} : 1`;
    el.valTwrDry.textContent = `${twrDry.toFixed(2)} : 1`;
    el.barTwrWet.style.width = `${THREE.MathUtils.clamp((twrWet / 5.0) * 100, 6, 100)}%`;
    el.barTwrWet.className = 'bar-fill ' + (twrWet < 1.1 ? 'crimson' : 'cyan');
    el.barTwrDry.style.width = `${THREE.MathUtils.clamp((twrDry / 8.0) * 100, 6, 100)}%`;

    el.twrStatus.className = 'chip ' + (twrWet < 1.05 ? 'bad' : twrWet < 1.25 ? 'warn' : 'ok');
    el.twrStatus.textContent = twrWet < 1.05 ? 'UNDERPOWERED' : twrWet < 1.25 ? 'MARGINAL' : 'FLIGHT READY';

    const dv = report.delta_v_mps ?? 0;
    el.valDv.textContent = `${Math.round(dv).toLocaleString()} m/s`;
    el.valIsp.textContent = `${Math.round(report.isp_sl_s ?? 282)} / ${Math.round(report.isp_vac_s ?? 311)} s`;

    const smWet = report.static_margin_wet_m ?? 0;
    const smDry = report.static_margin_dry_m ?? 0;
    el.valMarginWet.textContent = `${smWet >= 0 ? '+' : ''}${smWet.toFixed(2)} m`;
    el.valMarginDry.textContent = `${smDry >= 0 ? '+' : ''}${smDry.toFixed(2)} m`;
    el.valCom.textContent = `${(report.com_wet_z_m ?? 0).toFixed(2)} / ${(report.com_dry_z_m ?? 0).toFixed(2)} m`;

    const sf = report.max_bending_safety_factor ?? 1.5;
    el.valSf.textContent = `${sf.toFixed(2)}× yield`;
    el.stabStatus.className = 'chip ' + (smWet < 0.2 || sf < 1.25 ? 'warn' : 'ok');
    el.stabStatus.textContent = sf < 1.25 ? 'LOW MARGIN' : smWet < 0.2 ? 'LOW STABILITY' : 'STABLE';

    const I = report.inertia_wet_kgm2 ?? [0, 0, 0];
    el.valInertia.textContent = `[${Math.round(I[0]).toLocaleString()}, ${Math.round(I[1]).toLocaleString()}, ${Math.round(I[2]).toLocaleString()}] kg·m²`;

    // Viewport HUD sync
    el.hudName.textContent = activePresetName;
    el.hudDims.textContent = `${params.hull_length_m.toFixed(1)}m × ${(params.hull_radius_m * 2).toFixed(2)}m Ø`;
    el.hudChem.textContent = params.propellant_type === 'methalox' ? 'LOX/CH4 METHALOX' : 'LOX/RP-1 KEROLOX';
    el.hudEngines.textContent = `${params.engine_cluster}× ENGINE${params.engine_cluster > 1 ? 'S' : ''}`;
    el.hudDv.textContent = `${Math.round(dv).toLocaleString()} m/s`;
    el.hudTwr.textContent = `${twrWet.toFixed(2)}`;
    el.hudSf.textContent = `${sf.toFixed(2)}×`;
  }

  function frameVehicleCamera(hullLengthM, footClearanceY, standBoost, isStaticFire) {
    const noseTopY = standBoost + footClearanceY + hullLengthM * 0.5 + 1.8;
    const plumeBottomY = isStaticFire ? 0.0 : standBoost;
    const totalSpanY = Math.max(10, noseTopY - plumeBottomY);
    const centerY = (noseTopY + plumeBottomY) * 0.5;
    const fovRad = THREE.MathUtils.degToRad(camera.fov);
    const fitDist = (totalSpanY * 0.58) / Math.tan(fovRad * 0.5);
    const camDist = Math.max(21, fitDist * 1.18);

    // Keep user's horizontal orbit angle while smoothly framing full vehicle + static fire plume
    const curOff = camera.position.clone().sub(controls.target);
    const horizLen = Math.hypot(curOff.x, curOff.z);
    const dirX = horizLen > 0.1 ? curOff.x / horizLen : 0.65;
    const dirZ = horizLen > 0.1 ? curOff.z / horizLen : 0.76;

    controls.target.set(0, centerY, 0);
    camera.position.set(
      dirX * camDist * 0.92,
      centerY + camDist * (isStaticFire ? 0.16 : 0.24),
      dirZ * camDist * 0.92,
    );
    controls.update();
  }

  async function refreshVehicle() {
    syncOutputs();
    const params = readParams();

    // Update 3D booster geometry & chemistry immediately at 60 FPS
    rocket.setVehicleGeometry({
      hullLengthM: params.hull_length_m,
      hullRadiusM: params.hull_radius_m,
      legSpanM: params.leg_span_m,
      engineCluster: params.engine_cluster,
      materialPreset: params.material_preset,
      propellantType: params.propellant_type,
      gridFinAreaM2: params.grid_fin_area_m2,
      expansionRatio: params.expansion_ratio,
    });
    rocket.setTankLevels(params.propellant_fraction, params.propellant_fraction);
    rocket.setCutaway(cutaway);
    particles.setPropellantType(params.propellant_type);
    particles.setPlanet(params.planet);
    env.setEnvironmentMode({
      planet: params.planet,
      padMode: 'fixed',
      timeOfDay: staticFire ? 'night' : 'golden',
    });

    // Place booster on static test stand (elevated higher during static fire so full Mach diamond plume is framed!)
    const footClearanceY = Math.abs(rocket.spec.foot_z_m);
    const standBoost = staticFire ? Math.max(8.5, params.hull_length_m * 0.44) : 0.45;
    rocket.root.position.set(0, footClearanceY + standBoost, 0);
    testStand.scale.set(Math.max(1, params.leg_span_m / 2.4), 1, Math.max(1, params.leg_span_m / 2.4));
    frameVehicleCamera(params.hull_length_m, footClearanceY, standBoost, staticFire);

    // Update Static Fire banner styling
    el.btnStaticFire.classList.toggle('active', staticFire);
    el.btnStaticFire.classList.toggle('methalox', params.propellant_type === 'methalox');
    el.btnStaticFire.textContent = staticFire ? 'Static Fire Test: ON' : 'Static Fire Test: OFF';
    el.fireBanner.hidden = !staticFire;
    el.fireBanner.classList.toggle('methalox', params.propellant_type === 'methalox');
    el.fireChemLabel.textContent = params.propellant_type === 'methalox'
      ? 'METHALOX RAPTOR BLUE-VIOLET MACH DIAMONDS'
      : 'KEROLOX INCANDESCENT AMBER MACH DIAMONDS';

    // Always compute instant analytical client result first, then upgrade with server API if online
    const localReport = designCustomVehicle(params);
    applyReportToUI(localReport, params);

    if (serverOnline) {
      const seq = ++designReqSeq;
      try {
        const res = await fetch('/api/vehicle/design', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify(params),
        });
        if (res.ok && seq === designReqSeq) {
          const data = await res.json();
          applyReportToUI(data, params);
        }
      } catch { /* keep client CAD calculation */ }
    }
  }

  function applyPreset(key) {
    const p = VEHICLE_PRESETS[key];
    if (!p) return;
    activePresetName = p.name;
    el.presetChip.textContent = key.toUpperCase();
    el.slLength.value = String(p.hull_length_m);
    el.slRadius.value = String(p.hull_radius_m);
    el.slWall.value = String(p.wall_thickness_mm);
    el.slLegspan.value = String(p.leg_span_m);
    el.slGridfin.value = String(p.grid_fin_area_m2);
    el.slExpansion.value = String(p.expansion_ratio);
    el.slFill.value = String(Math.round(p.propellant_fraction * 100));
    el.selMaterial.value = p.material_preset;
    el.selPropellant.value = p.propellant_type;
    el.selCluster.value = String(p.engine_cluster);
    el.selPlanet.value = p.planet;
    document.querySelectorAll('.preset-btn').forEach((b) => b.classList.toggle('active', b.dataset.preset === key));
    refreshVehicle();
  }

  function launchInSimulator() {
    const p = readParams();
    const apogeeEntry = APP_CATALOG.find((a) => a.id === 'apogee');
    const baseHref = resolveAppHref(apogeeEntry);
    const qs = new URLSearchParams({
      source: 'vehicle-lab',
      material: p.material_preset,
      propellant: p.propellant_type,
      cluster: String(p.engine_cluster),
      planet: p.planet,
      fuel: String(Math.round(p.propellant_fraction * 100)),
      hullLength: p.hull_length_m.toFixed(1),
      hullRadius: p.hull_radius_m.toFixed(2),
      wallMm: p.wall_thickness_mm.toFixed(1),
      legSpan: p.leg_span_m.toFixed(1),
      gridFinArea: p.grid_fin_area_m2.toFixed(2),
      expansionRatio: String(Math.round(p.expansion_ratio)),
    });
    window.location.href = `${baseHref}?${qs.toString()}`;
  }

  document.querySelectorAll('.preset-btn').forEach((btn) => {
    btn.addEventListener('click', () => applyPreset(btn.dataset.preset));
  });

  for (const ctrl of [
    el.slLength, el.slRadius, el.slWall, el.slLegspan, el.slGridfin, el.slExpansion, el.slFill,
    el.selMaterial, el.selPropellant, el.selCluster, el.selPlanet,
  ]) {
    ctrl.addEventListener('input', () => {
      activePresetName = 'Custom Vehicle';
      el.presetChip.textContent = 'CUSTOM';
      document.querySelectorAll('.preset-btn').forEach((b) => b.classList.remove('active'));
      refreshVehicle();
    });
  }

  el.btnStaticFire.addEventListener('click', () => {
    staticFire = !staticFire;
    if (!staticFire) particles.reset();
    refreshVehicle();
  });

  el.btnCutaway.addEventListener('click', () => {
    cutaway = !cutaway;
    el.btnCutaway.classList.toggle('active', cutaway);
    el.btnCutaway.textContent = cutaway ? 'X-Ray Tanks: ON' : 'X-Ray Tanks: OFF';
    rocket.setCutaway(cutaway);
  });

  el.btnComcop.addEventListener('click', () => {
    showComCop = !showComCop;
    el.btnComcop.classList.toggle('active', showComCop);
    el.btnComcop.textContent = showComCop ? 'CoM / CoP: ON' : 'CoM / CoP: OFF';
    vectors.setOptions({ comCop: showComCop });
  });

  el.btnTurntable.addEventListener('click', () => {
    turntable = !turntable;
    el.btnTurntable.classList.toggle('active', turntable);
    el.btnTurntable.textContent = turntable ? 'Turntable: ON' : 'Turntable: OFF';
  });

  el.btnTestFlyTop.addEventListener('click', launchInSimulator);
  el.btnTestFly.addEventListener('click', launchInSimulator);

  el.btnExportSpec.addEventListener('click', () => {
    if (!currentReport) return;
    const blob = new Blob([JSON.stringify(currentReport, null, 2)], { type: 'application/json' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `apogee-vehicle-spec-${Date.now()}.json`;
    a.click();
    URL.revokeObjectURL(url);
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

  await refreshVehicle();

  const _nozzlePos = new THREE.Vector3();
  const _exhaustDir = new THREE.Vector3();
  let lastTs = performance.now();
  let simTime = 0;

  function frame(now) {
    requestAnimationFrame(frame);
    const dt = Math.max(0.001, Math.min(0.05, (now - lastTs) / 1000));
    lastTs = now;
    simTime += dt;

    if (turntable) {
      rocket.root.rotation.y += dt * 0.34;
    }

    const params = readParams();
    const throttle = staticFire ? 0.88 + 0.08 * Math.sin(simTime * 11) : 0.0;
    rocket.updateActuators({
      gimbalRad: staticFire ? [Math.sin(simTime * 2.2) * 0.06, Math.cos(simTime * 1.9) * 0.06] : [0, 0],
      nozzleTempK: staticFire ? 1950 : 310,
      legDeploy: 1.0,
      loxFraction: params.propellant_fraction,
      fuelFraction: params.propellant_fraction,
      timeS: simTime,
    });

    const nozzle = rocket.getNozzleWorldTransform(_nozzlePos, _exhaustDir);
    env.update({
      timeS: simTime,
      exhaustPos: nozzle.position,
      throttle,
      rocketPos: rocket.root.position,
    });

    particles.step({
      dt,
      timeS: simTime,
      nozzlePos: nozzle.position,
      exhaustDir: nozzle.exhaustDir,
      nozzleExitRadius: nozzle.exitRadius,
      rocketPos: rocket.root.position,
      rocketGroup: rocket.root,
      throttle,
      airDensity: params.planet === 'moon' ? 0.0 : params.planet === 'mars' ? 0.02 : 1.225,
      propellantType: params.propellant_type,
      padY: 0.45,
      gravityMag: params.planet === 'moon' ? 1.63 : params.planet === 'mars' ? 3.72 : 9.81,
    });

    if (showComCop && currentReport) {
      vectors.update({
        rocketGroup: rocket.root,
        nozzlePos: nozzle.position,
        physics: {
          com_body_m: [0, 0, currentReport.com_wet_z_m ?? -0.3],
          cop_body_m: [0, 0, currentReport.cop_z_m ?? 1.65],
        },
      });
    }

    controls.update();
    renderer.render(scene, camera);
  }

  requestAnimationFrame(frame);
}

boot();
