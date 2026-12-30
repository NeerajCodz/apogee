import * as THREE from 'three';
import { OrbitControls } from './OrbitControls.js';
import {
  APP_CATALOG,
  MATERIAL_SPECS,
  computeWindTunnelAnalysis,
  createEnvironmentMap,
  createParticleSystem,
  createPhysicsVectors,
  createRealisticRocket,
  resolveAppHref,
} from '@apogee/ui';

function configureAppSwitcher() {
  const byId = Object.fromEntries(APP_CATALOG.map((a) => [a.id, a]));
  document.querySelectorAll('.app-switcher a[data-app]').forEach((a) => {
    const entry = byId[a.dataset.app];
    if (entry) a.href = resolveAppHref(entry);
  });
}

const MATERIAL_MECHANICAL = {
  al_li_2195:       { yieldMpa: 540, modulusGpa: 76 },
  steel_304l:       { yieldMpa: 290, modulusGpa: 193 },
  carbon_composite: { yieldMpa: 600, modulusGpa: 135 },
};

function createWindTunnelRig(scene) {
  const rig = new THREE.Group();

  const floorGrid = new THREE.GridHelper(32, 32, 0x264458, 0x132533);
  floorGrid.position.y = -8.0;
  rig.add(floorGrid);

  const ringMat = new THREE.MeshStandardMaterial({ color: 0x182a38, metalness: 0.78, roughness: 0.34 });
  const glowMat = new THREE.MeshBasicMaterial({ color: 0x3fdcc5, transparent: true, opacity: 0.28 });

  // Vertical-axis aerodynamic wind tunnel ribs framing the booster test section
  for (const y of [-7.2, -3.6, 0, 3.6, 7.2]) {
    const hoop = new THREE.Mesh(new THREE.TorusGeometry(9.2, 0.12, 12, 48), ringMat);
    hoop.rotation.x = Math.PI / 2;
    hoop.position.y = y;
    rig.add(hoop);
  }
  const intakeGlow = new THREE.Mesh(new THREE.TorusGeometry(9.0, 0.06, 8, 48), glowMat);
  intakeGlow.rotation.x = Math.PI / 2;
  intakeGlow.position.y = -7.2;
  rig.add(intakeGlow);

  // Articulated sting mount & trunnion strut
  const pedestal = new THREE.Mesh(
    new THREE.CylinderGeometry(0.45, 0.85, 2.2, 20),
    new THREE.MeshStandardMaterial({ color: 0x223342, metalness: 0.7, roughness: 0.35 }),
  );
  pedestal.position.set(0, -6.9, -4.4);
  const arm = new THREE.Mesh(
    new THREE.CylinderGeometry(0.14, 0.18, 7.6, 12),
    new THREE.MeshStandardMaterial({ color: 0x526a7e, metalness: 0.85, roughness: 0.25 }),
  );
  arm.position.set(0, -3.3, -2.2);
  arm.rotation.x = Math.PI * 0.2;
  rig.add(pedestal, arm);

  scene.add(rig);
  return rig;
}

function renderPolarChart(svg, sweep, curAoa, curCd, curCl) {
  const W = 310;
  const H = 175;
  const ml = 36;
  const mr = 14;
  const mt = 14;
  const mb = 24;
  const pw = W - ml - mr;
  const ph = H - mt - mb;

  if (!sweep.length) return;
  const maxVal = Math.max(3.0, ...sweep.map((p) => Math.max(Math.abs(p.cd), Math.abs(p.cl)))) * 1.1;
  const mapX = (a) => ml + ((a + 30) / 60) * pw;
  const mapY = (v) => mt + ((maxVal - v) / (2 * maxVal)) * ph;

  const cdPath = sweep.map((p, i) => `${i === 0 ? 'M' : 'L'}${mapX(p.aoa_deg).toFixed(1)},${mapY(p.cd).toFixed(1)}`).join(' ');
  const clPath = sweep.map((p, i) => `${i === 0 ? 'M' : 'L'}${mapX(p.aoa_deg).toFixed(1)},${mapY(p.cl).toFixed(1)}`).join(' ');

  const zeroY = mapY(0).toFixed(1);
  const zeroX = mapX(0).toFixed(1);
  const cx = mapX(curAoa).toFixed(1);

  svg.innerHTML = `
    <g stroke="#182a39" stroke-width="1">
      <line x1="${ml}" y1="${zeroY}" x2="${W - mr}" y2="${zeroY}" stroke="#2a4356"/>
      <line x1="${zeroX}" y1="${mt}" x2="${zeroX}" y2="${H - mb}" stroke="#2a4356"/>
      <line x1="${ml}" y1="${mapY(maxVal * 0.5).toFixed(1)}" x2="${W - mr}" y2="${mapY(maxVal * 0.5).toFixed(1)}" stroke-dasharray="3 3"/>
      <line x1="${ml}" y1="${mapY(-maxVal * 0.5).toFixed(1)}" x2="${W - mr}" y2="${mapY(-maxVal * 0.5).toFixed(1)}" stroke-dasharray="3 3"/>
    </g>
    <g fill="#6d8799" font-family="ui-monospace,monospace" font-size="9">
      <text x="${ml - 6}" y="${mapY(maxVal * 0.5) + 3}" text-anchor="end">+${(maxVal * 0.5).toFixed(1)}</text>
      <text x="${ml - 6}" y="${Number(zeroY) + 3}" text-anchor="end">0</text>
      <text x="${ml - 6}" y="${mapY(-maxVal * 0.5) + 3}" text-anchor="end">-${(maxVal * 0.5).toFixed(1)}</text>
      <text x="${mapX(-30)}" y="${H - 7}" text-anchor="middle">-30°</text>
      <text x="${zeroX}" y="${H - 7}" text-anchor="middle">0°</text>
      <text x="${mapX(30)}" y="${H - 7}" text-anchor="middle">+30°</text>
    </g>
    <path d="${cdPath}" fill="none" stroke="#ff8a4c" stroke-width="2"/>
    <path d="${clPath}" fill="none" stroke="#3dd68c" stroke-width="2"/>
    <line x1="${cx}" y1="${mt}" x2="${cx}" y2="${H - mb}" stroke="#eaf3f8" stroke-width="1" stroke-dasharray="3 3" opacity="0.5"/>
    <circle cx="${cx}" cy="${mapY(curCd).toFixed(1)}" r="4.2" fill="#ff8a4c" stroke="#060b11" stroke-width="1.5"/>
    <circle cx="${cx}" cy="${mapY(curCl).toFixed(1)}" r="4.2" fill="#3dd68c" stroke="#060b11" stroke-width="1.5"/>
  `;
}

function renderStabilityChart(svg, params, curCom, curCop) {
  const W = 310;
  const H = 165;
  const ml = 36;
  const mr = 14;
  const mt = 14;
  const mb = 24;
  const pw = W - ml - mr;
  const ph = H - mt - mb;

  const minZ = -3.0;
  const maxZ = 3.5;
  const mapX = (f) => ml + f * pw;
  const mapY = (z) => mt + ((maxZ - z) / (maxZ - minZ)) * ph;

  const ptsCom = [];
  const ptsCop = [];
  for (let i = 0; i <= 20; i++) {
    const f = i / 20;
    const res = computeWindTunnelAnalysis({ ...params, propellant_fraction: f });
    ptsCom.push([mapX(f), mapY(res.com_z_m)]);
    ptsCop.push([mapX(f), mapY(res.cop_z_m)]);
  }
  const toPath = (pts) => pts.map((p, i) => `${i === 0 ? 'M' : 'L'}${p[0].toFixed(1)},${p[1].toFixed(1)}`).join(' ');
  const poly = [...ptsCop, ...ptsCom.slice().reverse()].map((p) => `${p[0].toFixed(1)},${p[1].toFixed(1)}`).join(' ');
  const cx = mapX(params.propellant_fraction).toFixed(1);

  svg.innerHTML = `
    <g stroke="#182a39" stroke-width="1">
      <line x1="${ml}" y1="${mapY(2).toFixed(1)}" x2="${W - mr}" y2="${mapY(2).toFixed(1)}" stroke-dasharray="3 3"/>
      <line x1="${ml}" y1="${mapY(0).toFixed(1)}" x2="${W - mr}" y2="${mapY(0).toFixed(1)}" stroke="#2a4356"/>
      <line x1="${ml}" y1="${mapY(-2).toFixed(1)}" x2="${W - mr}" y2="${mapY(-2).toFixed(1)}" stroke-dasharray="3 3"/>
    </g>
    <polygon points="${poly}" fill="rgba(63,220,197,0.12)"/>
    <path d="${toPath(ptsCop)}" fill="none" stroke="#3fdcc5" stroke-width="2"/>
    <path d="${toPath(ptsCom)}" fill="none" stroke="#ffd166" stroke-width="2"/>
    <line x1="${cx}" y1="${mt}" x2="${cx}" y2="${H - mb}" stroke="#eaf3f8" stroke-width="1" stroke-dasharray="3 3" opacity="0.5"/>
    <circle cx="${cx}" cy="${mapY(curCop).toFixed(1)}" r="4.2" fill="#3fdcc5" stroke="#060b11" stroke-width="1.5"/>
    <circle cx="${cx}" cy="${mapY(curCom).toFixed(1)}" r="4.2" fill="#ffd166" stroke="#060b11" stroke-width="1.5"/>
    <g fill="#6d8799" font-family="ui-monospace,monospace" font-size="9">
      <text x="${ml - 6}" y="${mapY(2) + 3}" text-anchor="end">+2m</text>
      <text x="${ml - 6}" y="${mapY(0) + 3}" text-anchor="end">0m</text>
      <text x="${ml - 6}" y="${mapY(-2) + 3}" text-anchor="end">-2m</text>
      <text x="${mapX(0)}" y="${H - 7}" text-anchor="middle">0% Fuel</text>
      <text x="${mapX(0.5)}" y="${H - 7}" text-anchor="middle">50%</text>
      <text x="${mapX(1)}" y="${H - 7}" text-anchor="middle">100%</text>
    </g>
  `;
}

async function boot() {
  configureAppSwitcher();

  const el = {
    viewport: document.getElementById('wt-viewport'),
    backendBadge: document.getElementById('backend-badge'),
    backendLabel: document.getElementById('backend-label'),
    btnResetRig: document.getElementById('btn-reset-rig'),
    material: document.getElementById('wt-material'),
    planet: document.getElementById('wt-planet'),
    cluster: document.getElementById('wt-cluster'),
    slProp: document.getElementById('sl-prop'),
    slAoa: document.getElementById('sl-aoa'),
    slSpeed: document.getElementById('sl-speed'),
    slAlt: document.getElementById('sl-alt'),
    slFin: document.getElementById('sl-fin'),
    outProp: document.getElementById('out-prop'),
    outAoa: document.getElementById('out-aoa'),
    outSpeed: document.getElementById('out-speed'),
    outAlt: document.getElementById('out-alt'),
    outFin: document.getElementById('out-fin'),
    chkStreamlines: document.getElementById('chk-streamlines'),
    chkVectors: document.getElementById('chk-vectors'),
    chkMarkers: document.getElementById('chk-markers'),
    chkCutaway: document.getElementById('chk-cutaway'),
    chkSweep: document.getElementById('chk-sweep'),
    stabilityPill: document.getElementById('stability-pill'),
    machBadge: document.getElementById('mach-badge'),
    specDensity: document.getElementById('spec-density'),
    specYield: document.getElementById('spec-yield'),
    specModulus: document.getElementById('spec-modulus'),
    specDry: document.getElementById('spec-dry'),
    hudMargin: document.getElementById('hud-margin'),
    hudQ: document.getElementById('hud-q'),
    hudRho: document.getElementById('hud-rho'),
    hudMach: document.getElementById('hud-mach'),
    rDrag: document.getElementById('r-drag'),
    rLift: document.getElementById('r-lift'),
    rMoment: document.getElementById('r-moment'),
    rLd: document.getElementById('r-ld'),
    rMass: document.getElementById('r-mass'),
    rCom: document.getElementById('r-com'),
    rCop: document.getElementById('r-cop'),
    rIyy: document.getElementById('r-iyy'),
    rHeat: document.getElementById('r-heat'),
    rStress: document.getElementById('r-stress'),
    svgPolar: document.getElementById('svg-polar'),
    svgStability: document.getElementById('svg-stability'),
  };

  // Three.js Scene using reusable @apogee/ui PBR Rocket, Streamlines & Physics Vectors
  const scene = new THREE.Scene();
  scene.background = new THREE.Color(0x071018);
  const camera = new THREE.PerspectiveCamera(44, 1, 0.2, 220);
  camera.position.set(14, 3.5, 19);

  const renderer = new THREE.WebGLRenderer({ antialias: true });
  renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
  renderer.toneMapping = THREE.ACESFilmicToneMapping;
  renderer.toneMappingExposure = 1.15;
  el.viewport.appendChild(renderer.domElement);

  // Studio PMREM reflections for photorealistic Al-Li / 304L Steel / Carbon PBR finish
  scene.environment = createEnvironmentMap(renderer, 'earth');

  const controls = new OrbitControls(camera, renderer.domElement);
  controls.enableDamping = true;
  controls.target.set(0, 0, 0);

  scene.add(new THREE.HemisphereLight(0x9bd2ff, 0x16222d, 1.05));
  const key = new THREE.DirectionalLight(0xfff5e4, 2.5);
  key.position.set(16, 20, 18);
  const rim = new THREE.DirectionalLight(0x3fdcc5, 1.2);
  rim.position.set(-16, -6, -12);
  scene.add(key, rim);

  createWindTunnelRig(scene);

  const boosterMount = new THREE.Group();
  scene.add(boosterMount);

  const rocket = createRealisticRocket({ materialPreset: 'al_li_2195' });
  rocket.setLegDeploy(0); // Stowed legs during aerodynamic descent testing
  rocket.setCutaway(true);
  boosterMount.add(rocket.root);

  const particles = createParticleSystem(scene);
  particles.setScaleMode('v2');
  particles.setStreamlineMode({
    enabled: true,
    windSpeedMps: 80,
    aoaRad: THREE.MathUtils.degToRad(12),
    rocketRadius: 0.6,
    rocketLength: 12.0,
    airDensity: 1.0,
    centerY: 0,
  });

  const vectors = createPhysicsVectors(scene);
  vectors.setScaleMode('v2');
  vectors.setOptions({ comCop: true, forces: true, trajectory: false });

  let serverOnline = false;
  try {
    const res = await fetch('/api/health', { signal: AbortSignal.timeout(1200) });
    if (res.ok && (await res.json())?.ok) {
      serverOnline = true;
      el.backendBadge.classList.remove('offline');
      el.backendBadge.classList.add('online');
      el.backendLabel.textContent = 'APOGEE Aero API Connected';
    }
  } catch { /* @apogee/ui analytical solver active */ }

  let apiDebounce = null;
  let lastRes = null;

  function readParams() {
    return {
      material_preset: el.material.value,
      planet: el.planet.value,
      engine_cluster: Number(el.cluster?.value ?? 1),
      propellant_fraction: parseFloat(el.slProp.value) / 100,
      aoa_deg: parseFloat(el.slAoa.value),
      airspeed_mps: parseFloat(el.slSpeed.value),
      altitude_m: parseFloat(el.slAlt.value) * 1000,
      grid_fin_deg: parseFloat(el.slFin.value),
    };
  }

  function applyAnalysis(params, res) {
    lastRes = res;
    const spec = MATERIAL_SPECS[params.material_preset] ?? MATERIAL_SPECS.al_li_2195;
    const mech = MATERIAL_MECHANICAL[params.material_preset] ?? MATERIAL_MECHANICAL.al_li_2195;
    el.specDensity.textContent = `${spec.density_kgm3.toLocaleString()} kg/m³`;
    el.specYield.textContent = `${mech.yieldMpa} MPa`;
    el.specModulus.textContent = `${mech.modulusGpa} GPa`;
    el.specDry.textContent = `${Math.round(res.dry_mass_kg).toLocaleString()} kg`;

    const calibers = res.static_margin_m / 1.2;
    el.hudMargin.textContent = `${res.static_margin_m >= 0 ? '+' : ''}${res.static_margin_m.toFixed(2)} m (${calibers >= 0 ? '+' : ''}${calibers.toFixed(2)} cal)`;
    el.hudQ.textContent = `${(res.dynamic_pressure_pa / 1000).toFixed(2)} kPa`;
    el.hudRho.textContent = `${res.air_density_kgm3.toFixed(3)} kg/m³`;
    el.hudMach.textContent = res.mach.toFixed(3);
    el.machBadge.textContent = `M ${res.mach.toFixed(2)}`;

    el.stabilityPill.className = 'chip ' + (res.static_margin_m > 1.0 ? 'stable' : res.static_margin_m > 0.15 ? 'marginal' : 'unstable');
    el.stabilityPill.textContent = res.static_margin_m > 1.0 ? 'STABLE' : res.static_margin_m > 0.15 ? 'MARGINAL' : 'UNSTABLE';

    el.rDrag.textContent = `${(res.drag_n / 1000).toFixed(2)} kN`;
    el.rLift.textContent = `${(res.lift_n / 1000).toFixed(2)} kN`;
    el.rMoment.textContent = `${(res.pitching_moment_nm / 1000).toFixed(2)} kN·m`;
    el.rLd.textContent = res.drag_n > 1 ? (res.lift_n / res.drag_n).toFixed(2) : '0.00';
    el.rMass.textContent = `${Math.round(res.mass_kg).toLocaleString()} kg`;
    el.rCom.textContent = `${res.com_z_m >= 0 ? '+' : ''}${res.com_z_m.toFixed(2)} m`;
    el.rCop.textContent = `${res.cop_z_m >= 0 ? '+' : ''}${res.cop_z_m.toFixed(2)} m`;
    el.rIyy.textContent = `${Math.round(res.inertia_diag_kgm2?.[0] ?? 0).toLocaleString()} kg·m²`;

    // Sutton-Graves convective aero-heating estimate (kW/m^2) and bending stress vs material yield strength
    const sgK = params.planet === 'mars' ? 1.898e-4 : 1.7415e-4;
    const heatFluxWm2 = res.heat_flux_wm2 ?? (sgK * Math.sqrt(Math.max(0, res.air_density_kgm3) / 0.6) * Math.pow(params.airspeed_mps, 3));
    if (el.rHeat) el.rHeat.textContent = `${(heatFluxWm2 / 1000).toFixed(2)} kW/m²`;

    const bendMomentNm = Math.abs(res.pitching_moment_nm ?? 0);
    const wallT = spec.wall_thickness_m ?? 0.0055;
    const sectionMod = Math.PI * 0.6 * 0.6 * wallT;
    const sigmaMpa = (bendMomentNm / Math.max(1e-5, sectionMod)) / 1e6;
    const stressRatio = res.stress_ratio ?? (sigmaMpa / Math.max(1, mech.yieldMpa));
    if (el.rStress) el.rStress.textContent = `${(stressRatio * 100).toFixed(1)}% σ_y`;

    // Tilt booster by AoA relative to upward retro-descent wind tunnel flow
    const aoaRad = THREE.MathUtils.degToRad(params.aoa_deg);
    const finRad = THREE.MathUtils.degToRad(params.grid_fin_deg);
    boosterMount.rotation.z = -aoaRad;
    rocket.setMaterialPreset(params.material_preset);
    rocket.setEngineCluster?.(params.engine_cluster);
    rocket.setTankLevels(params.propellant_fraction, params.propellant_fraction);
    rocket.setGridFinDeflection(finRad, 0, 0);

    particles.setStreamlineMode({
      enabled: true,
      windSpeedMps: params.airspeed_mps,
      aoaRad,
      rocketRadius: 0.6,
      rocketLength: 12.0,
      airDensity: res.air_density_kgm3,
      centerY: 0,
    });

    const dragVecThree = new THREE.Vector3(Math.sin(aoaRad) * res.drag_n, Math.cos(aoaRad) * res.drag_n, 0);
    const liftVecThree = new THREE.Vector3(Math.cos(aoaRad) * res.lift_n, -Math.sin(aoaRad) * res.lift_n, 0);
    const windVecThree = new THREE.Vector3(Math.sin(aoaRad) * params.airspeed_mps, Math.cos(aoaRad) * params.airspeed_mps, 0);

    vectors.updateWindTunnel({
      rocketGroup: rocket.root,
      comZ: res.com_z_m,
      copZ: res.cop_z_m,
      dragVecThree,
      liftVecThree,
      windVecThree,
    });
    vectors.setOptions({ comCop: el.chkMarkers.checked, forces: el.chkVectors.checked, trajectory: false });

    const curCd = res.cd ?? (res.dynamic_pressure_pa > 1 ? res.drag_n / (res.dynamic_pressure_pa * Math.PI * 0.36) : 0.72);
    const curCl = res.cl ?? (res.dynamic_pressure_pa > 1 ? res.lift_n / (res.dynamic_pressure_pa * Math.PI * 0.36) : 0);
    renderPolarChart(el.svgPolar, res.polar_sweep ?? [], params.aoa_deg, curCd, curCl);
    renderStabilityChart(el.svgStability, params, res.com_z_m, res.cop_z_m);
  }

  function recompute() {
    const params = readParams();
    el.outProp.textContent = `${Math.round(params.propellant_fraction * 100)}%`;
    el.outAoa.textContent = `${params.aoa_deg >= 0 ? '+' : ''}${params.aoa_deg.toFixed(1)}°`;
    el.outSpeed.textContent = `${Math.round(params.airspeed_mps)} m/s`;
    el.outAlt.textContent = `${(params.altitude_m / 1000).toFixed(1)} km`;
    el.outFin.textContent = `${params.grid_fin_deg >= 0 ? '+' : ''}${params.grid_fin_deg.toFixed(1)}°`;

    const local = computeWindTunnelAnalysis(params);
    applyAnalysis(params, local);

    if (serverOnline) {
      clearTimeout(apiDebounce);
      apiDebounce = setTimeout(async () => {
        try {
          const r = await fetch('/api/wind-tunnel/analyze', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify(params),
          });
          if (r.ok) {
            const serverData = await r.json();
            applyAnalysis(params, { ...local, ...serverData });
          }
        } catch { /* keep local */ }
      }, 90);
    }
  }

  [el.material, el.planet, el.cluster, el.slProp, el.slAoa, el.slSpeed, el.slAlt, el.slFin].filter(Boolean).forEach((ctrl) => {
    ctrl.addEventListener('input', recompute);
    ctrl.addEventListener('change', recompute);
  });

  el.chkStreamlines.addEventListener('change', () => particles.setEnabled(el.chkStreamlines.checked));
  el.chkVectors.addEventListener('change', () => vectors.setOptions({ forces: el.chkVectors.checked }));
  el.chkMarkers.addEventListener('change', () => vectors.setOptions({ comCop: el.chkMarkers.checked }));
  el.chkCutaway.addEventListener('change', () => rocket.setCutaway(el.chkCutaway.checked));

  el.btnResetRig.addEventListener('click', () => {
    el.material.value = 'al_li_2195';
    el.planet.value = 'earth';
    el.slProp.value = '45';
    el.slAoa.value = '12';
    el.slSpeed.value = '80';
    el.slAlt.value = '2.5';
    el.slFin.value = '6';
    el.chkSweep.checked = false;
    camera.position.set(14, 3.5, 19);
    controls.target.set(0, 0, 0);
    recompute();
  });

  const resize = () => {
    const w = el.viewport.clientWidth || 700;
    const h = el.viewport.clientHeight || 500;
    camera.aspect = w / h;
    camera.updateProjectionMatrix();
    renderer.setSize(w, h, false);
    particles.setViewportHeight(h);
  };
  new ResizeObserver(resize).observe(el.viewport);
  resize();

  recompute();

  let last = performance.now();
  let timeS = 0;
  function animate(now) {
    requestAnimationFrame(animate);
    const dt = Math.min(0.05, (now - last) / 1000);
    last = now;
    timeS += dt;

    if (el.chkSweep.checked) {
      const aoa = Math.round(Math.sin(timeS * 0.9) * 26 * 2) / 2;
      el.slAoa.value = String(aoa);
      recompute();
    }

    particles.update(dt, { timeS });
    controls.update();
    renderer.render(scene, camera);
  }
  requestAnimationFrame(animate);
}

boot();
