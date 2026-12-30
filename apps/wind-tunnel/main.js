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

const MATERIALS = {
  al_li_2195:       { name: 'Al-Li 2195', density: 2700, yieldMpa: 540, modulusGpa: 76,  dryMass: 4200, color: 0xdce4ea, metalness: 0.55, roughness: 0.34 },
  steel_304l:       { name: '304L Steel', density: 8000, yieldMpa: 290, modulusGpa: 193, dryMass: 6900, color: 0xc8d2da, metalness: 0.88, roughness: 0.18 },
  carbon_composite: { name: 'Carbon-Epoxy', density: 1580, yieldMpa: 600, modulusGpa: 135, dryMass: 3150, color: 0x252c34, metalness: 0.25, roughness: 0.58 },
};

const ATMOSPHERES = {
  earth: { rho0: 1.225, scaleH: 8500, sound0: 340.3, soundMin: 295.1 },
  mars:  { rho0: 0.020, scaleH: 11100, sound0: 240.0, soundMin: 210.0 },
  moon:  { rho0: 0.0,   scaleH: 10000, sound0: 340.0, soundMin: 340.0 },
};

// ---------------------------------------------------------------------------
// Analytical Aerodynamics & Mass-Properties Solver (fallback + instant 60fps)
// ---------------------------------------------------------------------------
function computeLocalAnalysis(params) {
  const mat = MATERIALS[params.material_preset] ?? MATERIALS.al_li_2195;
  const atm = ATMOSPHERES[params.planet] ?? ATMOSPHERES.earth;
  const H = 12.0;
  const R = 0.6;
  const refArea = Math.PI * R * R;
  const maxProp = 11000;
  const propFrac = THREE.MathUtils.clamp(params.propellant_fraction, 0, 1);
  const propMass = maxProp * propFrac;
  const dryMass = mat.dryMass;
  const mass = dryMass + propMass;

  // Mass properties: lower tank drains -> CoM shifts dynamically!
  const comDry = 5.35;
  const comProp = 1.9 + 3.6 * propFrac;
  const comZ = (dryMass * comDry + propMass * comProp) / mass;
  const iyy = (mass * H * H) / 12 + dryMass * ((comDry - comZ) ** 2) + propMass * ((comProp - comZ) ** 2);
  const izz = 0.5 * mass * R * R;

  // Atmosphere at altitude
  const altM = Math.max(0, params.altitude_m);
  const rho = atm.rho0 * Math.exp(-altM / atm.scaleH);
  const aSound = Math.max(atm.soundMin, atm.sound0 - 0.0038 * altM);
  const mach = aSound > 0 ? params.airspeed_mps / aSound : 0;
  const q = 0.5 * rho * params.airspeed_mps * params.airspeed_mps;

  const evalAeroAt = (aoaDeg, finDeg) => {
    const aoa = THREE.MathUtils.degToRad(aoaDeg);
    const fin = THREE.MathUtils.degToRad(finDeg);
    const s = Math.sin(aoa);
    const c = Math.cos(aoa);
    // Compressibility rise near transonic Mach
    const transonic = 1 + 0.35 * Math.exp(-(((mach - 1.0) / 0.25) ** 2));
    const cdBody = (0.48 + 2.35 * s * s) * transonic;
    const cdFin = 0.14 + 0.42 * Math.sin(Math.abs(fin));
    const cd = cdBody + cdFin;
    const clBody = 2.65 * Math.sin(2 * aoa) * (1 - 0.25 * Math.abs(s));
    const clFin = 1.15 * Math.sin(fin) * c;
    const cl = clBody + clFin;
    // CoP moves slightly with AoA & grid fin effectiveness
    const copZ = 7.55 + 0.55 * Math.cos(aoa) + 0.25 * Math.abs(Math.sin(fin));
    return { cd, cl, copZ };
  };

  const cur = evalAeroAt(params.aoa_deg, params.grid_fin_deg);
  const dragN = q * refArea * cur.cd;
  const liftN = q * refArea * cur.cl;
  const staticMargin = cur.copZ - comZ;
  // Restoring pitching moment around CoM (positive margin -> stabilizing restoring torque)
  const aoaRad = THREE.MathUtils.degToRad(params.aoa_deg);
  const finRad = THREE.MathUtils.degToRad(params.grid_fin_deg);
  const normalN = liftN * Math.cos(aoaRad) + dragN * Math.sin(aoaRad);
  const finMoment = q * refArea * 0.85 * Math.sin(finRad) * (10.4 - comZ);
  const pitchingMomentNm = -normalN * staticMargin + finMoment;

  const polarSweep = [];
  for (let a = -30; a <= 30; a += 2) {
    const p = evalAeroAt(a, params.grid_fin_deg);
    polarSweep.push({ aoa_deg: a, cd: p.cd, cl: p.cl, cop_z_m: p.copZ });
  }

  return {
    mass_kg: mass,
    dry_mass_kg: dryMass,
    com_z_m: comZ,
    cop_z_m: cur.copZ,
    static_margin_m: staticMargin,
    inertia_diag_kgm2: [iyy, iyy, izz],
    air_density_kgm3: rho,
    dynamic_pressure_pa: q,
    mach,
    drag_n: dragN,
    lift_n: liftN,
    pitching_moment_nm: pitchingMomentNm,
    cd: cur.cd,
    cl: cur.cl,
    polar_sweep: polarSweep,
  };
}

// ---------------------------------------------------------------------------
// 3D Wind Tunnel Rig & Fallback Booster Mesh
// ---------------------------------------------------------------------------
function createFallbackRocket(materialPreset = 'al_li_2195') {
  const root = new THREE.Group();
  const matInfo = MATERIALS[materialPreset] ?? MATERIALS.al_li_2195;

  const hullMat = new THREE.MeshStandardMaterial({
    color: matInfo.color,
    metalness: matInfo.metalness,
    roughness: matInfo.roughness,
  });
  const darkMat = new THREE.MeshStandardMaterial({ color: 0x1d2733, metalness: 0.72, roughness: 0.35 });
  const accentMat = new THREE.MeshStandardMaterial({ color: 0xff7a3d, metalness: 0.3, roughness: 0.45 });

  // Vehicle centered vertically around z=6m (local y = z - 6)
  const hull = new THREE.Mesh(new THREE.CylinderGeometry(0.6, 0.62, 9.4, 36), hullMat);
  hull.position.y = 0.2;
  hull.castShadow = true;
  root.add(hull);

  const interstage = new THREE.Mesh(new THREE.CylinderGeometry(0.61, 0.61, 1.4, 32), darkMat);
  interstage.position.y = 5.45;
  root.add(interstage);

  const dome = new THREE.Mesh(new THREE.SphereGeometry(0.61, 32, 16, 0, Math.PI * 2, 0, Math.PI * 0.5), hullMat);
  dome.position.y = 6.12;
  root.add(dome);

  const stripe = new THREE.Mesh(new THREE.CylinderGeometry(0.615, 0.615, 0.32, 32), accentMat);
  stripe.position.y = 4.35;
  root.add(stripe);

  // Internal tanks
  const tanksGroup = new THREE.Group();
  const loxTank = new THREE.Mesh(
    new THREE.CylinderGeometry(0.46, 0.46, 4.0, 24),
    new THREE.MeshPhysicalMaterial({ color: 0x3fdcc5, transparent: true, opacity: 0.82, roughness: 0.15 }),
  );
  const rp1Tank = new THREE.Mesh(
    new THREE.CylinderGeometry(0.46, 0.46, 3.0, 24),
    new THREE.MeshPhysicalMaterial({ color: 0xff9b42, transparent: true, opacity: 0.82, roughness: 0.2 }),
  );
  tanksGroup.add(loxTank, rp1Tank);
  root.add(tanksGroup);

  // 4 Titanium Grid Fins
  const gridFins = [];
  for (let i = 0; i < 4; i++) {
    const angle = (i * Math.PI) / 2 + Math.PI / 4;
    const pivot = new THREE.Group();
    pivot.position.set(Math.cos(angle) * 0.62, 4.85, Math.sin(angle) * 0.62);
    pivot.rotation.y = -angle;
    const fin = new THREE.Mesh(new THREE.BoxGeometry(0.68, 0.08, 0.5), darkMat);
    fin.position.x = 0.36;
    pivot.add(fin);
    root.add(pivot);
    gridFins.push(pivot);
  }

  // Skirt + Bell
  const skirt = new THREE.Mesh(new THREE.CylinderGeometry(0.63, 0.72, 0.9, 24), darkMat);
  skirt.position.y = -4.85;
  root.add(skirt);

  const bellPts = [
    new THREE.Vector2(0.14, 0.0),
    new THREE.Vector2(0.26, -0.35),
    new THREE.Vector2(0.42, -0.85),
    new THREE.Vector2(0.5, -1.2),
  ];
  const bell = new THREE.Mesh(
    new THREE.LatheGeometry(bellPts, 28),
    new THREE.MeshStandardMaterial({ color: 0x3f4650, metalness: 0.88, roughness: 0.22 }),
  );
  bell.position.y = -5.2;
  root.add(bell);

  return {
    group: root,
    setMaterialPreset(key) {
      const m = MATERIALS[key] ?? MATERIALS.al_li_2195;
      hullMat.color.setHex(m.color);
      hullMat.metalness = m.metalness;
      hullMat.roughness = m.roughness;
    },
    setGridFinDeflection(pitch, yaw, roll) {
      gridFins.forEach((fin) => { fin.rotation.x = pitch + yaw * 0.2 + roll * 0.2; });
    },
    setTankLevels(lox, fuel) {
      const lf = Math.max(0.02, lox);
      const rf = Math.max(0.02, fuel);
      loxTank.scale.y = lf;
      loxTank.position.y = 0.0 + 2.0 * lf;
      rp1Tank.scale.y = rf;
      rp1Tank.position.y = -3.6 + 1.5 * rf;
    },
    setCutaway(enabled) {
      hullMat.transparent = enabled;
      hullMat.opacity = enabled ? 0.26 : 1.0;
      hullMat.depthWrite = !enabled;
      tanksGroup.visible = enabled;
    },
  };
}

function createWindTunnelRig(scene) {
  const rig = new THREE.Group();

  // Floor grating & test chamber ribs
  const floorGrid = new THREE.GridHelper(32, 32, 0x264458, 0x132533);
  floorGrid.position.y = -7.2;
  rig.add(floorGrid);

  const ringMat = new THREE.MeshStandardMaterial({ color: 0x182a38, metalness: 0.75, roughness: 0.35 });
  const glowRingMat = new THREE.MeshBasicMaterial({ color: 0x3fdcc5, transparent: true, opacity: 0.25 });
  for (const x of [-11, -5.5, 0, 5.5, 11]) {
    const hoop = new THREE.Mesh(new THREE.TorusGeometry(8.6, 0.14, 12, 48), ringMat);
    hoop.rotation.y = Math.PI / 2;
    hoop.position.x = x;
    rig.add(hoop);
  }
  const intakeGlow = new THREE.Mesh(new THREE.TorusGeometry(8.4, 0.06, 8, 48), glowRingMat);
  intakeGlow.rotation.y = Math.PI / 2;
  intakeGlow.position.x = -11;
  rig.add(intakeGlow);

  // Articulated hydraulic sting mount rising from test floor
  const pedestal = new THREE.Mesh(
    new THREE.CylinderGeometry(0.45, 0.85, 2.2, 20),
    new THREE.MeshStandardMaterial({ color: 0x223342, metalness: 0.7, roughness: 0.35 }),
  );
  pedestal.position.set(0, -6.1, -3.2);
  const arm = new THREE.Mesh(
    new THREE.CylinderGeometry(0.14, 0.18, 6.4, 12),
    new THREE.MeshStandardMaterial({ color: 0x455c6e, metalness: 0.82, roughness: 0.28 }),
  );
  arm.position.set(0, -2.9, -1.6);
  arm.rotation.x = Math.PI * 0.16;
  rig.add(pedestal, arm);

  scene.add(rig);
  return rig;
}

function createStreamlines(scene) {
  const count = 420;
  const positions = new Float32Array(count * 3);
  const colors = new Float32Array(count * 3);
  const seeds = [];

  for (let i = 0; i < count; i++) {
    const x = (Math.random() - 0.5) * 26;
    const y = (Math.random() - 0.5) * 14;
    const z = (Math.random() - 0.5) * 9;
    seeds.push({ x, y, z, baseY: y, baseZ: z });
    positions[i * 3] = x;
    positions[i * 3 + 1] = y;
    positions[i * 3 + 2] = z;
  }

  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.BufferAttribute(positions, 3));
  geo.setAttribute('color', new THREE.BufferAttribute(colors, 3));
  const mat = new THREE.PointsMaterial({
    size: 0.28,
    vertexColors: true,
    transparent: true,
    opacity: 0.85,
    blending: THREE.AdditiveBlending,
    depthWrite: false,
  });
  const pts = new THREE.Points(geo, mat);
  scene.add(pts);

  return {
    setVisible(v) { pts.visible = v; },
    update(dt, windSpeed, aoaDeg, rho) {
      const flowSpeed = Math.max(1.5, windSpeed * 0.36);
      const aoaRad = THREE.MathUtils.degToRad(aoaDeg);
      const densityVis = rho > 0.001 ? 1.0 : 0.18;
      mat.opacity = 0.2 + 0.65 * densityVis;

      for (let i = 0; i < count; i++) {
        const s = seeds[i];
        s.x += flowSpeed * dt;
        if (s.x > 13) {
          s.x = -13;
          s.y = s.baseY;
          s.z = s.baseZ;
        }
        // Potential-flow style deflection around tilted booster cylinder
        const dx = s.x;
        const dy = s.y;
        const dz = s.z;
        const dist = Math.hypot(dx, dz);
        let speedBoost = 0;
        if (dist < 2.8 && Math.abs(dy) < 6.4) {
          const repel = (2.8 - dist) / 2.8;
          s.z += Math.sign(dz || 0.1) * repel * 3.8 * dt;
          s.y += Math.sin(aoaRad) * repel * 4.5 * dt;
          speedBoost = repel;
        }
        positions[i * 3] = s.x;
        positions[i * 3 + 1] = s.y;
        positions[i * 3 + 2] = s.z;

        // Color map: calm cyan -> bright amber in high-velocity shear region
        const heat = THREE.MathUtils.clamp((windSpeed / 150) * 0.55 + speedBoost * 0.75, 0, 1);
        colors[i * 3] = THREE.MathUtils.lerp(0.24, 1.0, heat);
        colors[i * 3 + 1] = THREE.MathUtils.lerp(0.86, 0.56, heat);
        colors[i * 3 + 2] = THREE.MathUtils.lerp(0.78, 0.28, heat);
      }
      geo.attributes.position.needsUpdate = true;
      geo.attributes.color.needsUpdate = true;
    },
  };
}

// ---------------------------------------------------------------------------
// SVG Engineering Charts (C_D/C_L Polar & CoM/CoP Stability Margin Envelope)
// ---------------------------------------------------------------------------
function renderPolarChart(svg, sweep, curAoa, curCd, curCl) {
  const W = 310, H = 175;
  const ml = 34, mr = 14, mt = 14, mb = 24;
  const pw = W - ml - mr;
  const ph = H - mt - mb;

  const mapX = (a) => ml + ((a + 30) / 60) * pw;
  const mapY = (v) => mt + ((3.2 - v) / 6.4) * ph;

  const cdPath = sweep.map((p, i) => `${i === 0 ? 'M' : 'L'}${mapX(p.aoa_deg).toFixed(1)},${mapY(p.cd).toFixed(1)}`).join(' ');
  const clPath = sweep.map((p, i) => `${i === 0 ? 'M' : 'L'}${mapX(p.aoa_deg).toFixed(1)},${mapY(p.cl).toFixed(1)}`).join(' ');

  const zeroY = mapY(0).toFixed(1);
  const zeroX = mapX(0).toFixed(1);
  const cx = mapX(curAoa).toFixed(1);
  const cyCd = mapY(curCd).toFixed(1);
  const cyCl = mapY(curCl).toFixed(1);

  svg.innerHTML = `
    <g stroke="#182a39" stroke-width="1">
      <line x1="${ml}" y1="${zeroY}" x2="${W - mr}" y2="${zeroY}" stroke="#2a4356"/>
      <line x1="${zeroX}" y1="${mt}" x2="${zeroX}" y2="${H - mb}" stroke="#2a4356"/>
      <line x1="${ml}" y1="${mapY(2).toFixed(1)}" x2="${W - mr}" y2="${mapY(2).toFixed(1)}" stroke-dasharray="3 3"/>
      <line x1="${ml}" y1="${mapY(-2).toFixed(1)}" x2="${W - mr}" y2="${mapY(-2).toFixed(1)}" stroke-dasharray="3 3"/>
    </g>
    <g fill="#6d8799" font-family="ui-monospace,monospace" font-size="9">
      <text x="${ml - 6}" y="${mapY(2) + 3}" text-anchor="end">+2</text>
      <text x="${ml - 6}" y="${Number(zeroY) + 3}" text-anchor="end">0</text>
      <text x="${ml - 6}" y="${mapY(-2) + 3}" text-anchor="end">-2</text>
      <text x="${mapX(-30)}" y="${H - 7}" text-anchor="middle">-30°</text>
      <text x="${zeroX}" y="${H - 7}" text-anchor="middle">0°</text>
      <text x="${mapX(30)}" y="${H - 7}" text-anchor="middle">+30°</text>
    </g>
    <path d="${cdPath}" fill="none" stroke="#ff8a4c" stroke-width="2"/>
    <path d="${clPath}" fill="none" stroke="#3dd68c" stroke-width="2"/>
    <line x1="${cx}" y1="${mt}" x2="${cx}" y2="${H - mb}" stroke="#eaf3f8" stroke-width="1" stroke-dasharray="3 3" opacity="0.5"/>
    <circle cx="${cx}" cy="${cyCd}" r="4.2" fill="#ff8a4c" stroke="#060b11" stroke-width="1.5"/>
    <circle cx="${cx}" cy="${cyCl}" r="4.2" fill="#3dd68c" stroke="#060b11" stroke-width="1.5"/>
  `;
}

function renderStabilityChart(svg, params, curCom, curCop) {
  const W = 310, H = 165;
  const ml = 34, mr = 14, mt = 14, mb = 24;
  const pw = W - ml - mr;
  const ph = H - mt - mb;

  const mapX = (f) => ml + f * pw;
  const mapY = (z) => mt + ((10.5 - z) / 8.5) * ph;

  const ptsCom = [];
  const ptsCop = [];
  for (let i = 0; i <= 20; i++) {
    const f = i / 20;
    const res = computeLocalAnalysis({ ...params, propellant_fraction: f });
    ptsCom.push([mapX(f), mapY(res.com_z_m)]);
    ptsCop.push([mapX(f), mapY(res.cop_z_m)]);
  }
  const toPath = (pts) => pts.map((p, i) => `${i === 0 ? 'M' : 'L'}${p[0].toFixed(1)},${p[1].toFixed(1)}`).join(' ');
  const poly = [...ptsCop, ...ptsCom.slice().reverse()].map((p) => `${p[0].toFixed(1)},${p[1].toFixed(1)}`).join(' ');

  const cx = mapX(params.propellant_fraction).toFixed(1);
  const yCom = mapY(curCom).toFixed(1);
  const yCop = mapY(curCop).toFixed(1);

  svg.innerHTML = `
    <g stroke="#182a39" stroke-width="1">
      <line x1="${ml}" y1="${mapY(8).toFixed(1)}" x2="${W - mr}" y2="${mapY(8).toFixed(1)}" stroke-dasharray="3 3"/>
      <line x1="${ml}" y1="${mapY(6).toFixed(1)}" x2="${W - mr}" y2="${mapY(6).toFixed(1)}" stroke-dasharray="3 3"/>
      <line x1="${ml}" y1="${mapY(4).toFixed(1)}" x2="${W - mr}" y2="${mapY(4).toFixed(1)}" stroke-dasharray="3 3"/>
    </g>
    <polygon points="${poly}" fill="rgba(63,220,197,0.12)"/>
    <path d="${toPath(ptsCop)}" fill="none" stroke="#3fdcc5" stroke-width="2"/>
    <path d="${toPath(ptsCom)}" fill="none" stroke="#ffd166" stroke-width="2"/>
    <line x1="${cx}" y1="${mt}" x2="${cx}" y2="${H - mb}" stroke="#eaf3f8" stroke-width="1" stroke-dasharray="3 3" opacity="0.5"/>
    <circle cx="${cx}" cy="${yCop}" r="4.2" fill="#3fdcc5" stroke="#060b11" stroke-width="1.5"/>
    <circle cx="${cx}" cy="${yCom}" r="4.2" fill="#ffd166" stroke="#060b11" stroke-width="1.5"/>
    <g fill="#6d8799" font-family="ui-monospace,monospace" font-size="9">
      <text x="${ml - 6}" y="${mapY(8) + 3}" text-anchor="end">8m</text>
      <text x="${ml - 6}" y="${mapY(6) + 3}" text-anchor="end">6m</text>
      <text x="${ml - 6}" y="${mapY(4) + 3}" text-anchor="end">4m</text>
      <text x="${mapX(0)}" y="${H - 7}" text-anchor="middle">0% Fuel</text>
      <text x="${mapX(0.5)}" y="${H - 7}" text-anchor="middle">50%</text>
      <text x="${mapX(1)}" y="${H - 7}" text-anchor="middle">100%</text>
    </g>
  `;
}

// ---------------------------------------------------------------------------
// Boot Wind Tunnel Lab
// ---------------------------------------------------------------------------
async function boot() {
  configureAppSwitcher();
  const sharedUI = await loadSharedUI();

  const el = {
    viewport: document.getElementById('wt-viewport'),
    backendBadge: document.getElementById('backend-badge'),
    backendLabel: document.getElementById('backend-label'),
    btnResetRig: document.getElementById('btn-reset-rig'),
    material: document.getElementById('wt-material'),
    planet: document.getElementById('wt-planet'),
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
    svgPolar: document.getElementById('svg-polar'),
    svgStability: document.getElementById('svg-stability'),
  };

  // Three.js Scene
  const scene = new THREE.Scene();
  scene.background = new THREE.Color(0x071018);
  const camera = new THREE.PerspectiveCamera(44, 1, 0.2, 200);
  camera.position.set(2.5, 4.5, 22);

  const renderer = new THREE.WebGLRenderer({ antialias: true });
  renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
  renderer.toneMapping = THREE.ACESFilmicToneMapping;
  renderer.toneMappingExposure = 1.15;
  el.viewport.appendChild(renderer.domElement);

  const controls = new OrbitControls(camera, renderer.domElement);
  controls.enableDamping = true;
  controls.target.set(0, 0, 0);

  scene.add(new THREE.HemisphereLight(0x9bd2ff, 0x16222d, 1.05));
  const key = new THREE.DirectionalLight(0xfff5e4, 2.3);
  key.position.set(14, 18, 16);
  const rim = new THREE.DirectionalLight(0x3fdcc5, 1.1);
  rim.position.set(-16, -6, -12);
  scene.add(key, rim);

  createWindTunnelRig(scene);

  // Articulated Booster Pivot
  const boosterMount = new THREE.Group();
  scene.add(boosterMount);
  const rocket = sharedUI?.createRealisticRocket
    ? sharedUI.createRealisticRocket({ materialPreset: 'al_li_2195' })
    : createFallbackRocket('al_li_2195');
  const rocketObj = rocket.group ?? rocket;
  boosterMount.add(rocketObj);
  rocket.setCutaway?.(true);

  // CoM & CoP Markers + Force Vectors
  const markersGroup = new THREE.Group();
  const comSphere = new THREE.Mesh(
    new THREE.SphereGeometry(0.42, 20, 16),
    new THREE.MeshBasicMaterial({ color: 0xffd166 }),
  );
  const copSphere = new THREE.Mesh(
    new THREE.SphereGeometry(0.38, 20, 16),
    new THREE.MeshBasicMaterial({ color: 0x3fdcc5 }),
  );
  const marginBar = new THREE.Mesh(
    new THREE.CylinderGeometry(0.06, 0.06, 1, 10),
    new THREE.MeshBasicMaterial({ color: 0x3fdcc5, transparent: true, opacity: 0.7 }),
  );
  markersGroup.add(comSphere, copSphere, marginBar);
  boosterMount.add(markersGroup);

  const vectorsGroup = new THREE.Group();
  const dragArrow = new THREE.ArrowHelper(new THREE.Vector3(1, 0, 0), new THREE.Vector3(), 3, 0xff8a4c, 0.85, 0.45);
  const liftArrow = new THREE.ArrowHelper(new THREE.Vector3(0, 1, 0), new THREE.Vector3(), 2, 0x3dd68c, 0.85, 0.45);
  const momentArrow = new THREE.ArrowHelper(new THREE.Vector3(0, 0, 1), new THREE.Vector3(), 2, 0x9e8cff, 0.75, 0.4);
  vectorsGroup.add(dragArrow, liftArrow, momentArrow);
  scene.add(vectorsGroup);

  const streamlines = createStreamlines(scene);

  // Check backend /api/wind-tunnel/analyze availability
  let serverOnline = false;
  try {
    const res = await fetch('/api/health', { signal: AbortSignal.timeout(1200) });
    if (res.ok && (await res.json())?.ok) {
      serverOnline = true;
      el.backendBadge.classList.remove('offline');
      el.backendBadge.classList.add('online');
      el.backendLabel.textContent = 'APOGEE Aero API Connected';
    }
  } catch { /* local solver active */ }

  let lastAnalysis = null;
  let apiDebounce = null;

  function readParams() {
    return {
      material_preset: el.material.value,
      planet: el.planet.value,
      propellant_fraction: parseFloat(el.slProp.value) / 100,
      aoa_deg: parseFloat(el.slAoa.value),
      airspeed_mps: parseFloat(el.slSpeed.value),
      altitude_m: parseFloat(el.slAlt.value) * 1000,
      grid_fin_deg: parseFloat(el.slFin.value),
    };
  }

  function applyAnalysis(params, res) {
    lastAnalysis = res;
    const mat = MATERIALS[params.material_preset] ?? MATERIALS.al_li_2195;
    el.specDensity.textContent = `${mat.density.toLocaleString()} kg/m³`;
    el.specYield.textContent = `${mat.yieldMpa} MPa`;
    el.specModulus.textContent = `${mat.modulusGpa} GPa`;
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
    el.rCom.textContent = `${res.com_z_m.toFixed(2)} m`;
    el.rCop.textContent = `${res.cop_z_m.toFixed(2)} m`;
    el.rIyy.textContent = `${Math.round(res.inertia_diag_kgm2?.[0] ?? 0).toLocaleString()} kg·m²`;

    // Update 3D Rocket orientation (freestream along +X, booster nose toward -X at AoA=0)
    const aoaRad = THREE.MathUtils.degToRad(params.aoa_deg);
    boosterMount.rotation.z = Math.PI / 2 - aoaRad;
    rocket.setMaterialPreset?.(params.material_preset);
    rocket.setTankLevels?.(params.propellant_fraction, params.propellant_fraction);
    rocket.setGridFinDeflection?.(THREE.MathUtils.degToRad(params.grid_fin_deg), 0, 0);

    // Local Y = z - 6.0 m
    const comY = res.com_z_m - 6.0;
    const copY = res.cop_z_m - 6.0;
    comSphere.position.set(0, comY, 0.72);
    copSphere.position.set(0, copY, 0.72);
    marginBar.scale.y = Math.max(0.05, Math.abs(copY - comY));
    marginBar.position.set(0, (comY + copY) * 0.5, 0.72);

    // World position of CoP for force vectors
    boosterMount.updateMatrixWorld(true);
    const copWorld = new THREE.Vector3(0, copY, 0).applyMatrix4(boosterMount.matrixWorld);
    const comWorld = new THREE.Vector3(0, comY, 0).applyMatrix4(boosterMount.matrixWorld);

    const dragLen = Math.min(7.5, Math.max(0.3, res.drag_n / 4500));
    dragArrow.position.copy(copWorld);
    dragArrow.setDirection(new THREE.Vector3(1, 0, 0));
    dragArrow.setLength(dragLen, 0.75, 0.38);

    const liftLen = Math.min(7.5, Math.max(0.3, Math.abs(res.lift_n) / 4500));
    liftArrow.position.copy(copWorld);
    liftArrow.setDirection(new THREE.Vector3(0, res.lift_n >= 0 ? 1 : -1, 0));
    liftArrow.setLength(liftLen, 0.75, 0.38);

    const momLen = Math.min(5.0, Math.max(0.3, Math.abs(res.pitching_moment_nm) / 14000));
    momentArrow.position.copy(comWorld);
    momentArrow.setDirection(new THREE.Vector3(0, 0, res.pitching_moment_nm >= 0 ? 1 : -1));
    momentArrow.setLength(momLen, 0.65, 0.34);

    // Charts
    const curCd = res.cd ?? (res.dynamic_pressure_pa > 1 ? res.drag_n / (res.dynamic_pressure_pa * Math.PI * 0.36) : 0.6);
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

    const local = sharedUI?.computeWindTunnelAnalysis
      ? sharedUI.computeWindTunnelAnalysis(params)
      : computeLocalAnalysis(params);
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

  [el.material, el.planet, el.slProp, el.slAoa, el.slSpeed, el.slAlt, el.slFin].forEach((ctrl) => {
    ctrl.addEventListener('input', recompute);
    ctrl.addEventListener('change', recompute);
  });

  el.chkStreamlines.addEventListener('change', () => streamlines.setVisible(el.chkStreamlines.checked));
  el.chkVectors.addEventListener('change', () => { vectorsGroup.visible = el.chkVectors.checked; });
  el.chkMarkers.addEventListener('change', () => { markersGroup.visible = el.chkMarkers.checked; });
  el.chkCutaway.addEventListener('change', () => rocket.setCutaway?.(el.chkCutaway.checked));

  el.btnResetRig.addEventListener('click', () => {
    el.material.value = 'al_li_2195';
    el.planet.value = 'earth';
    el.slProp.value = '45';
    el.slAoa.value = '12';
    el.slSpeed.value = '80';
    el.slAlt.value = '2.5';
    el.slFin.value = '6';
    el.chkSweep.checked = false;
    camera.position.set(2.5, 4.5, 22);
    controls.target.set(0, 0, 0);
    recompute();
  });

  const resize = () => {
    const w = el.viewport.clientWidth || 700;
    const h = el.viewport.clientHeight || 500;
    camera.aspect = w / h;
    camera.updateProjectionMatrix();
    renderer.setSize(w, h, false);
  };
  new ResizeObserver(resize).observe(el.viewport);
  resize();

  recompute();

  let last = performance.now();
  let sweepT = 0;
  function animate(now) {
    requestAnimationFrame(animate);
    const dt = Math.min(0.05, (now - last) / 1000);
    last = now;

    if (el.chkSweep.checked) {
      sweepT += dt;
      const aoa = Math.round(Math.sin(sweepT * 0.9) * 26 * 2) / 2;
      el.slAoa.value = String(aoa);
      recompute();
    }

    const speed = parseFloat(el.slSpeed.value);
    const aoa = parseFloat(el.slAoa.value);
    streamlines.update(dt, speed, aoa, lastAnalysis?.air_density_kgm3 ?? 1.0);
    controls.update();
    renderer.render(scene, camera);
  }
  requestAnimationFrame(animate);
}

boot();
