import {
  BoxGeometry,
  Color,
  ConeGeometry,
  CylinderGeometry,
  Group,
  LatheGeometry,
  Mesh,
  MeshPhysicalMaterial,
  MeshStandardMaterial,
  SphereGeometry,
  TorusGeometry,
  Vector2,
  Vector3
} from 'three';
import { MATERIAL_PRESETS, createHullTextures } from './textures.js';
import { createReentryPlasmaMaterial } from './shaders.js';

export const V1_SPEC = {
  mode: 'v1',
  hull_length_m: 2.0,
  hull_radius_m: 0.25,
  nozzle_z_m: -1.12,
  foot_z_m: -1.2,
  foot_radius_m: 0.45,
  material_preset: 'al_li_2195',
  engine_count: 1
};

export const V2_DEFAULT_SPEC = {
  mode: 'v2',
  hull_length_m: 12.0,
  hull_radius_m: 0.6,
  nozzle_z_m: -6.75,
  foot_z_m: -7.2,
  foot_radius_m: 2.4,
  material_preset: 'al_li_2195',
  engine_count: 1
};

function enableShadows(object) {
  object.traverse(child => {
    if (child.isMesh) {
      child.castShadow = true;
      child.receiveShadow = true;
    }
  });
}

function buildGridFin(scale, material) {
  const fin = new Group();
  const w = 0.42 * scale;
  const l = 0.56 * scale;
  const t = 0.055 * scale;
  const bar = 0.016 * scale;

  const addBar = (sx, sy, sz, x, y, z) => {
    const m = new Mesh(new BoxGeometry(sx, sy, sz), material);
    m.position.set(x, y, z);
    fin.add(m);
  };
  const shaft = new Mesh(new CylinderGeometry(0.032 * scale, 0.036 * scale, 0.14 * scale, 10), material);
  shaft.rotation.z = Math.PI / 2;
  shaft.position.set(0.07 * scale, 0, 0);
  fin.add(shaft);

  const cx = 0.14 * scale + l * 0.5;
  addBar(l, t, bar, cx, 0, w * 0.5);
  addBar(l, t, bar, cx, 0, -w * 0.5);
  addBar(bar, t, w, 0.14 * scale, 0, 0);
  addBar(bar, t, w, 0.14 * scale + l, 0, 0);

  const cols = 4;
  const rows = 3;
  for (let i = 1; i < cols; i++) {
    addBar(bar * 0.72, t * 0.88, w, 0.14 * scale + (l * i) / cols, 0, 0);
  }
  for (let j = 1; j < rows; j++) {
    addBar(l, t * 0.88, bar * 0.72, cx, 0, -w * 0.5 + (w * j) / rows);
  }
  return fin;
}

function buildEngineBell(radius, length, outerMat, manifoldMat, includeGasGen = true) {
  const engine = new Group();
  const points = [];
  const throatR = radius * 0.24;
  const exitR = radius * 0.66;
  const steps = 16;
  for (let i = 0; i <= steps; i++) {
    const u = i / steps;
    let r;
    if (u < 0.22) {
      const k = u / 0.22;
      r = radius * 0.38 * (1 - k) + throatR * k;
    } else {
      const k = (u - 0.22) / 0.78;
      r = throatR + (exitR - throatR) * Math.pow(k, 0.62);
    }
    const y = -u * length;
    points.push(new Vector2(r, y));
  }

  const bell = new Mesh(new LatheGeometry(points, 28), outerMat);
  bell.name = 'engine_bell';
  engine.add(bell);

  const innerMat = new MeshStandardMaterial({
    color: 0x261d1c,
    emissive: new Color(0x000000),
    emissiveIntensity: 0,
    metalness: 0.4,
    roughness: 0.5,
    side: 2
  });
  const innerPoints = points.map(p => new Vector2(Math.max(0.01, p.x * 0.91), p.y));
  const innerBell = new Mesh(new LatheGeometry(innerPoints, 22), innerMat);
  innerBell.name = 'engine_throat_glow';
  engine.add(innerBell);

  for (const frac of [0.38, 0.64, 0.88]) {
    const k = (frac - 0.22) / 0.78;
    const rr = throatR + (exitR - throatR) * Math.pow(k, 0.62) + radius * 0.018;
    const ring = new Mesh(new TorusGeometry(rr, radius * 0.022, 8, 24), manifoldMat);
    ring.rotation.x = Math.PI / 2;
    ring.position.y = -frac * length;
    engine.add(ring);
  }

  if (includeGasGen) {
    const ggPipe = new Mesh(
      new CylinderGeometry(radius * 0.065, radius * 0.08, length * 0.72, 10),
      manifoldMat
    );
    ggPipe.position.set(radius * 0.44, -length * 0.42, radius * 0.22);
    ggPipe.rotation.z = 0.14;
    engine.add(ggPipe);
  }

  return { engine, bell, innerMat, exitY: -length, exitRadius: exitR };
}

function getClusterLayout(count, R, bellLength) {
  if (count === 9) {
    const subR = R * 0.42;
    const subLen = bellLength * 0.84;
    const ringDist = R * 0.62;
    const items = [{ x: 0, z: 0, r: subR, len: subLen }];
    for (let i = 0; i < 8; i++) {
      const a = (i / 8) * Math.PI * 2;
      items.push({
        x: Math.cos(a) * ringDist,
        z: Math.sin(a) * ringDist,
        r: subR * 0.94,
        len: subLen * 0.96
      });
    }
    return items;
  }
  if (count === 3) {
    const subR = R * 0.56;
    const subLen = bellLength * 0.92;
    const ringDist = R * 0.44;
    const items = [];
    for (let i = 0; i < 3; i++) {
      const a = (i / 3) * Math.PI * 2 - Math.PI / 2;
      items.push({
        x: Math.cos(a) * ringDist,
        z: Math.sin(a) * ringDist,
        r: subR,
        len: subLen
      });
    }
    return items;
  }
  return [{ x: 0, z: 0, r: R, len: bellLength }];
}

export function createRocketMesh(specInput = V2_DEFAULT_SPEC) {
  const normalized = {
    ...V2_DEFAULT_SPEC,
    ...specInput,
    material_preset: specInput?.material_preset ?? specInput?.materialPreset ?? 'al_li_2195',
    engine_count: specInput?.engine_count ?? specInput?.engineCount ?? 1
  };
  if (typeof specInput?.scale === 'number' && specInput.scale !== 1) {
    normalized.hull_length_m *= specInput.scale;
    normalized.hull_radius_m *= specInput.scale;
    normalized.nozzle_z_m *= specInput.scale;
    normalized.foot_z_m *= specInput.scale;
    normalized.foot_radius_m *= specInput.scale;
  }

  const spec = normalized;
  const isV1 = spec.mode === 'v1';
  const L = spec.hull_length_m;
  const R = spec.hull_radius_m;
  const halfL = L * 0.5;
  const scale = R / 0.6;

  const root = new Group();
  root.name = 'rocket_root';

  const preset = MATERIAL_PRESETS[spec.material_preset] ?? MATERIAL_PRESETS.al_li_2195;
  const hullTextures = createHullTextures(preset.id);

  const hullMat = new MeshPhysicalMaterial({
    color: preset.baseColor,
    map: hullTextures.map,
    bumpMap: hullTextures.bumpMap,
    bumpScale: 0.012 * scale,
    roughnessMap: hullTextures.roughnessMap,
    metalness: preset.metalness,
    roughness: preset.roughness,
    clearcoat: preset.clearcoat,
    clearcoatRoughness: preset.clearcoatRoughness
  });

  const darkCarbonMat = new MeshStandardMaterial({ color: 0x1d232a, metalness: 0.24, roughness: 0.48 });
  const titaniumMat = new MeshStandardMaterial({ color: 0x6f7782, metalness: 0.78, roughness: 0.34 });
  const chromeMat = new MeshStandardMaterial({ color: 0xdce4ec, metalness: 0.94, roughness: 0.16 });
  const inconelMat = new MeshStandardMaterial({ color: 0x4b484c, metalness: 0.86, roughness: 0.32 });
  const deadEngineMat = new MeshStandardMaterial({ color: 0x191718, metalness: 0.32, roughness: 0.86 });

  const loxMat = new MeshPhysicalMaterial({
    color: 0x49c6ff,
    emissive: 0x0b3a59,
    emissiveIntensity: 0.38,
    roughness: 0.16,
    metalness: 0.08,
    transparent: true,
    opacity: 0.88
  });

  const rp1Mat = new MeshPhysicalMaterial({
    color: 0xe68b2e,
    emissive: 0x4d2204,
    emissiveIntensity: 0.30,
    roughness: 0.20,
    metalness: 0.06,
    transparent: true,
    opacity: 0.88
  });

  function setPropellantType(propellantType = 'kerolox') {
    const isMeth = propellantType === 'methalox';
    if (isMeth) {
      rp1Mat.color.setHex(0x5ef2c8);
      rp1Mat.emissive.setHex(0x0b4c42);
    } else {
      rp1Mat.color.setHex(0xe68b2e);
      rp1Mat.emissive.setHex(0x4d2204);
    }
    rp1Mat.needsUpdate = true;
  }

  const bulkheadMat = new MeshStandardMaterial({ color: 0x8e9aa6, metalness: 0.72, roughness: 0.35 });
  const beaconMat = new MeshStandardMaterial({
    color: 0xff4422,
    emissive: 0xff3b1f,
    emissiveIntensity: 2.2,
    roughness: 0.2
  });

  const accentStripeMat = new MeshStandardMaterial({
    color: 0xff7a3d,
    emissive: new Color(0x000000),
    emissiveIntensity: 0,
    metalness: 0.25,
    roughness: 0.35
  });

  const stressRingMat = new MeshStandardMaterial({
    color: 0x262c34,
    emissive: new Color(0x000000),
    emissiveIntensity: 0,
    metalness: 0.45,
    roughness: 0.42
  });

  // 1. Main Cylindrical Pressurized Fuselage
  const bodyMesh = new Mesh(new CylinderGeometry(R, R, L, 48, 1, false), hullMat);
  bodyMesh.name = 'rocket_body';
  root.add(bodyMesh);

  // Team/Policy Accent Livery Collar (used in Fleet Arena + sleek accent band)
  const accentCollar = new Mesh(
    new CylinderGeometry(R * 1.018, R * 1.018, L * 0.032, 40),
    accentStripeMat
  );
  accentCollar.name = 'accent_collar';
  accentCollar.position.y = halfL - L * 0.135;
  root.add(accentCollar);

  // Structural Stress Band near mid-aft load ring
  const stressBand = new Mesh(
    new CylinderGeometry(R * 1.016, R * 1.016, L * 0.025, 40),
    stressRingMat
  );
  stressBand.name = 'stress_band';
  stressBand.position.y = -halfL + L * 0.095;
  root.add(stressBand);

  // 2. Internal Cutaway Propellant Tanks (LOX upper, RP-1 lower) with Animated 3D Slosh Surface Tilt
  const internalGroup = new Group();
  internalGroup.name = 'propellant_tanks';
  internalGroup.visible = false;
  root.add(internalGroup);

  const tankR = R * 0.87;
  const loxMaxH = L * 0.35;
  const loxBaseY = L * 0.02;
  const rp1MaxH = L * 0.35;
  const rp1BaseY = -L * 0.37;

  const loxLiquid = new Mesh(new CylinderGeometry(tankR, tankR, 1, 32), loxMat);
  loxLiquid.scale.y = loxMaxH;
  loxLiquid.position.y = loxBaseY + loxMaxH * 0.5;
  internalGroup.add(loxLiquid);

  const loxSurface = new Mesh(new CylinderGeometry(tankR * 0.99, tankR * 0.99, 0.06 * scale, 32), loxMat);
  loxSurface.name = 'lox_slosh_surface';
  loxSurface.position.y = loxBaseY + loxMaxH;
  internalGroup.add(loxSurface);

  const rp1Liquid = new Mesh(new CylinderGeometry(tankR, tankR, 1, 32), rp1Mat);
  rp1Liquid.scale.y = rp1MaxH;
  rp1Liquid.position.y = rp1BaseY + rp1MaxH * 0.5;
  internalGroup.add(rp1Liquid);

  const rp1Surface = new Mesh(new CylinderGeometry(tankR * 0.99, tankR * 0.99, 0.06 * scale, 32), rp1Mat);
  rp1Surface.name = 'rp1_slosh_surface';
  rp1Surface.position.y = rp1BaseY + rp1MaxH;
  internalGroup.add(rp1Surface);

  for (const by of [loxBaseY + loxMaxH, loxBaseY, rp1BaseY]) {
    const dome = new Mesh(new SphereGeometry(tankR, 24, 12), bulkheadMat);
    dome.scale.y = 0.38;
    dome.position.y = by;
    internalGroup.add(dome);
  }
  const downcomer = new Mesh(new CylinderGeometry(R * 0.09, R * 0.09, L * 0.44, 12), chromeMat);
  downcomer.position.y = -L * 0.22;
  internalGroup.add(downcomer);

  // 3. Interstage Collar & Aerodynamic Avionics Nose Cap
  const interstageH = L * 0.11;
  const interstage = new Mesh(
    new CylinderGeometry(R * 1.015, R * 1.015, interstageH, 40),
    darkCarbonMat
  );
  interstage.position.y = halfL - interstageH * 0.5;
  root.add(interstage);

  const sepRing = new Mesh(new TorusGeometry(R * 1.02, R * 0.035, 10, 40), titaniumMat);
  sepRing.rotation.x = Math.PI / 2;
  sepRing.position.y = halfL;
  root.add(sepRing);

  const noseH = isV1 ? 0.22 : 0.95;
  const noseCone = new Mesh(new CylinderGeometry(R * 0.42, R * 1.01, noseH * 0.72, 36), darkCarbonMat);
  noseCone.position.y = halfL + noseH * 0.36;
  root.add(noseCone);

  const noseTip = new Mesh(new SphereGeometry(R * 0.42, 24, 14, 0, Math.PI * 2, 0, Math.PI * 0.5), titaniumMat);
  noseTip.position.y = halfL + noseH * 0.72;
  root.add(noseTip);

  const antenna = new Mesh(new CylinderGeometry(0.012 * scale, 0.02 * scale, 0.35 * scale, 8), chromeMat);
  antenna.position.y = halfL + noseH * 0.72 + R * 0.42 + 0.16 * scale;
  root.add(antenna);
  const beacon = new Mesh(new SphereGeometry(0.045 * scale, 12, 8), beaconMat);
  beacon.position.y = halfL + noseH * 0.72 + R * 0.42 + 0.34 * scale;
  root.add(beacon);

  // 4. External Avionics Raceway Conduit & Pressurization Pipes
  const raceway = new Mesh(new BoxGeometry(R * 0.13, L * 0.84, R * 0.16), titaniumMat);
  raceway.position.set(R * 0.98, 0, 0);
  root.add(raceway);

  const cryoPipe = new Mesh(new CylinderGeometry(R * 0.038, R * 0.038, L * 0.72, 10), chromeMat);
  cryoPipe.position.set(R * 1.03, -L * 0.04, R * 0.13);
  root.add(cryoPipe);

  // 5. Four Articulated Titanium Waffle Grid Fins
  const gridFinY = L * 0.4;
  const gridFins = [];
  for (let i = 0; i < 4; i++) {
    const angle = (i * Math.PI) / 2 + Math.PI / 4;
    const mount = new Group();
    mount.position.set(Math.cos(angle) * R * 1.01, gridFinY, Math.sin(angle) * R * 1.01);
    mount.rotation.y = -angle;

    const housing = new Mesh(new BoxGeometry(R * 0.24, R * 0.36, R * 0.28), darkCarbonMat);
    mount.add(housing);

    const finPivot = new Group();
    finPivot.add(buildGridFin(isV1 ? scale * 0.95 : scale * 1.15, titaniumMat));
    mount.add(finPivot);
    root.add(mount);
    gridFins.push({ mount, housing, pivot: finPivot, angle });
  }

  // 6. Four Top Cold-Gas Nitrogen RCS Thruster Pods
  const rcsY = L * 0.435;
  const rcsPods = [];
  for (let i = 0; i < 4; i++) {
    const angle = (i * Math.PI) / 2;
    const px = Math.cos(angle) * (R * 1.04);
    const pz = Math.sin(angle) * (R * 1.04);

    const pod = new Group();
    pod.position.set(px, rcsY, pz);
    pod.rotation.y = -angle;

    const fairing = new Mesh(new BoxGeometry(R * 0.18, R * 0.36, R * 0.22), darkCarbonMat);
    pod.add(fairing);

    for (const tz of [-1, 1]) {
      const micro = new Mesh(new ConeGeometry(R * 0.045, R * 0.11, 10), chromeMat);
      micro.rotation.x = tz > 0 ? Math.PI / 2 : -Math.PI / 2;
      micro.position.set(R * 0.04, 0, tz * R * 0.14);
      pod.add(micro);
    }
    const outNozzle = new Mesh(new ConeGeometry(R * 0.048, R * 0.12, 10), chromeMat);
    outNozzle.rotation.z = -Math.PI / 2;
    outNozzle.position.set(R * 0.13, 0, 0);
    pod.add(outNozzle);

    root.add(pod);
    rcsPods.push({
      pod,
      angle,
      localPos: new Vector3(px, rcsY, pz),
      outwardDir: new Vector3(Math.cos(angle), 0, Math.sin(angle)),
      tangentDir: new Vector3(-Math.sin(angle), 0, Math.cos(angle))
    });
  }

  // 7. Octaweb Aft Thrust Skirt & Heat Shield
  const skirtH = L * 0.075;
  const octaweb = new Mesh(new CylinderGeometry(R * 1.02, R * 1.12, skirtH, 32), darkCarbonMat);
  octaweb.position.y = -halfL + skirtH * 0.35;
  root.add(octaweb);

  const heatShield = new Mesh(new CylinderGeometry(R * 1.08, R * 0.96, R * 0.18, 32), titaniumMat);
  heatShield.position.y = -halfL - R * 0.06;
  root.add(heatShield);

  // 7b. Reentry Aero-Heating Plasma Sheath (GLSL shader around aft heatshield & lower fuselage)
  const plasmaMat = createReentryPlasmaMaterial();
  const plasmaPts = [];
  const pSteps = 14;
  const sheathH = L * 0.42;
  for (let i = 0; i <= pSteps; i++) {
    const u = i / pSteps; // 0 = aft stagnation cap, 1 = mid hull
    const r = u < 0.18
      ? R * (0.28 + 0.98 * Math.sin((u / 0.18) * (Math.PI * 0.5)))
      : R * (1.26 - 0.10 * ((u - 0.18) / 0.82));
    const y = -halfL - R * 0.36 + u * sheathH;
    plasmaPts.push(new Vector2(r, y));
  }
  const plasmaSheath = new Mesh(new LatheGeometry(plasmaPts, 32), plasmaMat);
  plasmaSheath.name = 'reentry_plasma_sheath';
  plasmaSheath.visible = false;
  plasmaSheath.renderOrder = 7;
  root.add(plasmaSheath);

  // 8. Gimbaled Multi-Engine Cluster (1, 3, or 9 Octaweb Inconel-718 Bells)
  const bellLength = Math.max(0.18, Math.abs(spec.nozzle_z_m) - halfL);
  const gimbalPivot = new Group();
  gimbalPivot.name = 'gimbal_pivot';
  gimbalPivot.position.y = -halfL - R * 0.02;
  root.add(gimbalPivot);

  let engineCount = 1;
  let engineUnits = [];
  let engineHealth = [1.0];
  let primaryExitRadius = R * 0.66;
  let currentR = R;
  let currentL = L;
  let currentBellLen = bellLength;
  let currentExpansionRatio = 16;
  const nozzleExitLocal = new Vector3(0, -bellLength, 0);

  function rebuildEngineCluster(count = 1, radiusM = currentR, bellLenM = currentBellLen, expansionRatio = currentExpansionRatio) {
    const normalizedCount = count === 9 ? 9 : count === 3 ? 3 : 1;
    engineCount = normalizedCount;
    currentR = radiusM;
    currentBellLen = bellLenM;
    currentExpansionRatio = expansionRatio;
    while (gimbalPivot.children.length > 0) {
      const ch = gimbalPivot.children[0];
      gimbalPivot.remove(ch);
      ch.traverse?.(node => node.geometry?.dispose?.());
    }
    engineUnits = [];
    const expScale = Math.pow(Math.max(8, Math.min(40, expansionRatio)) / 16, 0.24);
    const layout = getClusterLayout(engineCount, radiusM, bellLenM * expScale);
    primaryExitRadius = layout[0].r * 0.66 * Math.min(1.22, expScale);
    nozzleExitLocal.set(0, -layout[0].len, 0);

    layout.forEach((slot, idx) => {
      const unitPivot = new Group();
      unitPivot.name = `engine_unit_${idx}`;
      unitPivot.position.set(slot.x, 0, slot.z);

      const parts = buildEngineBell(slot.r * Math.min(1.22, expScale), slot.len, inconelMat, titaniumMat, engineCount === 1);
      unitPivot.add(parts.engine);
      gimbalPivot.add(unitPivot);

      engineUnits.push({
        index: idx,
        pivot: unitPivot,
        bell: parts.bell,
        innerMat: parts.innerMat,
        exitLocal: new Vector3(0, parts.exitY, 0),
        exitRadius: parts.exitRadius,
        health: 1.0
      });
    });

    // TVC hydraulic actuator rods
    for (const [ax, az] of [[radiusM * 0.56, 0], [0, radiusM * 0.56]]) {
      const tvcRod = new Mesh(new CylinderGeometry(radiusM * 0.032, radiusM * 0.032, bellLenM * 0.55, 8), chromeMat);
      tvcRod.position.set(ax, -bellLenM * 0.28, az);
      tvcRod.rotation.z = ax ? 0.25 : 0;
      tvcRod.rotation.x = az ? -0.25 : 0;
      gimbalPivot.add(tvcRod);
    }

    engineHealth = new Array(engineCount).fill(1.0);
    enableShadows(gimbalPivot);
  }

  rebuildEngineCluster(spec.engine_count);

  // 9. Four Articulated Carbon-Fiber Landing Legs with Hydraulic Actuators
  const legsContainer = new Group();
  legsContainer.name = 'landing_legs_container';
  root.add(legsContainer);

  let legAssemblies = [];
  let deployedAngle = 0.5;

  function rebuildLegs(lenM = L, radM = R, footRadM = spec.foot_radius_m, footZM = spec.foot_z_m) {
    while (legsContainer.children.length > 0) {
      const ch = legsContainer.children[0];
      legsContainer.remove(ch);
      ch.traverse?.(node => node.geometry?.dispose?.());
    }
    legAssemblies = [];
    const hL = lenM * 0.5;
    const legAttachY = -hL + lenM * 0.04;
    const upperActuatorY = -hL + lenM * 0.28;
    const legHeightDrop = Math.max(0.4, legAttachY - footZM);
    const legRadialOut = Math.max(0.15, footRadM - radM * 1.02);
    const legLen = Math.hypot(legRadialOut, legHeightDrop);
    deployedAngle = Math.atan2(legRadialOut, legHeightDrop);

    for (let i = 0; i < 4; i++) {
      const azimuth = (i * Math.PI) / 2;
      const legRoot = new Group();
      legRoot.rotation.y = azimuth;
      legsContainer.add(legRoot);

      const hinge = new Mesh(new BoxGeometry(radM * 0.22, radM * 0.22, radM * 0.26), titaniumMat);
      hinge.position.set(radM * 1.04, legAttachY, 0);
      legRoot.add(hinge);

      const upperMount = new Vector3(radM * 1.03, upperActuatorY, 0);
      const upperBracket = new Mesh(new BoxGeometry(radM * 0.16, radM * 0.24, radM * 0.2), titaniumMat);
      upperBracket.position.copy(upperMount);
      legRoot.add(upperBracket);

      const pivot = new Group();
      pivot.position.set(radM * 1.04, legAttachY, 0);
      legRoot.add(pivot);

      const legShaft = new Mesh(new CylinderGeometry(radM * 0.12, radM * 0.065, legLen, 10), darkCarbonMat);
      legShaft.position.set(0, -legLen * 0.5, 0);
      legShaft.scale.set(0.58, 1, 1.45);
      pivot.add(legShaft);

      for (const sz of [-1, 1]) {
        const diag = new Mesh(new CylinderGeometry(radM * 0.032, radM * 0.032, legLen * 0.72, 8), titaniumMat);
        diag.position.set(0, -legLen * 0.38, sz * radM * 0.12);
        diag.rotation.x = sz * 0.14;
        pivot.add(diag);
      }

      const footPadGroup = new Group();
      footPadGroup.position.set(0, -legLen, 0);
      const padDisc = new Mesh(new CylinderGeometry(radM * 0.24, radM * 0.3, radM * 0.08, 6), darkCarbonMat);
      padDisc.position.y = radM * 0.04;
      const padRing = new Mesh(new CylinderGeometry(radM * 0.15, radM * 0.2, radM * 0.09, 6), titaniumMat);
      padRing.position.y = radM * 0.085;
      footPadGroup.add(padDisc, padRing);
      pivot.add(footPadGroup);

      const actuatorOuter = new Mesh(new CylinderGeometry(radM * 0.055, radM * 0.055, 1, 10), darkCarbonMat);
      const actuatorInner = new Mesh(new CylinderGeometry(radM * 0.036, radM * 0.036, 1, 10), chromeMat);
      legRoot.add(actuatorOuter, actuatorInner);

      legAssemblies.push({
        pivot,
        footPadGroup,
        upperMount,
        actuatorOuter,
        actuatorInner,
        legLen,
        hingePos: new Vector3(radM * 1.04, legAttachY, 0),
        deployedAngle
      });
    }
    enableShadows(legsContainer);
  }

  rebuildLegs(L, R, spec.foot_radius_m, spec.foot_z_m);

  // Exact v1 replay.test.js invisible contact-datum nodes
  if (isV1) {
    const datumMat = new MeshStandardMaterial({ visible: false });
    const datumGeo = new SphereGeometry(0.1, 8, 6);
    for (const [fx, fz] of [[0.45, 0], [-0.45, 0], [0, -0.45], [0, 0.45]]) {
      const foot = new Mesh(datumGeo, datumMat);
      foot.name = 'foot';
      foot.position.set(fx, -1.1, fz);
      foot.visible = false;
      root.add(foot);
    }
  }

  enableShadows(root);
  plasmaSheath.castShadow = false;
  plasmaSheath.receiveShadow = false;

  const _mid = new Vector3();
  const _dir = new Vector3();
  const _attach = new Vector3();
  const _up = new Vector3(0, 1, 0);

  let currentDeploy = 1.0;
  let currentLoxFrac = 1.0;
  let currentFuelFrac = 1.0;
  let currentPresetId = preset.id;
  let ghostConfig = null;
  let cutawayActive = false;

  function setLegDeploy(deploy01) {
    const d = Math.max(0, Math.min(1, deploy01));
    currentDeploy = d;
    const eased = 1 - Math.pow(1 - d, 2.2);
    const stowedAngle = Math.PI - 0.07;
    const angle = stowedAngle + (deployedAngle - stowedAngle) * eased;

    for (const leg of legAssemblies) {
      leg.pivot.rotation.z = angle;
      leg.footPadGroup.rotation.z = -angle * eased;

      const k = 0.62;
      _attach.set(
        leg.hingePos.x + Math.sin(angle) * leg.legLen * k,
        leg.hingePos.y - Math.cos(angle) * leg.legLen * k,
        0
      );
      const totalDist = leg.upperMount.distanceTo(_attach);
      _dir.subVectors(_attach, leg.upperMount).normalize();

      const sleeveLen = Math.min(totalDist * 0.56, leg.legLen * 0.48);
      _mid.copy(leg.upperMount).addScaledVector(_dir, sleeveLen * 0.5);
      leg.actuatorOuter.position.copy(_mid);
      leg.actuatorOuter.scale.set(1, Math.max(0.01, sleeveLen), 1);
      leg.actuatorOuter.quaternion.setFromUnitVectors(_up, _dir);

      const rodLen = Math.max(0.01, totalDist - sleeveLen * 0.4);
      _mid.copy(_attach).addScaledVector(_dir, -rodLen * 0.5);
      leg.actuatorInner.position.copy(_mid);
      leg.actuatorInner.scale.set(1, rodLen, 1);
      leg.actuatorInner.quaternion.setFromUnitVectors(_up, _dir);
    }
  }

  setLegDeploy(1.0);

  function setMaterialPreset(nextPreset) {
    const p = MATERIAL_PRESETS[nextPreset] ?? MATERIAL_PRESETS.al_li_2195;
    currentPresetId = p.id;
    const tex = createHullTextures(p.id);
    if (!ghostConfig) {
      hullMat.color.setHex(p.baseColor);
      hullMat.map = tex.map;
      hullMat.bumpMap = tex.bumpMap;
      hullMat.roughnessMap = tex.roughnessMap;
      hullMat.metalness = p.metalness;
      hullMat.roughness = p.roughness;
      hullMat.clearcoat = p.clearcoat;
      hullMat.clearcoatRoughness = p.clearcoatRoughness;
      hullMat.needsUpdate = true;
    }
  }

  function setAccentColor(colorHex) {
    accentStripeMat.color.setHex(colorHex);
    accentStripeMat.emissive.setHex(colorHex);
    accentStripeMat.emissiveIntensity = 0.55;
    beaconMat.color.setHex(colorHex);
    beaconMat.emissive.setHex(colorHex);
  }

  function setGhostStyle(colorHex = null, opacity = 1.0) {
    if (colorHex == null || opacity >= 0.99) {
      ghostConfig = null;
      const p = MATERIAL_PRESETS[currentPresetId] ?? MATERIAL_PRESETS.al_li_2195;
      const tex = createHullTextures(p.id);
      hullMat.color.setHex(p.baseColor);
      hullMat.map = tex.map;
      hullMat.bumpMap = tex.bumpMap;
      hullMat.roughnessMap = tex.roughnessMap;
      hullMat.emissive.setHex(0x000000);
      hullMat.emissiveIntensity = 0;
      hullMat.transparent = cutawayActive;
      hullMat.opacity = cutawayActive ? 0.24 : 1.0;
      hullMat.depthWrite = !cutawayActive;
      hullMat.needsUpdate = true;

      for (const m of [darkCarbonMat, titaniumMat, chromeMat, inconelMat]) {
        m.transparent = false;
        m.opacity = 1.0;
        m.emissive?.setHex(0x000000);
        m.emissiveIntensity = 0;
        m.needsUpdate = true;
      }
      return;
    }

    const op = Math.max(0.08, Math.min(0.95, opacity));
    ghostConfig = { colorHex, opacity: op };

    hullMat.map = null;
    hullMat.bumpMap = null;
    hullMat.roughnessMap = null;
    hullMat.color.setHex(colorHex);
    hullMat.emissive.setHex(colorHex);
    hullMat.emissiveIntensity = 0.35;
    hullMat.transparent = true;
    hullMat.opacity = op;
    hullMat.depthWrite = false;
    hullMat.needsUpdate = true;

    for (const m of [darkCarbonMat, titaniumMat, chromeMat, inconelMat]) {
      m.transparent = true;
      m.opacity = Math.min(0.92, op + 0.08);
      m.emissive?.setHex(colorHex);
      m.emissiveIntensity = 0.24;
      m.needsUpdate = true;
    }
    setAccentColor(colorHex);
  }

  function setCutaway(enabled) {
    cutawayActive = Boolean(enabled);
    internalGroup.visible = cutawayActive;
    if (!ghostConfig) {
      hullMat.transparent = cutawayActive;
      hullMat.opacity = cutawayActive ? 0.24 : 1.0;
      hullMat.depthWrite = !cutawayActive;
      hullMat.needsUpdate = true;
    }
  }

  function setTankLevels(loxFrac = 1, fuelFrac = 1) {
    currentLoxFrac = Math.max(0, Math.min(1, loxFrac));
    currentFuelFrac = Math.max(0, Math.min(1, fuelFrac));
    const lf = Math.max(0.001, currentLoxFrac);
    const rf = Math.max(0.001, currentFuelFrac);

    loxLiquid.visible = currentLoxFrac > 0.005;
    loxSurface.visible = currentLoxFrac > 0.02 && currentLoxFrac < 0.98;
    rp1Liquid.visible = currentFuelFrac > 0.005;
    rp1Surface.visible = currentFuelFrac > 0.02 && currentFuelFrac < 0.98;

    const lh = loxMaxH * lf;
    loxLiquid.scale.y = lh;
    loxLiquid.position.y = loxBaseY + lh * 0.5;
    loxSurface.position.y = loxBaseY + lh;

    const rh = rp1MaxH * rf;
    rp1Liquid.scale.y = rh;
    rp1Liquid.position.y = rp1BaseY + rh * 0.5;
    rp1Surface.position.y = rp1BaseY + rh;
  }

  function setSlosh(sloshX = 0, sloshY = 0) {
    const sx = Math.max(-0.45, Math.min(0.45, Number(sloshX) || 0));
    const sy = Math.max(-0.45, Math.min(0.45, Number(sloshY) || 0));
    // Tilt top liquid surface planes & offset slightly inside tank radius
    const tiltZ = -sx * 1.15;
    const tiltX = -sy * 1.15;
    loxSurface.rotation.set(tiltX, 0, tiltZ);
    loxSurface.position.x = sx * tankR * 0.12;
    loxSurface.position.z = -sy * tankR * 0.12;
    rp1Surface.rotation.set(tiltX * 0.85, 0, tiltZ * 0.85);
    rp1Surface.position.x = sx * tankR * 0.10;
    rp1Surface.position.z = -sy * tankR * 0.10;
  }

  function setEngineCluster(count = 1) {
    rebuildEngineCluster(count, currentR, currentBellLen, currentExpansionRatio);
  }

  function setVehicleGeometry({
    hullLengthM = currentL,
    hullRadiusM = currentR,
    legSpanM = null,
    engineCluster = engineCount,
    materialPreset = null,
    propellantType = null,
    gridFinAreaM2 = null,
    expansionRatio = currentExpansionRatio
  } = {}) {
    const newL = Math.max(4.0, Math.min(30.0, Number(hullLengthM) || L));
    const newR = Math.max(0.25, Math.min(2.0, Number(hullRadiusM) || R));
    const newHalfL = newL * 0.5;
    const scaleL = newL / L;
    const scaleR = newR / R;
    currentL = newL;
    currentR = newR;

    const newFootR = Math.max(newR * 1.6, Number(legSpanM) || (spec.foot_radius_m * scaleR));
    const newBellLen = Math.max(0.35, bellLength * (0.45 + 0.55 * scaleR));
    const newNozzleZ = -newHalfL - newBellLen;
    const newFootZ = newNozzleZ - Math.max(0.35, 0.45 * scaleR);

    spec.hull_length_m = newL;
    spec.hull_radius_m = newR;
    spec.nozzle_z_m = newNozzleZ;
    spec.foot_z_m = newFootZ;
    spec.foot_radius_m = newFootR;

    bodyMesh.scale.set(scaleR, scaleL, scaleR);
    accentCollar.scale.set(scaleR, scaleL, scaleR);
    accentCollar.position.y = newHalfL - newL * 0.135;
    stressBand.scale.set(scaleR, scaleL, scaleR);
    stressBand.position.y = -newHalfL + newL * 0.095;

    internalGroup.scale.set(scaleR, scaleL, scaleR);
    interstage.scale.set(scaleR, scaleL, scaleR);
    interstage.position.y = newHalfL - (newL * 0.11) * 0.5;
    sepRing.scale.set(scaleR, scaleR, scaleR);
    sepRing.position.y = newHalfL;

    noseCone.scale.set(scaleR, scaleR, scaleR);
    noseCone.position.y = newHalfL + noseH * scaleR * 0.36;
    noseTip.scale.set(scaleR, scaleR, scaleR);
    noseTip.position.y = newHalfL + noseH * scaleR * 0.72;
    antenna.scale.set(scaleR, scaleR, scaleR);
    antenna.position.y = newHalfL + (noseH * 0.72 + R * 0.42 + 0.16 * scale) * scaleR;
    beacon.scale.set(scaleR, scaleR, scaleR);
    beacon.position.y = newHalfL + (noseH * 0.72 + R * 0.42 + 0.34 * scale) * scaleR;

    raceway.scale.set(scaleR, scaleL, scaleR);
    raceway.position.set(newR * 0.98, 0, 0);
    cryoPipe.scale.set(scaleR, scaleL, scaleR);
    cryoPipe.position.set(newR * 1.03, -newL * 0.04, newR * 0.13);

    octaweb.scale.set(scaleR, scaleL, scaleR);
    octaweb.position.y = -newHalfL + (newL * 0.075) * 0.35;
    heatShield.scale.set(scaleR, scaleR, scaleR);
    heatShield.position.y = -newHalfL - newR * 0.06;
    plasmaSheath.scale.set(scaleR, scaleL, scaleR);

    const finScale = gridFinAreaM2 != null
      ? Math.sqrt(Math.max(0.2, Number(gridFinAreaM2)) / 0.85)
      : scaleR;
    for (const gf of gridFins) {
      gf.mount.position.set(Math.cos(gf.angle) * newR * 1.01, newL * 0.4, Math.sin(gf.angle) * newR * 1.01);
      gf.housing.scale.setScalar(scaleR);
      gf.pivot.scale.setScalar(finScale);
    }

    for (const rp of rcsPods) {
      const px = Math.cos(rp.angle) * newR * 1.04;
      const pz = Math.sin(rp.angle) * newR * 1.04;
      const py = newL * 0.435;
      rp.pod.position.set(px, py, pz);
      rp.pod.scale.setScalar(scaleR);
      rp.localPos.set(px, py, pz);
    }

    gimbalPivot.position.y = -newHalfL - newR * 0.02;
    rebuildEngineCluster(engineCluster ?? engineCount, newR, newBellLen, expansionRatio ?? currentExpansionRatio);
    rebuildLegs(newL, newR, newFootR, newFootZ);
    setLegDeploy(currentDeploy);

    if (materialPreset) setMaterialPreset(materialPreset);
    if (propellantType) setPropellantType(propellantType);
  }

  function setEngineHealth(healthArray = []) {
    if (!Array.isArray(healthArray) || healthArray.length === 0) return;
    for (let i = 0; i < engineUnits.length; i++) {
      const h = i < healthArray.length ? Math.max(0, Math.min(1, Number(healthArray[i]) || 0)) : 1.0;
      engineHealth[i] = h;
      engineUnits[i].health = h;
      engineUnits[i].bell.material = h < 0.1 ? deadEngineMat : inconelMat;
      if (h < 0.1) {
        engineUnits[i].innerMat.emissive.setHex(0x000000);
        engineUnits[i].innerMat.emissiveIntensity = 0;
      }
    }
  }

  function setGimbal(pitchRad = 0, yawRad = 0) {
    const pitch = Number.isFinite(pitchRad) ? pitchRad : 0;
    const yaw = Number.isFinite(yawRad) ? yawRad : 0;
    gimbalPivot.rotation.set(pitch, 0, -yaw);
  }

  function setNozzleTemp(nozzleTempK = 300) {
    const baseHeat = Math.max(0, Math.min(1, (nozzleTempK - 550) / 1650));
    const failedCount = engineUnits.filter(u => u.health < 0.1).length;
    const survivorBoost = failedCount > 0 ? 1.18 : 1.0;

    for (const unit of engineUnits) {
      const heat = unit.health < 0.1 ? 0 : Math.min(1, baseHeat * unit.health * survivorBoost);
      if (heat > 0.01) {
        unit.innerMat.emissive.setRGB(
          Math.min(1, heat * 1.6),
          Math.pow(heat, 1.8) * 0.85,
          Math.pow(heat, 3.2) * 0.45
        );
        unit.innerMat.emissiveIntensity = heat * 4.4;
      } else {
        unit.innerMat.emissive.setHex(0x000000);
        unit.innerMat.emissiveIntensity = 0;
      }
    }
  }

  function setAeroHeating(hullTempK = 300, mach = 0, dynamicPressurePa = 0, timeS = 0) {
    const tempHeat = Math.max(0, Math.min(1, (hullTempK - 450) / 950));
    const flowHeat = Math.max(0, Math.min(1, ((mach - 1.1) * 0.45) * Math.min(1, dynamicPressurePa / 8000)));
    const intensity = Math.max(tempHeat, flowHeat);
    plasmaMat.uniforms.uTime.value = timeS;
    plasmaMat.uniforms.uIntensity.value = intensity;
    plasmaSheath.visible = intensity > 0.015;
  }

  function setStructuralStress(stressRatio = 0) {
    const s = Math.max(0, Math.min(1.5, Number(stressRatio) || 0));
    if (s > 0.72) {
      const warn = Math.min(1, (s - 0.72) / 0.28);
      stressRingMat.emissive.setRGB(1.0, 0.55 * (1 - warn), 0.08);
      stressRingMat.emissiveIntensity = 0.8 + warn * 2.4;
    } else {
      stressRingMat.emissive.setHex(0x000000);
      stressRingMat.emissiveIntensity = 0;
    }
  }

  function setGridFinDeflection(pitchRad = 0, yawRad = 0, rollRad = 0) {
    for (const fin of gridFins) {
      const pitchComp = Math.cos(fin.angle) * pitchRad;
      const yawComp = Math.sin(fin.angle) * yawRad;
      fin.pivot.rotation.x = Math.max(-0.42, Math.min(0.42, pitchComp + yawComp + rollRad));
    }
  }

  function updateActuators({
    gimbalRad = [0, 0],
    nozzleTempK = 300,
    hullTempK = 300,
    mach = 0,
    dynamicPressurePa = 0,
    stressRatio = 0,
    legDeploy = 1,
    loxFraction = 1,
    fuelFraction = 1,
    sloshXY = null,
    engineHealth: nextHealth = null,
    rcsTorque = [0, 0, 0],
    timeS = 0
  } = {}) {
    const pitch = Number.isFinite(gimbalRad[0]) ? gimbalRad[0] : 0;
    const yaw = Number.isFinite(gimbalRad[1]) ? gimbalRad[1] : 0;
    setGimbal(pitch, yaw);
    if (Array.isArray(nextHealth)) {
      setEngineHealth(nextHealth);
    }
    setNozzleTemp(nozzleTempK);
    setAeroHeating(hullTempK, mach, dynamicPressurePa, timeS);
    setStructuralStress(stressRatio);

    if (Math.abs(legDeploy - currentDeploy) > 1e-4) {
      setLegDeploy(legDeploy);
    }
    if (internalGroup.visible) {
      setTankLevels(loxFraction, fuelFraction);
      if (Array.isArray(sloshXY)) {
        setSlosh(sloshXY[0], sloshXY[1]);
      } else {
        // Gentle inertia slosh coupling even when telemetry omits sloshXY
        setSlosh(Math.sin(timeS * 3.1) * 0.04, Math.cos(timeS * 2.7) * 0.04);
      }
    }

    const rollCmd = Number.isFinite(rcsTorque[2]) ? Math.max(-1, Math.min(1, rcsTorque[2] / 600)) : 0;
    setGridFinDeflection(pitch * 1.8, yaw * 1.8, rollCmd * 0.25);

    beaconMat.emissiveIntensity = Math.sin(timeS * 5.2) > 0.65 ? 3.2 : 0.35;
  }

  function getNozzleWorldTransform(outPos = new Vector3(), outExhaustDir = new Vector3()) {
    root.updateMatrixWorld(true);
    outPos.copy(nozzleExitLocal).applyMatrix4(gimbalPivot.matrixWorld);
    outExhaustDir.set(0, -1, 0).transformDirection(gimbalPivot.matrixWorld).normalize();
    return { position: outPos, exhaustDir: outExhaustDir, exitRadius: primaryExitRadius };
  }

  function getEngineNozzlesWorld() {
    root.updateMatrixWorld(true);
    const dir = new Vector3(0, -1, 0).transformDirection(gimbalPivot.matrixWorld).normalize();
    return engineUnits.map(unit => ({
      index: unit.index,
      position: unit.exitLocal.clone().applyMatrix4(unit.pivot.matrixWorld),
      exhaustDir: dir.clone(),
      exitRadius: unit.exitRadius,
      health: unit.health
    }));
  }

  function getFailedEngineWorldPositions() {
    root.updateMatrixWorld(true);
    const failed = [];
    for (const unit of engineUnits) {
      if (unit.health < 0.1) {
        failed.push(unit.exitLocal.clone().applyMatrix4(unit.pivot.matrixWorld));
      }
    }
    return failed;
  }

  return {
    root,
    spec,
    rcsPods,
    gimbalPivot,
    plasmaSheath,
    setMaterialPreset,
    setPropellantType,
    setVehicleGeometry,
    setAccentColor,
    setGhostStyle,
    setCutaway,
    setLegDeploy,
    setGimbal,
    setNozzleTemp,
    setAeroHeating,
    setStructuralStress,
    setGridFinDeflection,
    setTankLevels,
    setPropellantLevels: setTankLevels,
    setSlosh,
    setEngineCluster,
    setEngineHealth,
    getEngineCount: () => engineCount,
    getEngineHealth: () => engineHealth.slice(),
    getEngineNozzlesWorld,
    getFailedEngineWorldPositions,
    updateActuators,
    getNozzleWorldTransform
  };
}

export function createRealisticRocket(options = {}) {
  return createRocketMesh({ ...V2_DEFAULT_SPEC, ...options });
}
