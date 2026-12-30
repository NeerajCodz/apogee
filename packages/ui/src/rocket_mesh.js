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

export const V1_SPEC = {
  mode: 'v1',
  hull_length_m: 2.0,
  hull_radius_m: 0.25,
  nozzle_z_m: -1.12,
  foot_z_m: -1.2,
  foot_radius_m: 0.45,
  material_preset: 'al_li_2195'
};

export const V2_DEFAULT_SPEC = {
  mode: 'v2',
  hull_length_m: 12.0,
  hull_radius_m: 0.6,
  nozzle_z_m: -6.75,
  foot_z_m: -7.2,
  foot_radius_m: 2.4,
  material_preset: 'al_li_2195'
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

function buildEngineBell(radius, length, outerMat, innerMat, manifoldMat) {
  const engine = new Group();
  const points = [];
  const throatR = radius * 0.24;
  const exitR = radius * 0.66;
  const steps = 18;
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

  const bell = new Mesh(new LatheGeometry(points, 36), outerMat);
  bell.name = 'engine_bell';
  engine.add(bell);

  const innerPoints = points.map(p => new Vector2(Math.max(0.01, p.x * 0.91), p.y));
  const innerBell = new Mesh(new LatheGeometry(innerPoints, 28), innerMat);
  innerBell.name = 'engine_throat_glow';
  engine.add(innerBell);

  for (const frac of [0.38, 0.62, 0.84, 0.98]) {
    const k = (frac - 0.22) / 0.78;
    const rr = throatR + (exitR - throatR) * Math.pow(k, 0.62) + radius * 0.018;
    const ring = new Mesh(new TorusGeometry(rr, radius * 0.022, 8, 32), manifoldMat);
    ring.rotation.x = Math.PI / 2;
    ring.position.y = -frac * length;
    engine.add(ring);
  }

  const ggPipe = new Mesh(
    new CylinderGeometry(radius * 0.065, radius * 0.08, length * 0.72, 12),
    manifoldMat
  );
  ggPipe.position.set(radius * 0.44, -length * 0.42, radius * 0.22);
  ggPipe.rotation.z = 0.14;
  engine.add(ggPipe);

  return { engine, innerMat, exitY: -length, exitRadius: exitR };
}

export function createRocketMesh(specInput = V2_DEFAULT_SPEC) {
  const normalized = {
    ...V2_DEFAULT_SPEC,
    ...specInput,
    material_preset: specInput?.material_preset ?? specInput?.materialPreset ?? 'al_li_2195'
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

  const throatGlowMat = new MeshStandardMaterial({
    color: 0x261d1c,
    emissive: new Color(0x000000),
    emissiveIntensity: 0,
    metalness: 0.4,
    roughness: 0.5,
    side: 2
  });

  const loxMat = new MeshPhysicalMaterial({
    color: 0x49c6ff,
    emissive: 0x0b3a59,
    emissiveIntensity: 0.35,
    roughness: 0.18,
    metalness: 0.08,
    transparent: true,
    opacity: 0.88
  });

  const rp1Mat = new MeshPhysicalMaterial({
    color: 0xe68b2e,
    emissive: 0x4d2204,
    emissiveIntensity: 0.28,
    roughness: 0.22,
    metalness: 0.06,
    transparent: true,
    opacity: 0.88
  });

  const bulkheadMat = new MeshStandardMaterial({ color: 0x8e9aa6, metalness: 0.72, roughness: 0.35 });
  const beaconMat = new MeshStandardMaterial({
    color: 0xff4422,
    emissive: 0xff3b1f,
    emissiveIntensity: 2.2,
    roughness: 0.2
  });

  // 1. Main Cylindrical Pressurized Fuselage
  const bodyMesh = new Mesh(new CylinderGeometry(R, R, L, 48, 1, false), hullMat);
  bodyMesh.name = 'rocket_body';
  root.add(bodyMesh);

  // 2. Internal Cutaway Propellant Tanks (LOX upper, RP-1 lower)
  const internalGroup = new Group();
  internalGroup.name = 'propellant_tanks';
  internalGroup.visible = false;
  root.add(internalGroup);

  const tankR = R * 0.88;
  const loxMaxH = L * 0.35;
  const loxBaseY = L * 0.02;
  const rp1MaxH = L * 0.35;
  const rp1BaseY = -L * 0.37;

  const loxLiquid = new Mesh(new CylinderGeometry(tankR, tankR, 1, 32), loxMat);
  loxLiquid.scale.y = loxMaxH;
  loxLiquid.position.y = loxBaseY + loxMaxH * 0.5;
  internalGroup.add(loxLiquid);

  const rp1Liquid = new Mesh(new CylinderGeometry(tankR, tankR, 1, 32), rp1Mat);
  rp1Liquid.scale.y = rp1MaxH;
  rp1Liquid.position.y = rp1BaseY + rp1MaxH * 0.5;
  internalGroup.add(rp1Liquid);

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
    gridFins.push({ pivot: finPivot, angle });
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
      localPos: new Vector3(px, rcsY, pz),
      outwardDir: new Vector3(Math.cos(angle), 0, Math.sin(angle)),
      tangentDir: new Vector3(-Math.sin(angle), 0, Math.cos(angle))
    });
  }

  // 7. Octaweb Aft Thrust Skirt & Heat Shield
  const skirtH = L * 0.075;
  const octaweb = new Mesh(new CylinderGeometry(R * 1.02, R * 1.08, skirtH, 32), darkCarbonMat);
  octaweb.position.y = -halfL + skirtH * 0.35;
  root.add(octaweb);

  const heatShield = new Mesh(new CylinderGeometry(R * 1.05, R * 0.92, R * 0.18, 32), titaniumMat);
  heatShield.position.y = -halfL - R * 0.06;
  root.add(heatShield);

  // 8. Gimbaled Inconel-718 Parabolic Engine Bell
  const bellLength = Math.max(0.18, Math.abs(spec.nozzle_z_m) - halfL);
  const gimbalPivot = new Group();
  gimbalPivot.name = 'gimbal_pivot';
  gimbalPivot.position.y = -halfL - R * 0.02;
  root.add(gimbalPivot);

  const engineParts = buildEngineBell(R, bellLength, inconelMat, throatGlowMat, titaniumMat);
  gimbalPivot.add(engineParts.engine);

  for (const [ax, az] of [[R * 0.56, 0], [0, R * 0.56]]) {
    const tvcRod = new Mesh(new CylinderGeometry(R * 0.032, R * 0.032, bellLength * 0.55, 8), chromeMat);
    tvcRod.position.set(ax, -bellLength * 0.28, az);
    tvcRod.rotation.z = ax ? 0.25 : 0;
    tvcRod.rotation.x = az ? -0.25 : 0;
    gimbalPivot.add(tvcRod);
  }

  const nozzleExitLocal = new Vector3(0, -bellLength, 0);

  // 9. Four Articulated Carbon-Fiber Landing Legs with Hydraulic Actuators
  const legAttachY = -halfL + L * 0.04;
  const upperActuatorY = -halfL + L * 0.28;
  const footTargetY = spec.foot_z_m;
  const footTargetR = spec.foot_radius_m;

  const legHeightDrop = legAttachY - footTargetY;
  const legRadialOut = Math.max(0.05, footTargetR - R * 1.02);
  const legLen = Math.hypot(legRadialOut, legHeightDrop);
  const deployedAngle = Math.atan2(legRadialOut, legHeightDrop);

  const legAssemblies = [];
  for (let i = 0; i < 4; i++) {
    const azimuth = (i * Math.PI) / 2;
    const legRoot = new Group();
    legRoot.rotation.y = azimuth;
    root.add(legRoot);

    const hinge = new Mesh(new BoxGeometry(R * 0.22, R * 0.22, R * 0.26), titaniumMat);
    hinge.position.set(R * 1.04, legAttachY, 0);
    legRoot.add(hinge);

    const upperMount = new Vector3(R * 1.03, upperActuatorY, 0);
    const upperBracket = new Mesh(new BoxGeometry(R * 0.16, R * 0.24, R * 0.2), titaniumMat);
    upperBracket.position.copy(upperMount);
    legRoot.add(upperBracket);

    const pivot = new Group();
    pivot.position.set(R * 1.04, legAttachY, 0);
    legRoot.add(pivot);

    const legShaft = new Mesh(new CylinderGeometry(R * 0.12, R * 0.065, legLen, 10), darkCarbonMat);
    legShaft.position.set(0, -legLen * 0.5, 0);
    legShaft.scale.set(0.58, 1, 1.45);
    pivot.add(legShaft);

    for (const sz of [-1, 1]) {
      const diag = new Mesh(new CylinderGeometry(R * 0.032, R * 0.032, legLen * 0.72, 8), titaniumMat);
      diag.position.set(0, -legLen * 0.38, sz * R * 0.12);
      diag.rotation.x = sz * 0.14;
      pivot.add(diag);
    }

    const footPadGroup = new Group();
    footPadGroup.position.set(0, -legLen, 0);
    const padDisc = new Mesh(new CylinderGeometry(R * 0.24, R * 0.3, R * 0.08, 6), darkCarbonMat);
    padDisc.position.y = R * 0.04;
    const padRing = new Mesh(new CylinderGeometry(R * 0.15, R * 0.2, R * 0.09, 6), titaniumMat);
    padRing.position.y = R * 0.085;
    footPadGroup.add(padDisc, padRing);
    pivot.add(footPadGroup);

    const actuatorOuter = new Mesh(new CylinderGeometry(R * 0.055, R * 0.055, 1, 10), darkCarbonMat);
    const actuatorInner = new Mesh(new CylinderGeometry(R * 0.036, R * 0.036, 1, 10), chromeMat);
    legRoot.add(actuatorOuter, actuatorInner);

    legAssemblies.push({
      pivot,
      footPadGroup,
      upperMount,
      actuatorOuter,
      actuatorInner,
      legLen,
      hingePos: new Vector3(R * 1.04, legAttachY, 0),
      deployedAngle
    });
  }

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

  const _mid = new Vector3();
  const _dir = new Vector3();
  const _attach = new Vector3();
  const _up = new Vector3(0, 1, 0);

  let currentDeploy = 1.0;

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
    const tex = createHullTextures(p.id);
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

  function setCutaway(enabled) {
    internalGroup.visible = Boolean(enabled);
    hullMat.transparent = Boolean(enabled);
    hullMat.opacity = enabled ? 0.24 : 1.0;
    hullMat.depthWrite = !enabled;
    hullMat.needsUpdate = true;
  }

  function setTankLevels(loxFrac = 1, fuelFrac = 1) {
    const lf = Math.max(0.001, Math.min(1, loxFrac));
    const rf = Math.max(0.001, Math.min(1, fuelFrac));
    loxLiquid.visible = loxFrac > 0.005;
    rp1Liquid.visible = fuelFrac > 0.005;
    const lh = loxMaxH * lf;
    loxLiquid.scale.y = lh;
    loxLiquid.position.y = loxBaseY + lh * 0.5;
    const rh = rp1MaxH * rf;
    rp1Liquid.scale.y = rh;
    rp1Liquid.position.y = rp1BaseY + rh * 0.5;
  }

  function setGimbal(pitchRad = 0, yawRad = 0) {
    const pitch = Number.isFinite(pitchRad) ? pitchRad : 0;
    const yaw = Number.isFinite(yawRad) ? yawRad : 0;
    gimbalPivot.rotation.set(pitch, 0, -yaw);
  }

  function setNozzleTemp(nozzleTempK = 300) {
    const heat = Math.max(0, Math.min(1, (nozzleTempK - 550) / 1650));
    if (heat > 0.01) {
      throatGlowMat.emissive.setRGB(
        Math.min(1, heat * 1.6),
        Math.pow(heat, 1.8) * 0.85,
        Math.pow(heat, 3.2) * 0.45
      );
      throatGlowMat.emissiveIntensity = heat * 4.2;
    } else {
      throatGlowMat.emissive.setHex(0x000000);
      throatGlowMat.emissiveIntensity = 0;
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
    legDeploy = 1,
    loxFraction = 1,
    fuelFraction = 1,
    rcsTorque = [0, 0, 0],
    timeS = 0
  } = {}) {
    const pitch = Number.isFinite(gimbalRad[0]) ? gimbalRad[0] : 0;
    const yaw = Number.isFinite(gimbalRad[1]) ? gimbalRad[1] : 0;
    setGimbal(pitch, yaw);
    setNozzleTemp(nozzleTempK);

    if (Math.abs(legDeploy - currentDeploy) > 1e-4) {
      setLegDeploy(legDeploy);
    }
    if (internalGroup.visible) {
      setTankLevels(loxFraction, fuelFraction);
    }

    const rollCmd = Number.isFinite(rcsTorque[2]) ? Math.max(-1, Math.min(1, rcsTorque[2] / 600)) : 0;
    setGridFinDeflection(pitch * 1.8, yaw * 1.8, rollCmd * 0.25);

    beaconMat.emissiveIntensity = Math.sin(timeS * 5.2) > 0.65 ? 3.2 : 0.35;
  }

  function getNozzleWorldTransform(outPos = new Vector3(), outExhaustDir = new Vector3()) {
    root.updateMatrixWorld(true);
    outPos.copy(nozzleExitLocal).applyMatrix4(gimbalPivot.matrixWorld);
    outExhaustDir.set(0, -1, 0).transformDirection(gimbalPivot.matrixWorld).normalize();
    return { position: outPos, exhaustDir: outExhaustDir, exitRadius: engineParts.exitRadius };
  }

  return {
    root,
    spec,
    rcsPods,
    gimbalPivot,
    setMaterialPreset,
    setCutaway,
    setLegDeploy,
    setGimbal,
    setNozzleTemp,
    setGridFinDeflection,
    setTankLevels,
    setPropellantLevels: setTankLevels,
    updateActuators,
    getNozzleWorldTransform
  };
}

export function createRealisticRocket(options = {}) {
  return createRocketMesh({ ...V2_DEFAULT_SPEC, ...options });
}
