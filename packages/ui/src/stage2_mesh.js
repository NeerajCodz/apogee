import {
  BoxGeometry,
  Color,
  CylinderGeometry,
  Group,
  LatheGeometry,
  Mesh,
  MeshPhysicalMaterial,
  MeshStandardMaterial,
  PointLight,
  SphereGeometry,
  TorusGeometry,
  Vector2,
  Vector3
} from 'three';
import { MATERIAL_PRESETS, createHullTextures } from './textures.js';
import { createVolumetricPlumeMaterial } from './shaders.js';

/**
 * Separable Upper Stage (Stage 2) + Aerodynamic Payload Fairing + Wide Vacuum Engine Bell
 * with custom GLSL Vacuum Glowing Plume.
 *
 * Local origin (0, 0, 0) is the Stage 2 center of mass (~2.2m above interstage separation plane).
 * When mated atop the 12m booster (whose top ring is at local y = +6.0m), Stage 2 sits at
 * local booster offset y = +8.25m so its dark interstage collar meets the booster seamlessly.
 */
export function createStage2Mesh({
  radiusM = 0.60,
  tankLengthM = 3.4,
  fairingLengthM = 2.9,
  materialPreset = 'steel_304l',
  propellantType = 'methalox'
} = {}) {
  const root = new Group();
  root.name = 'stage2_root';

  const preset = MATERIAL_PRESETS[materialPreset] ?? MATERIAL_PRESETS.steel_304l;
  const hullTex = createHullTextures(preset.id);

  const hullMat = new MeshPhysicalMaterial({
    color: preset.baseColor,
    map: hullTex.map,
    bumpMap: hullTex.bumpMap,
    bumpScale: 0.01,
    roughnessMap: hullTex.roughnessMap,
    metalness: preset.metalness,
    roughness: preset.roughness,
    clearcoat: preset.clearcoat,
    clearcoatRoughness: preset.clearcoatRoughness
  });

  const fairingMat = new MeshPhysicalMaterial({
    color: 0xeef3f8,
    metalness: 0.14,
    roughness: 0.28,
    clearcoat: 0.45,
    clearcoatRoughness: 0.22
  });

  const interstageMat = new MeshStandardMaterial({
    color: 0x1a212a,
    metalness: 0.28,
    roughness: 0.52
  });

  const niobiumMat = new MeshStandardMaterial({
    color: 0x3b3940,
    emissive: new Color(0x000000),
    emissiveIntensity: 0,
    metalness: 0.88,
    roughness: 0.28
  });

  const innerBellMat = new MeshStandardMaterial({
    color: 0x261d1c,
    emissive: new Color(0xff6b26),
    emissiveIntensity: 0,
    metalness: 0.42,
    roughness: 0.45,
    side: 2
  });

  const goldFoilMat = new MeshStandardMaterial({
    color: 0xd9a430,
    metalness: 0.85,
    roughness: 0.28
  });

  const accentMat = new MeshStandardMaterial({
    color: 0x3fd8f4,
    emissive: 0x0b3a4a,
    emissiveIntensity: 0.35,
    metalness: 0.3,
    roughness: 0.4
  });

  // =========================================================================
  // 1. UPPER STAGE PROPELLANT TANK & INTERSTAGE ADAPTER
  // =========================================================================
  const tankHalf = tankLengthM * 0.5;
  const tankMesh = new Mesh(new CylinderGeometry(radiusM, radiusM, tankLengthM, 32), hullMat);
  tankMesh.name = 'stage2_tank';
  tankMesh.castShadow = true;
  tankMesh.receiveShadow = true;
  root.add(tankMesh);

  // Cryo umbilical raceway along side of Stage 2
  const raceway = new Mesh(new BoxGeometry(0.11, tankLengthM * 0.92, 0.08), interstageMat);
  raceway.position.set(radiusM + 0.03, 0, 0);
  root.add(raceway);

  // Telemetry & mission identification band
  const band = new Mesh(new CylinderGeometry(radiusM + 0.008, radiusM + 0.008, 0.28, 32), accentMat);
  band.position.y = tankHalf * 0.45;
  root.add(band);

  // Separation flange ring at bottom of Stage 2 tank
  const sepRing = new Mesh(new TorusGeometry(radiusM + 0.015, 0.045, 10, 32), interstageMat);
  sepRing.rotation.x = Math.PI / 2;
  sepRing.position.y = -tankHalf;
  root.add(sepRing);

  // =========================================================================
  // 2. AERODYNAMIC OGIVE PAYLOAD FAIRING (2 CLAMSHELL HALVES) + SATELLITE BUS
  // =========================================================================
  const fairingPoints = [];
  const fSteps = 18;
  for (let i = 0; i <= fSteps; i++) {
    const u = i / fSteps;
    let r;
    if (u < 0.14) {
      // Boat-tail expansion from tank radius to slightly wider fairing shoulder
      r = radiusM * (1.0 + (u / 0.14) * 0.12);
    } else {
      const k = (u - 0.14) / 0.86;
      // Tangent-ogive nosecone curve
      r = radiusM * 1.12 * Math.pow(Math.max(0.002, 1.0 - Math.pow(k, 1.65)), 0.62);
    }
    fairingPoints.push(new Vector2(Math.max(0.015, r), u * fairingLengthM));
  }

  const fairingGroup = new Group();
  fairingGroup.name = 'payload_fairing';
  fairingGroup.position.y = tankHalf;
  root.add(fairingGroup);

  const halfGeoL = new LatheGeometry(fairingPoints, 20, 0, Math.PI);
  const fairingLeft = new Mesh(halfGeoL, fairingMat);
  fairingLeft.name = 'fairing_half_left';
  fairingLeft.castShadow = true;
  fairingGroup.add(fairingLeft);

  const halfGeoR = new LatheGeometry(fairingPoints, 20, Math.PI, Math.PI);
  const fairingRight = new Mesh(halfGeoR, fairingMat);
  fairingRight.name = 'fairing_half_right';
  fairingRight.castShadow = true;
  fairingGroup.add(fairingRight);

  // Internal orbital satellite payload bus (revealed if fairing opens)
  const payloadBus = new Group();
  payloadBus.name = 'orbital_payload';
  payloadBus.position.y = tankHalf + 0.65;
  const satCore = new Mesh(new BoxGeometry(radiusM * 0.72, 1.05, radiusM * 0.72), goldFoilMat);
  payloadBus.add(satCore);
  const dish = new Mesh(new SphereGeometry(radiusM * 0.34, 14, 10, 0, Math.PI * 2, 0, Math.PI * 0.45), fairingMat);
  dish.position.y = 0.68;
  payloadBus.add(dish);
  payloadBus.visible = false;
  root.add(payloadBus);

  // =========================================================================
  // 3. WIDE VACUUM ENGINE BELL (HIGH EXPANSION RATIO)
  // =========================================================================
  const bellLen = 1.38;
  const throatR = radiusM * 0.22;
  const exitR = radiusM * 0.84; // Wide Raptor-Vac / MVac expansion skirt
  const bellPts = [];
  for (let i = 0; i <= 18; i++) {
    const u = i / 18;
    let r;
    if (u < 0.18) {
      const k = u / 0.18;
      r = radiusM * 0.34 * (1 - k) + throatR * k;
    } else {
      const k = (u - 0.18) / 0.82;
      r = throatR + (exitR - throatR) * Math.pow(k, 0.56);
    }
    bellPts.push(new Vector2(r, -u * bellLen));
  }

  const vacEngineGroup = new Group();
  vacEngineGroup.name = 'vacuum_engine';
  vacEngineGroup.position.y = -tankHalf;
  root.add(vacEngineGroup);

  const vacBell = new Mesh(new LatheGeometry(bellPts, 32), niobiumMat);
  vacBell.name = 'vacuum_engine_bell';
  vacBell.castShadow = true;
  vacEngineGroup.add(vacBell);

  const innerPts = bellPts.map(p => new Vector2(Math.max(0.015, p.x * 0.93), p.y));
  const innerBell = new Mesh(new LatheGeometry(innerPts, 24), innerBellMat);
  vacEngineGroup.add(innerBell);

  // Regenerative stiffening hoops around wide vacuum skirt
  for (const frac of [0.45, 0.72, 0.94]) {
    const k = (frac - 0.18) / 0.82;
    const rr = throatR + (exitR - throatR) * Math.pow(k, 0.56) + 0.016;
    const hoop = new Mesh(new TorusGeometry(rr, 0.018, 8, 28), interstageMat);
    hoop.rotation.x = Math.PI / 2;
    hoop.position.y = -frac * bellLen;
    vacEngineGroup.add(hoop);
  }

  // =========================================================================
  // 4. VOLUMETRIC VACUUM GLOWING PLUME MESH
  // =========================================================================
  const plumeGroup = new Group();
  plumeGroup.name = 'stage2_vacuum_plume';
  plumeGroup.position.y = -tankHalf - bellLen;
  plumeGroup.visible = false;
  root.add(plumeGroup);

  const plumeInnerMat = createVolumetricPlumeMaterial({
    layer: 1.0,
    tint: 0xd8ebff,
    propellantType
  });
  const plumeOuterMat = createVolumetricPlumeMaterial({
    layer: 0.0,
    tint: 0x99b8ff,
    propellantType
  });
  // Near-vacuum ambient pressure ratio makes the shader bloom wide & ionized!
  plumeInnerMat.uniforms.uPressureRatio.value = 0.04;
  plumeOuterMat.uniforms.uPressureRatio.value = 0.02;

  const innerGeo = new CylinderGeometry(exitR * 0.92, exitR * 2.6, 8.5, 28, 20, true);
  const innerPlume = new Mesh(innerGeo, plumeInnerMat);
  innerPlume.position.y = -4.25;
  innerPlume.renderOrder = 6;
  plumeGroup.add(innerPlume);

  const outerGeo = new CylinderGeometry(exitR * 1.15, exitR * 4.4, 12.5, 28, 20, true);
  const outerPlume = new Mesh(outerGeo, plumeOuterMat);
  outerPlume.position.y = -6.25;
  outerPlume.renderOrder = 5;
  plumeGroup.add(outerPlume);

  const plumeLight = new PointLight(0x88b4ff, 0, 26, 1.8);
  plumeLight.position.y = -1.6;
  plumeGroup.add(plumeLight);

  let separated = false;

  function setVacuumThrust(throttle = 0, timeS = 0) {
    const t = Math.max(0, Math.min(1, Number(throttle) || 0));
    const active = t > 0.02;
    plumeGroup.visible = active;

    plumeInnerMat.uniforms.uThrottle.value = t;
    plumeInnerMat.uniforms.uTime.value = timeS;
    plumeOuterMat.uniforms.uThrottle.value = t * 0.92;
    plumeOuterMat.uniforms.uTime.value = timeS;

    // Scale plume softly with throttle
    const lenScale = 0.45 + 0.85 * t;
    plumeGroup.scale.set(0.75 + 0.35 * t, lenScale, 0.75 + 0.35 * t);

    // Radiative-cooled niobium skirt glows cherry-orange at high vacuum burn throttle!
    niobiumMat.emissive.setRGB(t * 0.95, t * 0.24, t * 0.04);
    niobiumMat.emissiveIntensity = t * 1.35;
    innerBellMat.emissiveIntensity = t * 2.8;
    plumeLight.intensity = active ? 2.8 * t : 0;
  }

  function setSeparated(isSep) {
    separated = Boolean(isSep);
    vacEngineGroup.visible = true;
  }

  function setFairingOpen(frac = 0) {
    const f = Math.max(0, Math.min(1, Number(frac) || 0));
    fairingLeft.position.x = -f * 2.6;
    fairingLeft.rotation.z = f * 0.48;
    fairingRight.position.x = f * 2.6;
    fairingRight.rotation.z = -f * 0.48;
    payloadBus.visible = f > 0.05;
  }

  function setPropellantType(nextProp = 'methalox') {
    const mode = nextProp === 'methalox' ? 1.0 : 0.0;
    plumeInnerMat.uniforms.uPropellantMode.value = mode;
    plumeOuterMat.uniforms.uPropellantMode.value = mode;
    plumeLight.color.setHex(mode > 0.5 ? 0x88b4ff : 0xffb266);
  }

  function setMaterialPreset(nextPreset = 'steel_304l') {
    const p = MATERIAL_PRESETS[nextPreset] ?? MATERIAL_PRESETS.steel_304l;
    const tex = createHullTextures(p.id);
    hullMat.color.setHex(p.baseColor);
    hullMat.map = tex.map;
    hullMat.bumpMap = tex.bumpMap;
    hullMat.roughnessMap = tex.roughnessMap;
    hullMat.metalness = p.metalness;
    hullMat.roughness = p.roughness;
    hullMat.clearcoat = p.clearcoat;
    hullMat.needsUpdate = true;
  }

  function getNozzleWorldTransform(outPos = new Vector3(), outDir = new Vector3()) {
    root.updateMatrixWorld(true);
    outPos.set(0, -tankHalf - bellLen, 0).applyMatrix4(root.matrixWorld);
    outDir.set(0, -1, 0).transformDirection(root.matrixWorld).normalize();
    return { position: outPos, exhaustDir: outDir, exitRadius: exitR };
  }

  function dispose() {
    root.traverse(obj => {
      if (obj.isMesh) {
        obj.geometry?.dispose?.();
        if (Array.isArray(obj.material)) obj.material.forEach(m => m.dispose?.());
        else obj.material?.dispose?.();
      }
    });
  }

  return {
    root,
    fairingGroup,
    vacEngineGroup,
    plumeGroup,
    isSeparated: () => separated,
    setVacuumThrust,
    setSeparated,
    setFairingOpen,
    setPropellantType,
    setMaterialPreset,
    getNozzleWorldTransform,
    dispose
  };
}
