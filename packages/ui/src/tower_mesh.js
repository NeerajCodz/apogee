import {
  BoxGeometry,
  Color,
  CylinderGeometry,
  Group,
  Mesh,
  MeshStandardMaterial,
  PointLight,
  SphereGeometry,
  TorusGeometry,
  Vector3
} from 'three';

function makeStrut(p0, p1, radius, material) {
  const dir = new Vector3().subVectors(p1, p0);
  const len = dir.length();
  const geo = new CylinderGeometry(radius, radius, len, 6, 1, false);
  const mesh = new Mesh(geo, material);
  mesh.position.copy(p0).add(p1).multiplyScalar(0.5);
  mesh.quaternion.setFromUnitVectors(new Vector3(0, 1, 0), dir.normalize());
  mesh.castShadow = true;
  mesh.receiveShadow = true;
  return mesh;
}

/**
 * Photorealistic PBR Steel-Lattice Mechazilla Launch & Catch Tower (32m tall)
 * with Orbital Launch Mount (OLM), sliding carriage, hydraulic chopstick arms,
 * cushion rails, and corner aviation warning beacons.
 *
 * Coordinate convention (Three.js Y-up):
 * - Tower base sits at (-3.8, 0, 0) matching sim [-3.8, 0, 0].
 * - Booster catch center sits at (0, catchZ, 0), default catchZ = 16.0m.
 * - OLM launch table sits centered at (0, 0, 0) around the booster base.
 */
export function createCatchTower({
  basePosThree = [-3.8, 0, 0],
  heightM = 32.0,
  catchHeightM = 16.0,
  showOLM = true
} = {}) {
  const root = new Group();
  root.name = 'mechazilla_catch_tower';

  const steelDarkMat = new MeshStandardMaterial({
    color: 0x36414d,
    metalness: 0.78,
    roughness: 0.36
  });
  const steelMidMat = new MeshStandardMaterial({
    color: 0x52606e,
    metalness: 0.74,
    roughness: 0.34
  });
  const railMat = new MeshStandardMaterial({
    color: 0xa2b1be,
    metalness: 0.88,
    roughness: 0.22
  });
  const concreteMat = new MeshStandardMaterial({
    color: 0x555a5e,
    metalness: 0.08,
    roughness: 0.88
  });
  const cushionMat = new MeshStandardMaterial({
    color: 0xffb32c,
    emissive: 0x3a1f00,
    emissiveIntensity: 0.25,
    metalness: 0.18,
    roughness: 0.45
  });
  const pistonMat = new MeshStandardMaterial({
    color: 0xdce6f0,
    metalness: 0.94,
    roughness: 0.15
  });
  const statusLedMat = new MeshStandardMaterial({
    color: 0xffb838,
    emissive: 0xff9f1a,
    emissiveIntensity: 1.4,
    roughness: 0.25,
    metalness: 0.1
  });
  const beaconMat = new MeshStandardMaterial({
    color: 0xff3b2f,
    emissive: 0xff2a1e,
    emissiveIntensity: 2.2,
    roughness: 0.2,
    metalness: 0.1
  });

  // =========================================================================
  // 1. STEEL-LATTICE TOWER STRUCTURE (32m tall, centered at basePosThree)
  // =========================================================================
  const towerGroup = new Group();
  towerGroup.name = 'tower_lattice';
  towerGroup.position.set(basePosThree[0], basePosThree[1], basePosThree[2]);
  root.add(towerGroup);

  const halfW = 1.65; // 3.3m x 3.3m lattice cross-section
  const tiers = 8;
  const tierH = heightM / tiers;

  // Reinforced concrete foundation plinth
  const plinth = new Mesh(new BoxGeometry(4.6, 1.4, 4.6), concreteMat);
  plinth.position.y = 0.7;
  plinth.receiveShadow = true;
  plinth.castShadow = true;
  towerGroup.add(plinth);

  // 4 Heavy corner steel columns
  const cornerOffsets = [
    [-halfW, -halfW],
    [halfW, -halfW],
    [halfW, halfW],
    [-halfW, halfW]
  ];
  const colGeo = new BoxGeometry(0.28, heightM, 0.28);
  for (const [cx, cz] of cornerOffsets) {
    const col = new Mesh(colGeo, steelDarkMat);
    col.position.set(cx, heightM * 0.5, cz);
    col.castShadow = true;
    col.receiveShadow = true;
    towerGroup.add(col);
  }

  // Horizontal frames and diagonal X-bracing on all 4 faces per tier
  for (let t = 0; t < tiers; t++) {
    const y0 = t * tierH;
    const y1 = (t + 1) * tierH;
    for (let f = 0; f < 4; f++) {
      const [ax, az] = cornerOffsets[f];
      const [bx, bz] = cornerOffsets[(f + 1) % 4];
      const p00 = new Vector3(ax, y0, az);
      const p10 = new Vector3(bx, y0, bz);
      const p01 = new Vector3(ax, y1, az);
      const p11 = new Vector3(bx, y1, bz);

      // Top horizontal tie beam for this tier
      towerGroup.add(makeStrut(p01, p11, 0.085, steelMidMat));
      // X-bracing diagonals
      towerGroup.add(makeStrut(p00, p11, 0.058, steelMidMat));
      towerGroup.add(makeStrut(p10, p01, 0.058, steelMidMat));
    }
  }

  // Twin vertical machined steel guide rails on the +X face (facing booster)
  const railGeo = new BoxGeometry(0.14, heightM - 1.5, 0.16);
  for (const rz of [-1.25, 1.25]) {
    const rail = new Mesh(railGeo, railMat);
    rail.position.set(halfW + 0.14, heightM * 0.5 + 0.4, rz);
    rail.castShadow = true;
    towerGroup.add(rail);
  }

  // Crown machinery deck, pulley sheaves & lightning arrestor spire
  const crownDeck = new Mesh(new BoxGeometry(3.8, 0.55, 3.8), steelDarkMat);
  crownDeck.position.y = heightM + 0.27;
  crownDeck.castShadow = true;
  towerGroup.add(crownDeck);

  const pulleyHouse = new Mesh(new BoxGeometry(2.0, 1.35, 2.4), steelMidMat);
  pulleyHouse.position.set(0.35, heightM + 1.2, 0);
  pulleyHouse.castShadow = true;
  towerGroup.add(pulleyHouse);

  const lightningMast = new Mesh(new CylinderGeometry(0.03, 0.11, 4.4, 8), railMat);
  lightningMast.position.set(-0.6, heightM + 2.7, 0);
  towerGroup.add(lightningMast);

  // 4 Corner aviation warning beacons at tower crown + 1 at mast tip
  const beaconGeo = new SphereGeometry(0.14, 10, 10);
  const beaconPositions = [
    [-halfW, heightM + 0.72, -halfW],
    [halfW, heightM + 0.72, -halfW],
    [halfW, heightM + 0.72, halfW],
    [-halfW, heightM + 0.72, halfW],
    [-0.6, heightM + 4.95, 0]
  ];
  for (const [bx, by, bz] of beaconPositions) {
    const b = new Mesh(beaconGeo, beaconMat);
    b.position.set(bx, by, bz);
    towerGroup.add(b);
  }
  const crownLight = new PointLight(0xff3828, 1.4, 16, 2);
  crownLight.position.set(0, heightM + 1.4, 0);
  towerGroup.add(crownLight);

  // =========================================================================
  // 2. SLIDING CARRIAGE + 2 ARTICULATED HYDRAULIC CHOPSTICK ARMS
  // =========================================================================
  const carriageGroup = new Group();
  carriageGroup.name = 'chopstick_carriage';
  carriageGroup.position.set(halfW + 0.22, catchHeightM, 0);
  towerGroup.add(carriageGroup);

  // Main carriage saddle & hydraulic manifold housing
  const saddle = new Mesh(new BoxGeometry(0.75, 2.6, 3.6), steelDarkMat);
  saddle.castShadow = true;
  saddle.receiveShadow = true;
  carriageGroup.add(saddle);

  const manifold = new Mesh(new BoxGeometry(0.55, 1.6, 2.2), steelMidMat);
  manifold.position.set(-0.35, 0, 0);
  carriageGroup.add(manifold);

  // Vertical draw-works hoist cables from carriage up to tower crown
  const cableMeshes = [];
  for (const cz of [-1.05, 1.05]) {
    const cable = new Mesh(new CylinderGeometry(0.035, 0.035, 1.0, 6), pistonMat);
    cable.position.set(halfW + 0.22, heightM * 0.5, cz);
    towerGroup.add(cable);
    cableMeshes.push(cable);
  }

  // Status indicator bar on carriage front
  const statusStrip = new Mesh(new BoxGeometry(0.08, 0.22, 2.6), statusLedMat);
  statusStrip.position.set(0.4, 1.0, 0);
  carriageGroup.add(statusStrip);

  // Build one chopstick arm (side: -1 for left / -Z, +1 for right / +Z)
  // Distance from carriage X (basePosThree[0] + halfW + 0.22 = -3.8 + 1.87 = -1.93) to booster center (0) is ~1.93m.
  // Arm length 4.35m reaches past booster centerline to x = +2.4m with cradle zone centered around local x = 1.93m!
  const armLength = 4.35;
  function buildChopstickArm(side) {
    const pivot = new Group();
    pivot.name = side < 0 ? 'chopstick_arm_left' : 'chopstick_arm_right';
    pivot.position.set(0.32, 0.0, side * 1.48);
    carriageGroup.add(pivot);

    // Pivot hinge drum
    const hinge = new Mesh(new CylinderGeometry(0.24, 0.24, 1.35, 14), railMat);
    hinge.castShadow = true;
    pivot.add(hinge);

    // Primary box-girder arm beam extending along +X from pivot
    const beam = new Mesh(new BoxGeometry(armLength, 0.58, 0.36), steelMidMat);
    beam.position.set(armLength * 0.5, 0, -side * 0.14);
    beam.castShadow = true;
    beam.receiveShadow = true;
    pivot.add(beam);

    // Upper truss chord & diagonal stiffening webs
    const topChord = new Mesh(new BoxGeometry(armLength * 0.88, 0.18, 0.26), steelDarkMat);
    topChord.position.set(armLength * 0.44, 0.56, -side * 0.14);
    topChord.castShadow = true;
    pivot.add(topChord);

    for (let i = 0; i < 4; i++) {
      const xA = 0.4 + i * 0.92;
      const xB = xA + 0.85;
      pivot.add(makeStrut(
        new Vector3(xA, 0.22, -side * 0.14),
        new Vector3(xB, 0.54, -side * 0.14),
        0.055,
        steelDarkMat
      ));
    }

    // High-visibility cushioned pin-catching rail on the inner face (-side Z)
    const rail = new Mesh(new BoxGeometry(armLength * 0.78, 0.26, 0.14), cushionMat);
    rail.position.set(armLength * 0.54, 0.12, -side * 0.37);
    rail.castShadow = true;
    pivot.add(rail);

    // Inner status LED strip along cushion rail
    const led = new Mesh(new BoxGeometry(armLength * 0.64, 0.07, 0.05), statusLedMat);
    led.position.set(armLength * 0.54, 0.31, -side * 0.34);
    pivot.add(led);

    // Hydraulic damper ram cylinder linking carriage side to mid-arm
    const ram = new Mesh(new CylinderGeometry(0.06, 0.08, 1.35, 10), pistonMat);
    ram.rotation.z = Math.PI / 2;
    ram.position.set(0.75, -0.36, side * 0.12);
    pivot.add(ram);

    // Tip bumper cap
    const tip = new Mesh(new BoxGeometry(0.22, 0.52, 0.42), steelDarkMat);
    tip.position.set(armLength + 0.06, 0, -side * 0.14);
    pivot.add(tip);

    return { pivot, beam, rail };
  }

  const leftArm = buildChopstickArm(-1);
  const rightArm = buildChopstickArm(1);

  // =========================================================================
  // 3. ORBITAL LAUNCH MOUNT (OLM) STEEL RING AT (0, 0, 0)
  // =========================================================================
  const olmGroup = new Group();
  olmGroup.name = 'orbital_launch_mount';
  olmGroup.visible = Boolean(showOLM);
  root.add(olmGroup);

  // Elevated circular steel launch table ring around pad center (0, 0, 0)
  const olmRing = new Mesh(new TorusGeometry(2.25, 0.34, 14, 36), steelDarkMat);
  olmRing.rotation.x = Math.PI / 2;
  olmRing.position.y = 1.15;
  olmRing.castShadow = true;
  olmRing.receiveShadow = true;
  olmGroup.add(olmRing);

  // Inner water-deluge quench manifold ring
  const delugeRing = new Mesh(new TorusGeometry(1.78, 0.11, 10, 32), railMat);
  delugeRing.rotation.x = Math.PI / 2;
  delugeRing.position.y = 1.05;
  olmGroup.add(delugeRing);

  // 6 Angled concrete-and-steel blast legs supporting the OLM ring
  const legCount = 6;
  for (let i = 0; i < legCount; i++) {
    const a = (i / legCount) * Math.PI * 2 + Math.PI / 6;
    const topP = new Vector3(Math.cos(a) * 2.25, 1.15, Math.sin(a) * 2.25);
    const botP = new Vector3(Math.cos(a) * 3.15, 0.0, Math.sin(a) * 3.15);
    olmGroup.add(makeStrut(botP, topP, 0.24, concreteMat));

    // Hold-down clamp jaws on top of the ring
    const clamp = new Mesh(new BoxGeometry(0.38, 0.42, 0.24), steelMidMat);
    clamp.position.set(Math.cos(a) * 1.92, 1.48, Math.sin(a) * 1.92);
    clamp.rotation.y = -a;
    olmGroup.add(clamp);
  }

  // Flame deflector apron plate below OLM
  const deflector = new Mesh(new CylinderGeometry(1.65, 2.6, 0.22, 24), concreteMat);
  deflector.position.y = 0.11;
  deflector.receiveShadow = true;
  olmGroup.add(deflector);

  // =========================================================================
  // STATE & CONTROL API
  // =========================================================================
  const state = {
    heightM: catchHeightM,
    openAngleRad: 0.65,
    clamping: false,
    pinLoadKn: 0
  };

  function setArmState({
    heightM: nextH = state.heightM,
    openAngleRad = state.openAngleRad,
    clamping = false,
    pinLoadKn = 0,
    timeS = 0
  } = {}) {
    const clampedH = Math.max(3.5, Math.min(heightM - 2.2, Number(nextH) || catchHeightM));
    const clampedAngle = Math.max(0.02, Math.min(0.85, Number(openAngleRad) || 0.08));

    state.heightM = clampedH;
    state.openAngleRad = clampedAngle;
    state.clamping = Boolean(clamping);
    state.pinLoadKn = Math.max(0, Number(pinLoadKn) || 0);

    // Subtle elastic droop under heavy booster pin load (visual realism)
    const loadDroop = Math.min(0.18, (state.pinLoadKn / 800) * 0.12);
    carriageGroup.position.y = clampedH - loadDroop;

    // Left arm is at -Z: positive Y rotation swings +X tip toward -Z (OPEN), negative closes toward booster!
    // At openAngleRad = 0.08 arms sit snug on either side of the 1.2m diameter booster hull (~0.75m half-gap)
    const closedOffset = -0.34; // inward angle so inner rails reach z ≈ ±0.65m at x = 1.93m
    const swing = closedOffset + clampedAngle;
    leftArm.pivot.rotation.y = swing;
    rightArm.pivot.rotation.y = -swing;

    // Update hoist cables length from carriage top to tower crown
    const cableTop = heightM;
    const cableBot = clampedH + 1.2;
    const cableLen = Math.max(0.5, cableTop - cableBot);
    for (const c of cableMeshes) {
      c.scale.y = cableLen;
      c.position.y = cableBot + cableLen * 0.5;
    }

    // Status LED color: emerald when clamped, cyan when tracking close, amber when open/armed
    if (state.clamping) {
      statusLedMat.color.setHex(0x38e0a8);
      statusLedMat.emissive.setHex(0x1fd195);
      statusLedMat.emissiveIntensity = 2.4;
      cushionMat.emissive.setHex(0x38e0a8);
      cushionMat.emissiveIntensity = 0.45;
    } else if (clampedAngle < 0.35) {
      statusLedMat.color.setHex(0x3fd8f4);
      statusLedMat.emissive.setHex(0x1fb8d9);
      statusLedMat.emissiveIntensity = 1.7;
      cushionMat.emissive.setHex(0x402000);
      cushionMat.emissiveIntensity = 0.25;
    } else {
      statusLedMat.color.setHex(0xffb838);
      statusLedMat.emissive.setHex(0xff9f1a);
      statusLedMat.emissiveIntensity = 1.2;
      cushionMat.emissive.setHex(0x3a1f00);
      cushionMat.emissiveIntensity = 0.2;
    }

    // Aviation warning beacons blink at 1.2 Hz
    const blink = Math.sin(timeS * 4.5) > 0.2 ? 3.0 : 0.35;
    beaconMat.emissiveIntensity = blink;
    crownLight.intensity = blink * 0.5;
  }

  function setOLMVisible(visible) {
    olmGroup.visible = Boolean(visible);
  }

  function setVisible(visible) {
    root.visible = Boolean(visible);
  }

  function getClampWorldPoints() {
    root.updateMatrixWorld(true);
    const leftPt = new Vector3(1.93, 0.12, 0.37).applyMatrix4(leftArm.pivot.matrixWorld);
    const rightPt = new Vector3(1.93, 0.12, -0.37).applyMatrix4(rightArm.pivot.matrixWorld);
    return [leftPt, rightPt];
  }

  function getCatchCenterWorld() {
    return new Vector3(0, state.heightM, 0);
  }

  function getState() {
    return { ...state };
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

  // Initialize default open armed state
  setArmState({ heightM: catchHeightM, openAngleRad: 0.65, clamping: false, pinLoadKn: 0, timeS: 0 });

  return {
    root,
    towerGroup,
    carriageGroup,
    leftArm: leftArm.pivot,
    rightArm: rightArm.pivot,
    olmGroup,
    setArmState,
    setOLMVisible,
    setVisible,
    getClampWorldPoints,
    getCatchCenterWorld,
    getState,
    dispose
  };
}
