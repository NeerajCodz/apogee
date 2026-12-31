import {
  AdditiveBlending,
  BufferAttribute,
  BufferGeometry,
  Color,
  ConeGeometry,
  CylinderGeometry,
  DoubleSide,
  DynamicDrawUsage,
  Group,
  Line,
  LineBasicMaterial,
  LineDashedMaterial,
  Mesh,
  MeshBasicMaterial,
  OctahedronGeometry,
  RingGeometry,
  SphereGeometry,
  TorusGeometry,
  Vector3
} from 'three';

function createVectorArrow(colorHex, name) {
  const group = new Group();
  group.name = name;
  const mat = new MeshBasicMaterial({ color: colorHex, depthTest: false, transparent: true, opacity: 0.92 });

  const shaft = new Mesh(new CylinderGeometry(0.055, 0.055, 1, 10), mat);
  shaft.position.y = 0.5;
  group.add(shaft);

  const head = new Mesh(new ConeGeometry(0.16, 0.42, 12), mat);
  head.position.y = 1.0;
  group.add(head);

  group.renderOrder = 20;
  group.visible = false;

  const _up = new Vector3(0, 1, 0);
  const _dir = new Vector3();

  return {
    group,
    set(origin, vectorThree, lengthScale, minLen = 0.25, maxLen = 9.0) {
      const mag = vectorThree.length();
      const visLen = Math.min(maxLen, mag * lengthScale);
      if (!Number.isFinite(visLen) || visLen < minLen) {
        group.visible = false;
        return;
      }
      group.visible = true;
      group.position.copy(origin);
      _dir.copy(vectorThree).divideScalar(mag);
      group.quaternion.setFromUnitVectors(_up, _dir);

      const headLen = Math.min(0.55, visLen * 0.28);
      const shaftLen = Math.max(0.05, visLen - headLen);
      shaft.scale.set(1, shaftLen, 1);
      shaft.position.y = shaftLen * 0.5;
      head.scale.set(1, headLen / 0.42, 1);
      head.position.y = shaftLen + headLen * 0.5;
    }
  };
}

function speedToColor(speed, outColor) {
  const u = Math.max(0, Math.min(1, speed / 36));
  if (u < 0.33) {
    const k = u / 0.33;
    outColor.setRGB(0.22 + k * 0.02, 0.78 + k * 0.14, 1.0 - k * 0.38);
  } else if (u < 0.66) {
    const k = (u - 0.33) / 0.33;
    outColor.setRGB(0.24 + k * 0.76, 0.92 - k * 0.14, 0.62 - k * 0.38);
  } else {
    const k = (u - 0.66) / 0.34;
    outColor.setRGB(1.0, 0.78 - k * 0.50, 0.24 - k * 0.10);
  }
  return outColor;
}

export function createPhysicsOverlay(scene) {
  const root = new Group();
  root.name = 'physics_overlay';
  scene.add(root);

  const comCopGroup = new Group();
  comCopGroup.name = 'com_cop_markers';
  root.add(comCopGroup);

  const comMat = new MeshBasicMaterial({ color: 0xffb838, depthTest: false, transparent: true, opacity: 0.95 });
  const comMarker = new Group();
  comMarker.renderOrder = 22;
  comMarker.add(new Mesh(new SphereGeometry(0.18, 16, 12), comMat));
  const comRingX = new Mesh(new TorusGeometry(0.42, 0.032, 8, 28), comMat);
  const comRingY = new Mesh(new TorusGeometry(0.42, 0.032, 8, 28), comMat);
  comRingY.rotation.x = Math.PI / 2;
  comMarker.add(comRingX, comRingY);
  comCopGroup.add(comMarker);

  const copMat = new MeshBasicMaterial({ color: 0x38e8ff, depthTest: false, transparent: true, opacity: 0.95 });
  const copMarker = new Group();
  copMarker.renderOrder = 22;
  copMarker.add(new Mesh(new OctahedronGeometry(0.22, 0), copMat));
  const copRing = new Mesh(new TorusGeometry(0.38, 0.026, 8, 24), copMat);
  copRing.rotation.x = Math.PI / 2;
  copMarker.add(copRing);
  comCopGroup.add(copMarker);

  const marginPos = new Float32Array(6);
  const marginGeo = new BufferGeometry();
  marginGeo.setAttribute('position', new BufferAttribute(marginPos, 3));
  const marginLine = new Line(
    marginGeo,
    new LineBasicMaterial({ color: 0xffe29a, depthTest: false, transparent: true, opacity: 0.75 })
  );
  marginLine.renderOrder = 21;
  comCopGroup.add(marginLine);

  const forcesGroup = new Group();
  forcesGroup.name = 'force_vectors';
  root.add(forcesGroup);

  const thrustArrow = createVectorArrow(0xff7b29, 'vec_thrust');
  const gravityArrow = createVectorArrow(0x8e7cff, 'vec_gravity');
  const dragArrow = createVectorArrow(0x2ee6a6, 'vec_drag');
  const liftArrow = createVectorArrow(0xffd24d, 'vec_lift');
  const windArrow = createVectorArrow(0x5ad4ff, 'vec_wind');
  forcesGroup.add(thrustArrow.group, gravityArrow.group, dragArrow.group, liftArrow.group, windArrow.group);

  const MAX_TRAIL = 4000;
  const trailPositions = new Float32Array(MAX_TRAIL * 3);
  const trailColors = new Float32Array(MAX_TRAIL * 3);
  const trailGeo = new BufferGeometry();
  const tPosAttr = new BufferAttribute(trailPositions, 3);
  tPosAttr.setUsage(DynamicDrawUsage);
  const tColAttr = new BufferAttribute(trailColors, 3);
  tColAttr.setUsage(DynamicDrawUsage);
  trailGeo.setAttribute('position', tPosAttr);
  trailGeo.setAttribute('color', tColAttr);
  trailGeo.setDrawRange(0, 0);

  const trailMat = new LineBasicMaterial({ vertexColors: true, transparent: true, opacity: 0.92 });
  const trajectoryLine = new Line(trailGeo, trailMat);
  trajectoryLine.name = 'speed_trajectory';
  trajectoryLine.frustumCulled = false;
  root.add(trajectoryLine);

  // Predicted G-FOLD Optimal Trajectory (glowing dashed path + waypoint beads)
  const predictedGroup = new Group();
  predictedGroup.name = 'predicted_trajectory_group';
  predictedGroup.visible = false;
  root.add(predictedGroup);

  const predictedGeo = new BufferGeometry();
  const predictedMat = new LineDashedMaterial({
    color: 0xffb838,
    dashSize: 2.2,
    gapSize: 1.15,
    transparent: true,
    opacity: 0.94
  });
  const predictedLine = new Line(predictedGeo, predictedMat);
  predictedLine.name = 'predicted_trajectory_line';
  predictedLine.frustumCulled = false;
  predictedLine.renderOrder = 14;
  predictedGroup.add(predictedLine);

  const predictedWaypoints = new Group();
  predictedWaypoints.name = 'predicted_trajectory_waypoints';
  predictedGroup.add(predictedWaypoints);
  const waypointGeo = new SphereGeometry(0.32, 10, 8);
  const waypointMat = new MeshBasicMaterial({
    color: 0xffe29a,
    transparent: true,
    opacity: 0.85,
    blending: AdditiveBlending,
    depthWrite: false
  });

  // Translucent Landing Approach Glide-Slope Corridor Cone
  const glideSlopeGroup = new Group();
  glideSlopeGroup.name = 'glide_slope_corridor';
  glideSlopeGroup.visible = false;
  root.add(glideSlopeGroup);

  let glideRadius = 38;
  let glideHeight = 95;
  const glideConeMat = new MeshBasicMaterial({
    color: 0x3fd8f4,
    transparent: true,
    opacity: 0.085,
    side: DoubleSide,
    depthWrite: false,
    blending: AdditiveBlending
  });
  const glideWireMat = new LineBasicMaterial({
    color: 0x3fd8f4,
    transparent: true,
    opacity: 0.34
  });

  function rebuildGlideSlope(radius, height) {
    while (glideSlopeGroup.children.length > 0) {
      const child = glideSlopeGroup.children[0];
      glideSlopeGroup.remove(child);
      child.geometry?.dispose?.();
    }
    glideRadius = Math.max(2, radius);
    glideHeight = Math.max(5, height);

    // Inverted open cone: apex at pad (y = 0), widening up to (glideRadius) at y = glideHeight
    const coneGeo = new CylinderGeometry(glideRadius, 0.35, glideHeight, 36, 1, true);
    const coneMesh = new Mesh(coneGeo, glideConeMat);
    coneMesh.position.y = glideHeight * 0.5;
    coneMesh.renderOrder = 8;
    glideSlopeGroup.add(coneMesh);

    // Horizontal elevation reference rings
    for (const frac of [0.25, 0.5, 0.75, 1.0]) {
      const r = 0.35 + (glideRadius - 0.35) * frac;
      const ringGeo = new RingGeometry(Math.max(0.1, r - 0.14), r + 0.14, 48);
      const ring = new Mesh(ringGeo, new MeshBasicMaterial({
        color: frac === 1.0 ? 0x38e0a8 : 0x3fd8f4,
        transparent: true,
        opacity: frac === 1.0 ? 0.42 : 0.24,
        side: DoubleSide,
        depthWrite: false
      }));
      ring.rotation.x = -Math.PI / 2;
      ring.position.y = glideHeight * frac;
      ring.renderOrder = 9;
      glideSlopeGroup.add(ring);
    }

    // 8 diagonal approach corridor rib lines
    for (let i = 0; i < 8; i++) {
      const a = (i / 8) * Math.PI * 2;
      const ribGeo = new BufferGeometry().setFromPoints([
        new Vector3(Math.cos(a) * 0.35, 0.05, Math.sin(a) * 0.35),
        new Vector3(Math.cos(a) * glideRadius, glideHeight, Math.sin(a) * glideRadius)
      ]);
      const rib = new Line(ribGeo, glideWireMat);
      rib.renderOrder = 9;
      glideSlopeGroup.add(rib);
    }
  }
  rebuildGlideSlope(glideRadius, glideHeight);

  // EKF 3-sigma Uncertainty Covariance Ellipsoid + Estimated Position Crosshair
  const ekfGroup = new Group();
  ekfGroup.name = 'ekf_uncertainty_ellipsoid';
  ekfGroup.visible = false;
  root.add(ekfGroup);

  const ekfShellMat = new MeshBasicMaterial({
    color: 0x3fd8f4,
    transparent: true,
    opacity: 0.14,
    blending: AdditiveBlending,
    depthWrite: false,
    side: DoubleSide
  });
  const ekfWireMat = new MeshBasicMaterial({
    color: 0x5ce8ff,
    wireframe: true,
    transparent: true,
    opacity: 0.42,
    depthWrite: false
  });
  const ekfSphereGeo = new SphereGeometry(1, 20, 14);
  const ekfShell = new Mesh(ekfSphereGeo, ekfShellMat);
  ekfShell.renderOrder = 16;
  const ekfWire = new Mesh(ekfSphereGeo, ekfWireMat);
  ekfWire.renderOrder = 17;

  const ekfEllipsoid = new Group();
  ekfEllipsoid.name = 'ekf_3sigma_shell';
  ekfEllipsoid.add(ekfShell, ekfWire);
  ekfGroup.add(ekfEllipsoid);

  // Estimated state center crosshair (3 orthogonal cyan bars)
  const ekfCrossMat = new LineBasicMaterial({
    color: 0x7ef3ff,
    depthTest: false,
    transparent: true,
    opacity: 0.95
  });
  const ekfCrossGroup = new Group();
  ekfCrossGroup.renderOrder = 23;
  const crossPts = [
    [new Vector3(-0.65, 0, 0), new Vector3(0.65, 0, 0)],
    [new Vector3(0, -0.65, 0), new Vector3(0, 0.65, 0)],
    [new Vector3(0, 0, -0.65), new Vector3(0, 0, 0.65)]
  ];
  for (const pair of crossPts) {
    const ln = new Line(new BufferGeometry().setFromPoints(pair), ekfCrossMat);
    ln.renderOrder = 23;
    ekfCrossGroup.add(ln);
  }
  const ekfCenterDot = new Mesh(
    new SphereGeometry(0.14, 12, 10),
    new MeshBasicMaterial({ color: 0x7ef3ff, depthTest: false, transparent: true, opacity: 0.95 })
  );
  ekfCenterDot.renderOrder = 24;
  ekfCrossGroup.add(ekfCenterDot);
  ekfGroup.add(ekfCrossGroup);

  // Error tether connecting true vehicle position to EKF estimate
  const ekfTetherPos = new Float32Array(6);
  const ekfTetherGeo = new BufferGeometry();
  ekfTetherGeo.setAttribute('position', new BufferAttribute(ekfTetherPos, 3));
  const ekfTether = new Line(
    ekfTetherGeo,
    new LineBasicMaterial({ color: 0xffb838, depthTest: false, transparent: true, opacity: 0.85 })
  );
  ekfTether.visible = false;
  ekfTether.renderOrder = 22;
  root.add(ekfTether);

  let trailCount = 0;
  let showComCop = false;
  let showForces = false;
  let showTrajectory = true;
  let showPredicted = true;
  let hasPredictedPoints = false;
  let showGlideSlope = false;
  let showEkf = false;
  let markerScale = 1.0;

  comCopGroup.visible = showComCop;
  forcesGroup.visible = showForces;
  trajectoryLine.visible = showTrajectory;

  const _comWorld = new Vector3();
  const _copWorld = new Vector3();
  const _vec = new Vector3();
  const _windOrigin = new Vector3();
  const _col = new Color();

  function setSVGFallback() {
    trailMat.vertexColors = false;
    trailMat.color.setHex(0x52e1c6);
    trailMat.needsUpdate = true;
  }

  function setScaleMode(mode) {
    markerScale = mode === 'v1' ? 0.34 : 1.0;
    comMarker.scale.setScalar(markerScale);
    copMarker.scale.setScalar(markerScale);
    const arrowScale = mode === 'v1' ? 0.38 : 1.0;
    thrustArrow.group.scale.setScalar(arrowScale);
    gravityArrow.group.scale.setScalar(arrowScale);
    dragArrow.group.scale.setScalar(arrowScale);
    liftArrow.group.scale.setScalar(arrowScale);
    windArrow.group.scale.setScalar(arrowScale);
  }

  function setOptions({ comCop, forces, trajectory, predictedTrajectory, glideSlope, ekf } = {}) {
    if (typeof comCop === 'boolean') {
      showComCop = comCop;
      comCopGroup.visible = showComCop;
    }
    if (typeof forces === 'boolean') {
      showForces = forces;
      forcesGroup.visible = showForces;
    }
    if (typeof trajectory === 'boolean') {
      showTrajectory = trajectory;
      trajectoryLine.visible = showTrajectory && trailCount > 1;
    }
    if (typeof predictedTrajectory === 'boolean') {
      showPredicted = predictedTrajectory;
      predictedGroup.visible = showPredicted && hasPredictedPoints;
    }
    if (typeof glideSlope === 'boolean') {
      showGlideSlope = glideSlope;
      glideSlopeGroup.visible = showGlideSlope;
    }
    if (typeof ekf === 'boolean') {
      showEkf = ekf;
      ekfGroup.visible = showEkf;
      if (!showEkf) ekfTether.visible = false;
    }
  }

  function setEkfEstimate(estPosWorld, sigmaM = 1.0, visible = true, truePosWorld = null) {
    showEkf = Boolean(visible) && Boolean(estPosWorld);
    ekfGroup.visible = showEkf;
    if (!showEkf) {
      ekfTether.visible = false;
      return;
    }

    if (estPosWorld instanceof Vector3) {
      ekfGroup.position.copy(estPosWorld);
    } else if (Array.isArray(estPosWorld) && estPosWorld.length >= 3) {
      ekfGroup.position.set(estPosWorld[0], estPosWorld[1], estPosWorld[2]);
    } else if (typeof estPosWorld === 'object') {
      ekfGroup.position.set(estPosWorld.x || 0, estPosWorld.y || 0, estPosWorld.z || 0);
    }

    let rx, ry, rz;
    if (Array.isArray(sigmaM) && sigmaM.length >= 3) {
      rx = Math.max(0.25, Math.min(28, Number(sigmaM[0]) * 3));
      ry = Math.max(0.25, Math.min(28, Number(sigmaM[1]) * 3));
      rz = Math.max(0.25, Math.min(28, Number(sigmaM[2]) * 3));
    } else {
      const s = Math.max(0.25, Math.min(28, (Number(sigmaM) || 0.5) * 3));
      rx = s;
      ry = s * 0.88;
      rz = s;
    }
    ekfEllipsoid.scale.set(rx, ry, rz);
    ekfCrossGroup.scale.setScalar(Math.max(0.6, markerScale));

    // Shift ellipsoid tint toward amber/crimson when 3-sigma uncertainty swells (e.g. GPS blackout)
    const maxSig = Math.max(rx, ry, rz) / 3;
    const hex = maxSig > 3.0 ? 0xff7a3d : maxSig > 1.4 ? 0xffb838 : 0x3fd8f4;
    ekfShellMat.color.setHex(hex);
    ekfWireMat.color.setHex(hex);

    if (truePosWorld) {
      const tx = truePosWorld instanceof Vector3 ? truePosWorld.x : (Array.isArray(truePosWorld) ? truePosWorld[0] : truePosWorld.x || 0);
      const ty = truePosWorld instanceof Vector3 ? truePosWorld.y : (Array.isArray(truePosWorld) ? truePosWorld[1] : truePosWorld.y || 0);
      const tz = truePosWorld instanceof Vector3 ? truePosWorld.z : (Array.isArray(truePosWorld) ? truePosWorld[2] : truePosWorld.z || 0);
      ekfTetherPos[0] = tx;
      ekfTetherPos[1] = ty;
      ekfTetherPos[2] = tz;
      ekfTetherPos[3] = ekfGroup.position.x;
      ekfTetherPos[4] = ekfGroup.position.y;
      ekfTetherPos[5] = ekfGroup.position.z;
      ekfTetherGeo.attributes.position.needsUpdate = true;
      ekfTether.visible = true;
    } else {
      ekfTether.visible = false;
    }
  }

  function setPredictedTrajectory(pointsWorld = [], {
    coordFrame = 'three',
    color = 0xffb838,
    visible = true,
    showWaypoints = true
  } = {}) {
    while (predictedWaypoints.children.length > 0) {
      predictedWaypoints.remove(predictedWaypoints.children[0]);
    }
    if (!Array.isArray(pointsWorld) || pointsWorld.length < 2) {
      hasPredictedPoints = false;
      predictedGroup.visible = false;
      return;
    }

    const pts = pointsWorld.map(p => {
      if (p instanceof Vector3) return p.clone();
      if (Array.isArray(p) && p.length >= 3) {
        return coordFrame === 'sim'
          ? new Vector3(p[0], p[2], -p[1])
          : new Vector3(p[0], p[1], p[2]);
      }
      return new Vector3(p.x || 0, p.y || 0, p.z || 0);
    });

    predictedGeo.setFromPoints(pts);
    predictedLine.computeLineDistances();
    predictedMat.color.setHex(color);
    waypointMat.color.setHex(color);

    if (showWaypoints) {
      const stride = Math.max(1, Math.floor(pts.length / 8));
      for (let i = 0; i < pts.length; i += stride) {
        const bead = new Mesh(waypointGeo, waypointMat);
        bead.position.copy(pts[i]);
        bead.scale.setScalar(markerScale);
        bead.renderOrder = 15;
        predictedWaypoints.add(bead);
      }
    }

    hasPredictedPoints = true;
    showPredicted = Boolean(visible);
    predictedGroup.visible = showPredicted;
  }

  function setGlideSlopeCone(visible = true, radius = 38, height = 95, { padPos = null, color = null } = {}) {
    if (Math.abs(radius - glideRadius) > 0.25 || Math.abs(height - glideHeight) > 0.25) {
      rebuildGlideSlope(radius, height);
    }
    if (color !== null) {
      glideConeMat.color.setHex(color);
      glideWireMat.color.setHex(color);
    }
    if (padPos) {
      if (padPos instanceof Vector3) glideSlopeGroup.position.copy(padPos);
      else if (Array.isArray(padPos)) glideSlopeGroup.position.set(padPos[0], padPos[2], -padPos[1]);
    }
    showGlideSlope = Boolean(visible);
    glideSlopeGroup.visible = showGlideSlope;
  }

  function clearTrajectory() {
    trailCount = 0;
    trailGeo.setDrawRange(0, 0);
    trajectoryLine.visible = false;
  }

  function pushTrajectoryPoint(pos, speed = 0) {
    if (trailCount >= MAX_TRAIL) {
      const half = Math.floor(MAX_TRAIL / 2);
      for (let i = 0; i < half; i++) {
        const src = i * 2 * 3;
        const dst = i * 3;
        trailPositions[dst] = trailPositions[src];
        trailPositions[dst + 1] = trailPositions[src + 1];
        trailPositions[dst + 2] = trailPositions[src + 2];
        trailColors[dst] = trailColors[src];
        trailColors[dst + 1] = trailColors[src + 1];
        trailColors[dst + 2] = trailColors[src + 2];
      }
      trailCount = half;
    }
    const i3 = trailCount * 3;
    trailPositions[i3] = pos.x;
    trailPositions[i3 + 1] = pos.y;
    trailPositions[i3 + 2] = pos.z;
    speedToColor(speed, _col);
    trailColors[i3] = _col.r;
    trailColors[i3 + 1] = _col.g;
    trailColors[i3 + 2] = _col.b;
    trailCount++;
    tPosAttr.needsUpdate = true;
    tColAttr.needsUpdate = true;
    trailGeo.setDrawRange(0, trailCount);
    trajectoryLine.visible = showTrajectory && trailCount > 1;
  }

  function setTrajectoryFromFrames(frames) {
    clearTrajectory();
    if (!frames || frames.length < 2) return;
    const stride = Math.max(1, Math.ceil(frames.length / MAX_TRAIL));
    for (let i = 0; i < frames.length; i += stride) {
      const f = frames[i];
      let spd = 0;
      if (i > 0) {
        const prev = frames[Math.max(0, i - stride)];
        const dt = Math.max(1e-4, f.time - prev.time);
        spd = f.position.distanceTo(prev.position) / dt;
      }
      pushTrajectoryPoint(f.position, spd);
    }
  }

  function update({ rocketGroup, nozzlePos, physics, fallbackMassKg = 2800 } = {}) {
    if (!rocketGroup) return;
    if (!showComCop && !showForces) return;

    rocketGroup.updateMatrixWorld(true);
    const comBody = physics?.com_body_m ?? [0, 0, -0.35];
    const copBody = physics?.cop_body_m ?? [0, 0, 0.85];
    _comWorld.set(comBody[0], comBody[2], -comBody[1]).applyMatrix4(rocketGroup.matrixWorld);
    _copWorld.set(copBody[0], copBody[2], -copBody[1]).applyMatrix4(rocketGroup.matrixWorld);

    if (showComCop) {
      comMarker.position.copy(_comWorld);
      copMarker.position.copy(_copWorld);
      marginPos[0] = _comWorld.x;
      marginPos[1] = _comWorld.y;
      marginPos[2] = _comWorld.z;
      marginPos[3] = _copWorld.x;
      marginPos[4] = _copWorld.y;
      marginPos[5] = _copWorld.z;
      marginGeo.attributes.position.needsUpdate = true;
    }

    if (showForces) {
      const forceScale = 1 / 12000;
      const mass = physics?.mass_kg ?? fallbackMassKg;

      if (physics?.thrust_vector_world_n && nozzlePos) {
        const [fx, fy, fz] = physics.thrust_vector_world_n;
        _vec.set(fx, fz, -fy);
        thrustArrow.set(nozzlePos, _vec, forceScale, 0.15, 8.5);
      } else {
        thrustArrow.group.visible = false;
      }

      const gSim = physics?.gravity_world_mps2 ?? [0, 0, -9.80665];
      _vec.set(gSim[0] * mass, gSim[2] * mass, -gSim[1] * mass);
      gravityArrow.set(_comWorld, _vec, forceScale, 0.15, 7.5);

      if (physics?.drag_world_n) {
        const [dx, dy, dz] = physics.drag_world_n;
        _vec.set(dx, dz, -dy);
        dragArrow.set(_copWorld, _vec, forceScale * 6.0, 0.15, 6.5);
      } else {
        dragArrow.group.visible = false;
      }

      liftArrow.group.visible = false;

      if (physics?.wind_world_mps) {
        const [wx, wy, wz] = physics.wind_world_mps;
        _vec.set(wx, wz, -wy);
        _windOrigin.copy(_copWorld).add(new Vector3(0, 2.2 * markerScale, 0));
        windArrow.set(_windOrigin, _vec, 0.32, 0.15, 6.0);
      } else {
        windArrow.group.visible = false;
      }
    }
  }

  function updateWindTunnel({
    rocketGroup,
    comZ = 0,
    copZ = 1.2,
    dragVecThree = null,
    liftVecThree = null,
    windVecThree = null
  } = {}) {
    if (!rocketGroup) return;
    rocketGroup.updateMatrixWorld(true);
    comCopGroup.visible = true;
    forcesGroup.visible = true;

    _comWorld.set(0, comZ, 0).applyMatrix4(rocketGroup.matrixWorld);
    _copWorld.set(0, copZ, 0).applyMatrix4(rocketGroup.matrixWorld);
    comMarker.position.copy(_comWorld);
    copMarker.position.copy(_copWorld);
    marginPos[0] = _comWorld.x;
    marginPos[1] = _comWorld.y;
    marginPos[2] = _comWorld.z;
    marginPos[3] = _copWorld.x;
    marginPos[4] = _copWorld.y;
    marginPos[5] = _copWorld.z;
    marginGeo.attributes.position.needsUpdate = true;

    thrustArrow.group.visible = false;
    gravityArrow.group.visible = false;

    if (dragVecThree) dragArrow.set(_copWorld, dragVecThree, 0.0012, 0.2, 6.8);
    else dragArrow.group.visible = false;

    if (liftVecThree) liftArrow.set(_copWorld, liftVecThree, 0.0012, 0.2, 6.8);
    else liftArrow.group.visible = false;

    if (windVecThree) {
      _windOrigin.copy(_copWorld).add(new Vector3(-3.2, -2.5, 0));
      windArrow.set(_windOrigin, windVecThree, 0.075, 0.25, 5.5);
    } else {
      windArrow.group.visible = false;
    }
  }

  return {
    root,
    trajectoryLine,
    predictedLine,
    glideSlopeGroup,
    ekfGroup,
    setSVGFallback,
    setScaleMode,
    setOptions,
    clearTrajectory,
    pushTrajectoryPoint,
    setTrajectoryFromFrames,
    setPredictedTrajectory,
    setGlideSlopeCone,
    setEkfEstimate,
    update,
    updateWindTunnel
  };
}

export const createPhysicsVectors = createPhysicsOverlay;
