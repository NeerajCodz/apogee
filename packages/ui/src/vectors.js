import {
  BufferAttribute,
  BufferGeometry,
  Color,
  ConeGeometry,
  CylinderGeometry,
  DynamicDrawUsage,
  Group,
  Line,
  LineBasicMaterial,
  Mesh,
  MeshBasicMaterial,
  OctahedronGeometry,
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

  let trailCount = 0;
  let showComCop = false;
  let showForces = false;
  let showTrajectory = true;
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

  function setOptions({ comCop, forces, trajectory } = {}) {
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
    setSVGFallback,
    setScaleMode,
    setOptions,
    clearTrajectory,
    pushTrajectoryPoint,
    setTrajectoryFromFrames,
    update,
    updateWindTunnel
  };
}

export const createPhysicsVectors = createPhysicsOverlay;
