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
  Mesh,
  NormalBlending,
  Points,
  Quaternion,
  ShaderMaterial,
  Vector3
} from 'three';
import { createParticleTextures } from './textures.js';
import { createVolumetricPlumeMaterial } from './shaders.js';

const PARTICLE_VERT = `
attribute float aSize;
attribute float aAlpha;
attribute vec3 aColor;
uniform float uScale;
varying float vAlpha;
varying vec3 vColor;

void main() {
  vAlpha = aAlpha;
  vColor = aColor;
  vec4 mv = modelViewMatrix * vec4(position, 1.0);
  gl_Position = projectionMatrix * mv;
  float dist = max(0.6, -mv.z);
  gl_PointSize = clamp(aSize * (uScale / dist), 1.0, 260.0);
}
`;

const PARTICLE_FRAG = `
uniform sampler2D uMap;
uniform float uHasMap;
varying float vAlpha;
varying vec3 vColor;

void main() {
  if (vAlpha <= 0.004) discard;
  vec4 tex;
  if (uHasMap > 0.5) {
    tex = texture2D(uMap, gl_PointCoord);
  } else {
    float d = length(gl_PointCoord - vec2(0.5)) * 2.0;
    float falloff = smoothstep(1.0, 0.0, d);
    tex = vec4(1.0, 1.0, 1.0, falloff * falloff);
  }
  float alpha = tex.a * vAlpha;
  if (alpha <= 0.004) discard;
  gl_FragColor = vec4(vColor * tex.rgb, alpha);
}
`;

const PLUME_CORE_VERT = `
varying vec2 vUv;
void main() {
  vUv = uv;
  gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
}
`;

function createPool(maxCount, map, additive) {
  const positions = new Float32Array(maxCount * 3);
  const colors = new Float32Array(maxCount * 3);
  const sizes = new Float32Array(maxCount);
  const alphas = new Float32Array(maxCount);

  const vel = new Float32Array(maxCount * 3);
  const age = new Float32Array(maxCount);
  const life = new Float32Array(maxCount);
  const size0 = new Float32Array(maxCount);
  const size1 = new Float32Array(maxCount);
  const alpha0 = new Float32Array(maxCount);
  const kind = new Uint8Array(maxCount);
  const alive = new Uint8Array(maxCount);

  const geo = new BufferGeometry();
  const posAttr = new BufferAttribute(positions, 3);
  posAttr.setUsage(DynamicDrawUsage);
  const colAttr = new BufferAttribute(colors, 3);
  colAttr.setUsage(DynamicDrawUsage);
  const sizeAttr = new BufferAttribute(sizes, 1);
  sizeAttr.setUsage(DynamicDrawUsage);
  const alphaAttr = new BufferAttribute(alphas, 1);
  alphaAttr.setUsage(DynamicDrawUsage);

  geo.setAttribute('position', posAttr);
  geo.setAttribute('aColor', colAttr);
  geo.setAttribute('aSize', sizeAttr);
  geo.setAttribute('aAlpha', alphaAttr);

  const mat = new ShaderMaterial({
    vertexShader: PARTICLE_VERT,
    fragmentShader: PARTICLE_FRAG,
    transparent: true,
    depthWrite: false,
    blending: additive ? AdditiveBlending : NormalBlending,
    uniforms: {
      uMap: { value: map },
      uHasMap: { value: map ? 1.0 : 0.0 },
      uScale: { value: 420.0 }
    }
  });

  const points = new Points(geo, mat);
  points.frustumCulled = false;

  let cursor = 0;

  function spawn(px, py, pz, vx, vy, vz, lifetime, s0, s1, a0, r, g, b, pKind) {
    const i = cursor;
    cursor = (cursor + 1) % maxCount;
    const i3 = i * 3;
    positions[i3] = px;
    positions[i3 + 1] = py;
    positions[i3 + 2] = pz;
    vel[i3] = vx;
    vel[i3 + 1] = vy;
    vel[i3 + 2] = vz;
    colors[i3] = r;
    colors[i3 + 1] = g;
    colors[i3 + 2] = b;
    age[i] = 0;
    life[i] = Math.max(0.05, lifetime);
    size0[i] = s0;
    size1[i] = s1;
    alpha0[i] = a0;
    sizes[i] = s0;
    alphas[i] = a0;
    kind[i] = pKind;
    alive[i] = 1;
  }

  function clear() {
    alive.fill(0);
    alphas.fill(0);
    sizes.fill(0);
    alphaAttr.needsUpdate = true;
    sizeAttr.needsUpdate = true;
  }

  function syncAttributes() {
    posAttr.needsUpdate = true;
    colAttr.needsUpdate = true;
    sizeAttr.needsUpdate = true;
    alphaAttr.needsUpdate = true;
  }

  return {
    maxCount, points, mat, positions, colors, sizes, alphas,
    vel, age, life, size0, size1, alpha0, kind, alive,
    spawn, clear, syncAttributes
  };
}

export function createParticleEngine(scene) {
  const group = new Group();
  group.name = 'particle_physics';
  scene.add(group);

  const textures = createParticleTextures();

  const firePool = createPool(1400, textures.fire, true);
  firePool.points.renderOrder = 4;
  group.add(firePool.points);

  const sparkPool = createPool(420, textures.spark, true);
  sparkPool.points.renderOrder = 5;
  group.add(sparkPool.points);

  const smokePool = createPool(1350, textures.smoke, false);
  smokePool.points.renderOrder = 3;
  group.add(smokePool.points);

  const plumeGroup = new Group();
  plumeGroup.name = 'exhaust_plume_core';
  group.add(plumeGroup);

  // Layered custom GLSL Volumetric Plume: crisp Mach-diamond inner core + billowing outer shear bell
  const plumeInnerMat = createVolumetricPlumeMaterial({ layer: 1.0, tint: 0xffffff });
  const plumeOuterMat = createVolumetricPlumeMaterial({ layer: 0.0, tint: 0xffd6b0 });

  const innerGeo = new CylinderGeometry(0.62, 0.22, 1.0, 28, 22, true);
  const plumeCore = new Mesh(innerGeo, plumeInnerMat);
  plumeCore.name = 'plume_inner_volumetric';
  plumeCore.position.y = -0.5;
  plumeCore.renderOrder = 6;
  plumeGroup.add(plumeCore);

  const outerGeo = new CylinderGeometry(0.88, 0.42, 1.0, 28, 22, true);
  const plumeOuter = new Mesh(outerGeo, plumeOuterMat);
  plumeOuter.name = 'plume_outer_volumetric';
  plumeOuter.position.y = -0.5;
  plumeOuter.renderOrder = 5;
  plumeGroup.add(plumeOuter);

  const diamondMat = new ShaderMaterial({
    vertexShader: PLUME_CORE_VERT,
    fragmentShader: `
      uniform float uAlpha;
      uniform float uPropellantMode;
      varying vec2 vUv;
      void main() {
        float c = 1.0 - abs(vUv.y - 0.5) * 2.0;
        vec3 kero = mix(vec3(1.0, 0.72, 0.35), vec3(0.92, 0.96, 1.0), c);
        vec3 meth = mix(vec3(0.45, 0.52, 1.0), vec3(0.88, 0.95, 1.0), c);
        vec3 col = mix(kero, meth, clamp(uPropellantMode, 0.0, 1.0));
        gl_FragColor = vec4(col * mix(1.6, 1.95, uPropellantMode), pow(c, mix(1.5, 1.25, uPropellantMode)) * uAlpha);
      }
    `,
    transparent: true,
    depthWrite: false,
    blending: AdditiveBlending,
    side: DoubleSide,
    uniforms: { uAlpha: { value: 0 }, uPropellantMode: { value: 0.0 } }
  });

  const machDiamonds = [];
  for (let i = 0; i < 5; i++) {
    const dMesh = new Mesh(new ConeGeometry(0.45, 0.9, 14, 1, false), diamondMat);
    plumeGroup.add(dMesh);
    machDiamonds.push(dMesh);
  }
  plumeGroup.visible = false;

  // Ambient 3D wind streaks & wind-tunnel streamline pool
  const WIND_COUNT = 380;
  const windPositions = new Float32Array(WIND_COUNT * 3);
  const windColors = new Float32Array(WIND_COUNT * 3);
  const windSizes = new Float32Array(WIND_COUNT);
  const windAlphas = new Float32Array(WIND_COUNT);

  const windGeo = new BufferGeometry();
  const wPosAttr = new BufferAttribute(windPositions, 3);
  wPosAttr.setUsage(DynamicDrawUsage);
  const wColAttr = new BufferAttribute(windColors, 3);
  wColAttr.setUsage(DynamicDrawUsage);
  const wSizeAttr = new BufferAttribute(windSizes, 1);
  wSizeAttr.setUsage(DynamicDrawUsage);
  const wAlphaAttr = new BufferAttribute(windAlphas, 1);
  wAlphaAttr.setUsage(DynamicDrawUsage);
  windGeo.setAttribute('position', wPosAttr);
  windGeo.setAttribute('aColor', wColAttr);
  windGeo.setAttribute('aSize', wSizeAttr);
  windGeo.setAttribute('aAlpha', wAlphaAttr);

  const windMat = new ShaderMaterial({
    vertexShader: PARTICLE_VERT,
    fragmentShader: PARTICLE_FRAG,
    transparent: true,
    depthWrite: false,
    blending: NormalBlending,
    uniforms: {
      uMap: { value: textures.smoke },
      uHasMap: { value: textures.smoke ? 1.0 : 0.0 },
      uScale: { value: 380.0 }
    }
  });
  const windPoints = new Points(windGeo, windMat);
  windPoints.frustumCulled = false;
  windPoints.renderOrder = 2;
  group.add(windPoints);

  function initWindField(center, boxRadius) {
    for (let i = 0; i < WIND_COUNT; i++) {
      const i3 = i * 3;
      windPositions[i3] = center.x + (Math.random() - 0.5) * boxRadius * 2;
      windPositions[i3 + 1] = Math.max(0.4, Math.random() * boxRadius * 1.4);
      windPositions[i3 + 2] = center.z + (Math.random() - 0.5) * boxRadius * 2;
      windColors[i3] = 0.82;
      windColors[i3 + 1] = 0.88;
      windColors[i3 + 2] = 0.94;
      windSizes[i] = 0.35 + Math.random() * 0.55;
      windAlphas[i] = 0.0;
    }
    wPosAttr.needsUpdate = true;
    wColAttr.needsUpdate = true;
    wSizeAttr.needsUpdate = true;
    wAlphaAttr.needsUpdate = true;
  }

  initWindField(new Vector3(0, 12, 0), 34);

  const _down = new Vector3(0, -1, 0);
  const _quat = new Quaternion();
  const _perp1 = new Vector3();
  const _perp2 = new Vector3();
  const _podWorld = new Vector3();
  const _podDir = new Vector3();
  const _tmpColor = new Color();

  let enabled = true;
  let exploded = false;
  let currentPlanet = 'earth';
  let currentPadMode = 'fixed';
  let currentPropellant = 'kerolox';
  let scaleMode = 'v2';
  let streamlineCfg = {
    enabled: false,
    windSpeedMps: 45,
    aoaRad: 0,
    rocketRadius: 0.72,
    rocketLength: 12.0,
    airDensity: 1.225,
    centerY: 0
  };

  function setEnabled(flag) {
    enabled = Boolean(flag);
    group.visible = enabled;
  }

  function setPlanet(planet) {
    currentPlanet = planet || 'earth';
  }

  function setPadMode(padMode) {
    currentPadMode = padMode === 'droneship' ? 'droneship' : 'fixed';
  }

  function setPropellantType(propellantType) {
    const mode = propellantType === 'methalox' ? 'methalox' : 'kerolox';
    currentPropellant = mode;
    const mVal = mode === 'methalox' ? 1.0 : 0.0;
    plumeInnerMat.uniforms.uPropellantMode.value = mVal;
    plumeOuterMat.uniforms.uPropellantMode.value = mVal;
    plumeOuterMat.uniforms.uTint.value.setHex(mode === 'methalox' ? 0xb5ccff : 0xffd6b0);
    diamondMat.uniforms.uPropellantMode.value = mVal;
  }

  function setScaleMode(mode) {
    scaleMode = mode === 'v1' ? 'v1' : 'v2';
  }

  function setStreamlineMode(cfg = {}) {
    streamlineCfg = { ...streamlineCfg, ...cfg };
    if (streamlineCfg.enabled) {
      // Seed particles neatly in an upstream laminar wind-tunnel grid
      for (let i = 0; i < WIND_COUNT; i++) {
        const i3 = i * 3;
        windPositions[i3] = (Math.random() - 0.5) * 26;
        windPositions[i3 + 1] = streamlineCfg.centerY + (Math.random() - 0.5) * 16;
        windPositions[i3 + 2] = (Math.random() - 0.5) * 9;
        windSizes[i] = 0.28 + Math.random() * 0.34;
      }
      wPosAttr.needsUpdate = true;
      wSizeAttr.needsUpdate = true;
    }
  }

  function setViewportHeight(heightPx) {
    const s = Math.max(180, heightPx * 0.52);
    firePool.mat.uniforms.uScale.value = s;
    sparkPool.mat.uniforms.uScale.value = s;
    smokePool.mat.uniforms.uScale.value = s;
    windMat.uniforms.uScale.value = s;
  }

  function reset() {
    firePool.clear();
    sparkPool.clear();
    smokePool.clear();
    plumeGroup.visible = false;
    exploded = false;
  }

  function triggerExplosion(pos, padY = 0) {
    const sc = scaleMode === 'v1' ? 0.32 : 1.0;
    for (let i = 0; i < 160; i++) {
      const theta = Math.random() * Math.PI * 2;
      const phi = Math.acos(2 * Math.random() - 1);
      const spd = (4 + Math.random() * 20) * sc;
      firePool.spawn(
        pos.x + (Math.random() - 0.5) * 1.6 * sc,
        Math.max(padY + 0.25, pos.y + (Math.random() - 0.5) * 1.6 * sc),
        pos.z + (Math.random() - 0.5) * 1.6 * sc,
        Math.sin(phi) * Math.cos(theta) * spd,
        Math.abs(Math.cos(phi)) * spd * 1.15 + 3 * sc,
        Math.sin(phi) * Math.sin(theta) * spd,
        0.7 + Math.random() * 1.1,
        2.4 * sc, 6.5 * sc, 0.95,
        1.0, 0.72, 0.22, 0
      );
    }
    for (let i = 0; i < 140; i++) {
      const a = Math.random() * Math.PI * 2;
      const r = Math.random() * 3.5 * sc;
      const spd = (3 + Math.random() * 13) * sc;
      smokePool.spawn(
        pos.x + Math.cos(a) * r,
        Math.max(padY + 0.3, pos.y + Math.random() * 1.5 * sc),
        pos.z + Math.sin(a) * r,
        Math.cos(a) * spd, (4 + Math.random() * 11) * sc, Math.sin(a) * spd,
        2.2 + Math.random() * 2.8,
        2.6 * sc, 11.0 * sc, 0.72,
        0.18, 0.16, 0.15, 1
      );
    }
    for (let i = 0; i < 160; i++) {
      const a = Math.random() * Math.PI * 2;
      const spd = (8 + Math.random() * 32) * sc;
      sparkPool.spawn(
        pos.x, Math.max(padY + 0.3, pos.y), pos.z,
        Math.cos(a) * spd, (6 + Math.random() * 22) * sc, Math.sin(a) * spd,
        1.1 + Math.random() * 1.6,
        0.45 * sc, 0.12 * sc, 1.0,
        1.0, 0.75, 0.32, 2
      );
    }
  }

  function stepStreamlines(h, timeS) {
    const { windSpeedMps, aoaRad, rocketRadius, rocketLength, airDensity, centerY } = streamlineCfg;
    const visSpeed = Math.max(4, Math.min(48, windSpeedMps * 0.42));
    const flowDirX = Math.sin(aoaRad);
    const flowDirY = Math.cos(aoaRad);
    const atmVis = Math.max(0.12, Math.min(1.0, airDensity / 1.225));
    const halfLen = rocketLength * 0.54;
    const bodyR = rocketRadius * 1.25;

    for (let i = 0; i < WIND_COUNT; i++) {
      const i3 = i * 3;
      let px = windPositions[i3];
      let py = windPositions[i3 + 1] - centerY;
      let pz = windPositions[i3 + 2];

      // Base freestream flow moving along (+sin(aoa), +cos(aoa)) or bottom-up / side-on wind tunnel flow
      let vx = flowDirX * visSpeed;
      let vy = flowDirY * visSpeed;
      let vz = 0;

      // Potential-flow aerodynamic deflection around cylindrical booster hull
      const radialDist = Math.hypot(px, pz);
      let pressureBoost = 0;
      if (Math.abs(py) < halfLen && radialDist < bodyR * 3.2) {
        const safeR = Math.max(bodyR * 0.65, radialDist);
        const factor = Math.pow(bodyR / safeR, 2.2);
        vx += (px / safeR) * visSpeed * factor * 1.4;
        vz += (pz / safeR) * visSpeed * factor * 1.4;
        pressureBoost = Math.min(1, factor * 1.15);
      }

      // Downstream wake vortex turbulence behind top/grid-fin wake
      if (py > halfLen * 0.65 && radialDist < bodyR * 2.6) {
        const wake = Math.max(0, 1 - radialDist / (bodyR * 2.6));
        vx += Math.sin(timeS * 14 + i * 1.3 + py) * visSpeed * 0.25 * wake;
        vz += Math.cos(timeS * 12 + i * 0.9 - py) * visSpeed * 0.25 * wake;
        pressureBoost = Math.max(pressureBoost, wake * 0.8);
      }

      px += vx * h;
      py += vy * h;
      pz += vz * h;

      // Wrap smoothly in tunnel volume
      if (py > 10.5 || Math.abs(px) > 13.5 || Math.abs(pz) > 6.5) {
        px = (Math.random() - 0.5) * 14 - flowDirX * 8;
        py = -9.5 - Math.random() * 2.0;
        pz = (Math.random() - 0.5) * 6.5;
      }

      windPositions[i3] = px;
      windPositions[i3 + 1] = py + centerY;
      windPositions[i3 + 2] = pz;

      // Color by local aerodynamic velocity/deflection: cyan freestream -> amber high-shear wake
      windColors[i3] = 0.25 + pressureBoost * 0.75;
      windColors[i3 + 1] = 0.85 - pressureBoost * 0.22;
      windColors[i3 + 2] = 1.0 - pressureBoost * 0.72;
      windAlphas[i] = (0.32 + pressureBoost * 0.45) * atmVis * Math.min(1, windSpeedMps / 12);
    }

    wPosAttr.needsUpdate = true;
    wColAttr.needsUpdate = true;
    wAlphaAttr.needsUpdate = true;
  }

  function step({
    dt = 1 / 60,
    timeS = 0,
    nozzlePos,
    exhaustDir,
    nozzleExitRadius = 0.4,
    rocketPos,
    rocketVel = null,
    rocketGroup = null,
    rcsPods = [],
    failedNozzles = null,
    throttle = 0,
    airDensity = 1.225,
    pressureRatio = null,
    windThree = null,
    rcsTorque = null,
    padY = 0,
    padMode = null,
    propellantType = null,
    gravityMag = 9.81,
    outcome = null
  } = {}) {
    if (!enabled) return;
    const h = Math.max(0.001, Math.min(dt, 0.05));
    if (padMode === 'fixed' || padMode === 'droneship') currentPadMode = padMode;
    if (propellantType === 'kerolox' || propellantType === 'methalox') {
      if (propellantType !== currentPropellant) setPropellantType(propellantType);
    }

    if (streamlineCfg.enabled) {
      plumeGroup.visible = false;
      stepStreamlines(h, timeS);
      return;
    }

    const sc = scaleMode === 'v1' ? 0.3 : 1.0;
    const atm = Number.isFinite(pressureRatio)
      ? Math.max(0, Math.min(1, pressureRatio))
      : Math.max(0, Math.min(1, airDensity / 1.225));
    const wx = windThree ? windThree.x : 0;
    const wy = windThree ? windThree.y : 0;
    const wz = windThree ? windThree.z : 0;

    if (outcome === 'crashed' && !exploded && rocketPos) {
      exploded = true;
      triggerExplosion(rocketPos, padY);
    } else if (outcome !== 'crashed') {
      exploded = false;
    }

    if (exhaustDir) {
      if (Math.abs(exhaustDir.y) < 0.9) _perp1.set(0, 1, 0).cross(exhaustDir).normalize();
      else _perp1.set(1, 0, 0).cross(exhaustDir).normalize();
      _perp2.crossVectors(exhaustDir, _perp1).normalize();
    }

    // 1. Layered Custom GLSL Volumetric Plume Core & Mach Shock Diamonds
    if (throttle > 0.02 && nozzlePos && exhaustDir && outcome !== 'crashed') {
      plumeGroup.visible = true;
      plumeGroup.position.copy(nozzlePos);
      _quat.setFromUnitVectors(_down, exhaustDir);
      plumeGroup.quaternion.copy(_quat);

      const vacuumSpread = 1.0 + (1.0 - atm) * 1.45;
      const coreLen = (3.2 + throttle * 7.6) * sc;
      const coreRad = nozzleExitRadius * (1.15 + throttle * 0.5) * vacuumSpread;

      plumeCore.scale.set(coreRad, coreLen, coreRad);
      plumeCore.position.y = -coreLen * 0.5;
      plumeInnerMat.uniforms.uTime.value = timeS;
      plumeInnerMat.uniforms.uThrottle.value = throttle;
      plumeInnerMat.uniforms.uPressureRatio.value = atm;

      const outerLen = coreLen * (1.28 + (1.0 - atm) * 0.35);
      const outerRad = coreRad * (1.42 + (1.0 - atm) * 0.65);
      plumeOuter.scale.set(outerRad, outerLen, outerRad);
      plumeOuter.position.y = -outerLen * 0.5;
      plumeOuterMat.uniforms.uTime.value = timeS;
      plumeOuterMat.uniforms.uThrottle.value = throttle * 0.85;
      plumeOuterMat.uniforms.uPressureRatio.value = atm;

      diamondMat.uniforms.uAlpha.value = throttle * Math.max(0, (atm - 0.05) / 0.95) * 0.85;
      for (let i = 0; i < machDiamonds.length; i++) {
        const d = machDiamonds[i];
        const frac = (i + 0.62) / (machDiamonds.length + 0.55);
        const distY = -frac * coreLen * 0.88;
        const shrink = (1 - frac * 0.64) * nozzleExitRadius * (0.68 + 0.25 * throttle);
        const pulse = 0.93 + 0.13 * Math.sin(timeS * 58 + i * 1.7);
        d.position.set(0, distY, 0);
        d.scale.set(shrink * pulse, shrink * 2.0 * pulse, shrink * pulse);
        d.visible = atm > 0.08 && throttle > 0.14;
      }
    } else {
      plumeGroup.visible = false;
    }

    // 1b. Engine-Out Dark Oily Smoke Wisps from Failed Nozzles
    if (Array.isArray(failedNozzles) && failedNozzles.length > 0 && outcome !== 'crashed') {
      const rvx = rocketVel ? rocketVel.x : 0;
      const rvy = rocketVel ? rocketVel.y : 0;
      const rvz = rocketVel ? rocketVel.z : 0;
      for (const fPos of failedNozzles) {
        if (Math.random() < 0.72 * Math.max(0.4, h * 60)) {
          smokePool.spawn(
            fPos.x + (Math.random() - 0.5) * 0.12 * sc,
            fPos.y - 0.1 * sc,
            fPos.z + (Math.random() - 0.5) * 0.12 * sc,
            rvx * 0.35 + wx * 0.4 + (Math.random() - 0.5) * 1.2 * sc,
            rvy * 0.2 - (2.0 + Math.random() * 2.5) * sc,
            rvz * 0.35 + wz * 0.4 + (Math.random() - 0.5) * 1.2 * sc,
            0.9 + Math.random() * 0.9,
            0.42 * sc, 2.4 * sc, 0.52,
            0.12, 0.11, 0.11, 1
          );
        }
      }
    }

    // 2. Main Exhaust Plume + Pad Impingement
    let impPointX = 0;
    let impPointZ = 0;
    let impIntensity = 0;

    if (throttle > 0.02 && nozzlePos && exhaustDir && outcome !== 'crashed') {
      const rvx = rocketVel ? rocketVel.x : 0;
      const rvy = rocketVel ? rocketVel.y : 0;
      const rvz = rocketVel ? rocketVel.z : 0;
      const emitCount = Math.ceil((10 + throttle * 24) * (h * 60));
      const jetSpeed = (22 + throttle * 30) * sc;
      const spreadFactor = (0.09 + (1 - atm) * 0.26) * jetSpeed;

      for (let i = 0; i < emitCount; i++) {
        const a = Math.random() * Math.PI * 2;
        const rOff = Math.random() * nozzleExitRadius * 0.55;
        const sx = nozzlePos.x + (_perp1.x * Math.cos(a) + _perp2.x * Math.sin(a)) * rOff;
        const sy = nozzlePos.y + (_perp1.y * Math.cos(a) + _perp2.y * Math.sin(a)) * rOff;
        const sz = nozzlePos.z + (_perp1.z * Math.cos(a) + _perp2.z * Math.sin(a)) * rOff;

        const radialA = Math.random() * Math.PI * 2;
        const radialSpd = Math.random() * spreadFactor;
        const jetSpdJitter = jetSpeed * (0.8 + Math.random() * 0.4);
        const isMethalox = currentPropellant === 'methalox';
        firePool.spawn(
          sx, sy, sz,
          rvx + exhaustDir.x * jetSpdJitter + (_perp1.x * Math.cos(radialA) + _perp2.x * Math.sin(radialA)) * radialSpd,
          rvy + exhaustDir.y * jetSpdJitter + (_perp1.y * Math.cos(radialA) + _perp2.y * Math.sin(radialA)) * radialSpd,
          rvz + exhaustDir.z * jetSpdJitter + (_perp1.z * Math.cos(radialA) + _perp2.z * Math.sin(radialA)) * radialSpd,
          isMethalox ? (0.12 + Math.random() * 0.18) : (0.16 + Math.random() * 0.24),
          nozzleExitRadius * (isMethalox ? 1.55 : 2.1),
          nozzleExitRadius * (isMethalox ? 3.8 : 5.2 + (1 - atm) * 4.5),
          (isMethalox ? 0.56 : 0.72) + throttle * 0.24,
          isMethalox ? 0.80 : 1.0,
          isMethalox ? 0.90 : 0.94,
          isMethalox ? 1.0 : 0.85,
          isMethalox ? 4 : 0
        );
      }

      if (exhaustDir.y < -0.08 && nozzlePos.y > padY) {
        const rayT = (padY - nozzlePos.y) / exhaustDir.y;
        const maxRange = 28 * sc;
        if (rayT > 0 && rayT < maxRange) {
          impPointX = nozzlePos.x + exhaustDir.x * rayT;
          impPointZ = nozzlePos.z + exhaustDir.z * rayT;
          const prox = Math.max(0, 1 - rayT / maxRange);
          impIntensity = throttle * Math.pow(prox, 1.15);

          if (currentPadMode === 'droneship') _tmpColor.setRGB(0.86, 0.93, 0.98);
          else if (currentPlanet === 'mars') _tmpColor.setRGB(0.76, 0.46, 0.30);
          else if (currentPlanet === 'moon') _tmpColor.setRGB(0.62, 0.63, 0.66);
          else _tmpColor.setRGB(0.84, 0.82, 0.78);

          const dustCount = Math.ceil(impIntensity * 22 * (h * 60));
          for (let i = 0; i < dustCount; i++) {
            const a = Math.random() * Math.PI * 2;
            const ringR = (0.35 + Math.random() * 1.4) * sc;
            const outSpd = (9 + Math.random() * 22 * impIntensity) * sc;
            const upSpd = (0.8 + Math.random() * 3.8 * impIntensity) * sc;
            const shade = 0.82 + Math.random() * 0.22;
            smokePool.spawn(
              impPointX + Math.cos(a) * ringR,
              padY + (0.18 + Math.random() * 0.45) * sc,
              impPointZ + Math.sin(a) * ringR,
              Math.cos(a) * outSpd + wx * 0.35, upSpd, Math.sin(a) * outSpd + wz * 0.35,
              0.9 + Math.random() * 1.4,
              1.6 * sc, (5.2 + Math.random() * 5.5) * sc,
              (0.28 + impIntensity * 0.38) * (currentPlanet === 'moon' ? 0.65 : 1.0),
              _tmpColor.r * shade, _tmpColor.g * shade, _tmpColor.b * shade, 1
            );
          }

          if (impIntensity > 0.14) {
            const sparkCount = Math.ceil(impIntensity * 9 * (h * 60));
            for (let i = 0; i < sparkCount; i++) {
              const a = Math.random() * Math.PI * 2;
              const outSpd = (10 + Math.random() * 26 * impIntensity) * sc;
              const upSpd = (2.5 + Math.random() * 9.0 * impIntensity) * sc;
              sparkPool.spawn(
                impPointX + Math.cos(a) * 0.5 * sc,
                padY + 0.15 * sc,
                impPointZ + Math.sin(a) * 0.5 * sc,
                Math.cos(a) * outSpd, upSpd, Math.sin(a) * outSpd,
                0.35 + Math.random() * 0.65,
                0.32 * sc, 0.08 * sc, 0.95,
                1.0, 0.72 + Math.random() * 0.24, 0.25, 2
              );
            }
          }
        }
      }

      if (atm > 0.08 && Math.random() < throttle * 0.85) {
        const tailDist = (3.5 + Math.random() * 2.5) * sc;
        smokePool.spawn(
          nozzlePos.x + exhaustDir.x * tailDist,
          nozzlePos.y + exhaustDir.y * tailDist,
          nozzlePos.z + exhaustDir.z * tailDist,
          wx * 0.5 + (Math.random() - 0.5) * 1.5 * sc, -1.5 * sc, wz * 0.5 + (Math.random() - 0.5) * 1.5 * sc,
          1.1 + Math.random() * 1.1,
          1.3 * sc, 4.8 * sc, 0.16 * atm,
          0.86, 0.84, 0.82, 1
        );
      }
    }

    // 3. Cold-Gas Nitrogen RCS Puffs
    if (rcsTorque && rocketGroup && rcsPods.length > 0 && outcome !== 'crashed') {
      const tx = rcsTorque[0] || 0;
      const ty = rcsTorque[1] || 0;
      const tz = rcsTorque[2] || 0;
      const rollMag = Math.abs(tz);
      const pitchYawMag = Math.hypot(tx, ty);
      if (rollMag > 5 || pitchYawMag > 10) {
        rocketGroup.updateMatrixWorld(true);
        const rcsEmit = Math.min(4, Math.ceil((rollMag + pitchYawMag) / 140));
        for (let p = 0; p < rcsPods.length; p++) {
          const pod = rcsPods[p];
          _podWorld.copy(pod.localPos).applyMatrix4(rocketGroup.matrixWorld);
          if (rollMag > 5) {
            const sign = tz > 0 ? 1 : -1;
            _podDir.copy(pod.tangentDir).multiplyScalar(sign).transformDirection(rocketGroup.matrixWorld).normalize();
          } else {
            _podDir.copy(pod.outwardDir).transformDirection(rocketGroup.matrixWorld).normalize();
          }
          for (let k = 0; k < rcsEmit; k++) {
            const jetSpd = (7 + Math.random() * 6) * sc;
            smokePool.spawn(
              _podWorld.x, _podWorld.y, _podWorld.z,
              _podDir.x * jetSpd + (Math.random() - 0.5) * 1.8 * sc,
              _podDir.y * jetSpd + (Math.random() - 0.5) * 1.8 * sc,
              _podDir.z * jetSpd + (Math.random() - 0.5) * 1.8 * sc,
              0.16 + Math.random() * 0.16,
              0.24 * sc, 1.15 * sc, 0.55,
              0.94, 0.98, 1.0, 3
            );
          }
        }
      }
    }

    // 4. Integrate Fire Pool
    {
      const p = firePool;
      for (let i = 0; i < p.maxCount; i++) {
        if (!p.alive[i]) continue;
        p.age[i] += h;
        const u = p.age[i] / p.life[i];
        if (u >= 1.0) {
          p.alive[i] = 0;
          p.alphas[i] = 0;
          continue;
        }
        const i3 = i * 3;
        p.positions[i3] += p.vel[i3] * h;
        p.positions[i3 + 1] += p.vel[i3 + 1] * h;
        p.positions[i3 + 2] += p.vel[i3 + 2] * h;

        if (p.positions[i3 + 1] <= padY + 0.08 * sc) {
          p.positions[i3 + 1] = padY + 0.08 * sc;
          const dx = p.positions[i3] - impPointX;
          const dz = p.positions[i3 + 2] - impPointZ;
          const dist = Math.hypot(dx, dz) + 0.05;
          const speed = Math.hypot(p.vel[i3], p.vel[i3 + 1], p.vel[i3 + 2]) * 0.84;
          p.vel[i3] = (dx / dist) * speed + (Math.random() - 0.5) * 2.5 * sc;
          p.vel[i3 + 1] = (0.4 + Math.random() * 1.8) * sc;
          p.vel[i3 + 2] = (dz / dist) * speed + (Math.random() - 0.5) * 2.5 * sc;
        }

        const drag = Math.exp(-2.2 * h);
        p.vel[i3] *= drag;
        p.vel[i3 + 1] *= drag;
        p.vel[i3 + 2] *= drag;

        p.sizes[i] = p.size0[i] + (p.size1[i] - p.size0[i]) * u;
        p.alphas[i] = p.alpha0[i] * Math.pow(1 - u, 1.35);

        if (p.kind[i] === 4) {
          // Methalox (LOX/CH4) clean blue-violet ion plume fade
          if (u < 0.30) {
            const k = u / 0.30;
            p.colors[i3] = 0.82 - k * 0.30;
            p.colors[i3 + 1] = 0.92 - k * 0.24;
            p.colors[i3 + 2] = 1.0;
          } else {
            const k = (u - 0.30) / 0.70;
            p.colors[i3] = 0.52 - k * 0.24;
            p.colors[i3 + 1] = 0.68 - k * 0.46;
            p.colors[i3 + 2] = 1.0 - k * 0.20;
          }
        } else if (u < 0.22) {
          const k = u / 0.22;
          p.colors[i3] = 1.0;
          p.colors[i3 + 1] = 0.96 - k * 0.16;
          p.colors[i3 + 2] = 0.88 - k * 0.58;
        } else if (u < 0.62) {
          const k = (u - 0.22) / 0.40;
          p.colors[i3] = 1.0 - k * 0.06;
          p.colors[i3 + 1] = 0.80 - k * 0.46;
          p.colors[i3 + 2] = 0.30 - k * 0.24;
        } else {
          const k = (u - 0.62) / 0.38;
          p.colors[i3] = 0.94 - k * 0.58;
          p.colors[i3 + 1] = 0.34 - k * 0.22;
          p.colors[i3 + 2] = 0.06;
        }
      }
      p.syncAttributes();
    }

    // 5. Integrate Smoke Pool
    {
      const p = smokePool;
      for (let i = 0; i < p.maxCount; i++) {
        if (!p.alive[i]) continue;
        p.age[i] += h;
        const u = p.age[i] / p.life[i];
        if (u >= 1.0) {
          p.alive[i] = 0;
          p.alphas[i] = 0;
          continue;
        }
        const i3 = i * 3;
        const isRCS = p.kind[i] === 3;
        const dragRate = isRCS ? 4.5 : 1.75;
        const kDrag = 1 - Math.exp(-dragRate * h);
        p.vel[i3] += (wx * 0.7 - p.vel[i3]) * kDrag;
        p.vel[i3 + 2] += (wz * 0.7 - p.vel[i3 + 2]) * kDrag;
        if (!isRCS) p.vel[i3 + 1] += (2.4 * sc - p.vel[i3 + 1] * 0.6) * h;

        p.positions[i3] += p.vel[i3] * h;
        p.positions[i3 + 1] = Math.max(padY + 0.1 * sc, p.positions[i3 + 1] + p.vel[i3 + 1] * h);
        p.positions[i3 + 2] += p.vel[i3 + 2] * h;

        p.sizes[i] = p.size0[i] + (p.size1[i] - p.size0[i]) * Math.pow(u, 0.7);
        const fadeIn = Math.min(1, u * 5.0);
        p.alphas[i] = p.alpha0[i] * fadeIn * Math.pow(1 - u, 1.5);
      }
      p.syncAttributes();
    }

    // 6. Integrate Sparks Pool
    {
      const p = sparkPool;
      for (let i = 0; i < p.maxCount; i++) {
        if (!p.alive[i]) continue;
        p.age[i] += h;
        const u = p.age[i] / p.life[i];
        if (u >= 1.0) {
          p.alive[i] = 0;
          p.alphas[i] = 0;
          continue;
        }
        const i3 = i * 3;
        p.vel[i3 + 1] -= gravityMag * h;
        p.positions[i3] += p.vel[i3] * h;
        p.positions[i3 + 1] += p.vel[i3 + 1] * h;
        p.positions[i3 + 2] += p.vel[i3 + 2] * h;

        if (p.positions[i3 + 1] <= padY + 0.05) {
          p.positions[i3 + 1] = padY + 0.05;
          p.vel[i3 + 1] = Math.abs(p.vel[i3 + 1]) * 0.42;
          p.vel[i3] *= 0.72;
          p.vel[i3 + 2] *= 0.72;
        }

        p.sizes[i] = p.size0[i] * (1 - u * 0.65);
        p.alphas[i] = p.alpha0[i] * (1 - u * u);
      }
      p.syncAttributes();
    }

    // 7. Ambient 3D Wind Streaks
    {
      const windSpeed = Math.hypot(wx, wy, wz);
      const boxR = scaleMode === 'v1' ? 11 : 34;
      const cx = rocketPos ? rocketPos.x : 0;
      const cy = rocketPos ? Math.max(boxR * 0.45, rocketPos.y) : boxR * 0.5;
      const cz = rocketPos ? rocketPos.z : 0;
      const targetAlpha = atm > 0.01 && windSpeed > 0.35 ? Math.min(0.26, windSpeed * 0.016 * (0.35 + 0.65 * atm)) : 0;

      for (let i = 0; i < WIND_COUNT; i++) {
        const i3 = i * 3;
        const shear = 0.55 + 0.45 * Math.min(1, Math.max(0, windPositions[i3 + 1] / 25));
        const swirl = Math.sin(timeS * 1.6 + i * 0.37) * 0.45;
        windPositions[i3] += (wx * shear + swirl) * h;
        windPositions[i3 + 1] += (wy * shear + Math.cos(timeS * 1.3 + i) * 0.18) * h;
        windPositions[i3 + 2] += (wz * shear - swirl) * h;

        if (windPositions[i3] > cx + boxR) windPositions[i3] -= boxR * 2;
        else if (windPositions[i3] < cx - boxR) windPositions[i3] += boxR * 2;
        if (windPositions[i3 + 2] > cz + boxR) windPositions[i3 + 2] -= boxR * 2;
        else if (windPositions[i3 + 2] < cz - boxR) windPositions[i3 + 2] += boxR * 2;
        if (windPositions[i3 + 1] > cy + boxR * 0.85 || windPositions[i3 + 1] < padY + 0.3) {
          windPositions[i3 + 1] = padY + 0.5 + Math.random() * boxR * 1.25;
        }

        windAlphas[i] = targetAlpha;
        if (currentPlanet === 'mars') {
          windColors[i3] = 0.88;
          windColors[i3 + 1] = 0.56;
          windColors[i3 + 2] = 0.38;
        } else {
          windColors[i3] = 0.84;
          windColors[i3 + 1] = 0.90;
          windColors[i3 + 2] = 0.96;
        }
      }
      wPosAttr.needsUpdate = true;
      wColAttr.needsUpdate = true;
      wAlphaAttr.needsUpdate = true;
    }
  }

  function update(dt, state = {}) {
    step({ dt, ...state });
  }

  return {
    group,
    setEnabled,
    setPlanet,
    setPadMode,
    setPropellantType,
    setScaleMode,
    setStreamlineMode,
    setViewportHeight,
    triggerExplosion,
    step,
    update,
    reset
  };
}

export const createParticleSystem = createParticleEngine;
