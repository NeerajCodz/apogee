import {
  BackSide,
  BoxGeometry,
  Color,
  CylinderGeometry,
  DirectionalLight,
  FogExp2,
  Group,
  HemisphereLight,
  Mesh,
  MeshStandardMaterial,
  PlaneGeometry,
  PointLight,
  RingGeometry,
  ShaderMaterial,
  SphereGeometry,
  Vector3
} from 'three';
import { createEnvironmentMap, createPadTextures, createTerrainTextures } from './textures.js';

export const PLANET_THEMES = {
  earth: {
    zenith: 0x12325a,
    horizon: 0x7aa4c9,
    ground: 0x3b4439,
    fogColor: 0x6f96ba,
    fogDensity: 0.00055,
    sunColor: 0xfff4e0,
    sunIntensity: 2.8,
    hemiSky: 0x89b7e8,
    hemiGround: 0x3f4338,
    hemiIntensity: 0.95,
    starAlpha: 0.05
  },
  mars: {
    zenith: 0x4b2b20,
    horizon: 0xd0895c,
    ground: 0x85492e,
    fogColor: 0xc27e54,
    fogDensity: 0.00085,
    sunColor: 0xffd7b0,
    sunIntensity: 2.35,
    hemiSky: 0xd6966c,
    hemiGround: 0x63331e,
    hemiIntensity: 0.85,
    starAlpha: 0.16
  },
  moon: {
    zenith: 0x020306,
    horizon: 0x080b12,
    ground: 0x4d4f54,
    fogColor: 0x04060a,
    fogDensity: 0.00004,
    sunColor: 0xffffff,
    sunIntensity: 3.1,
    hemiSky: 0x262d3a,
    hemiGround: 0x323438,
    hemiIntensity: 0.42,
    starAlpha: 1.0
  }
};

const SKY_VERTEX = `
varying vec3 vWorldDir;
void main() {
  vec4 wp = modelMatrix * vec4(position, 1.0);
  vWorldDir = normalize(position);
  gl_Position = projectionMatrix * viewMatrix * wp;
}
`;

const SKY_FRAGMENT = `
uniform vec3 uZenith;
uniform vec3 uHorizon;
uniform vec3 uGround;
uniform vec3 uSunDir;
uniform vec3 uSunColor;
uniform float uStarAlpha;
varying vec3 vWorldDir;

float hash(vec3 p) {
  p = fract(p * 0.3183099 + 0.1);
  p *= 17.0;
  return fract(p.x * p.y * p.z * (p.x + p.y + p.z));
}

void main() {
  vec3 dir = normalize(vWorldDir);
  float h = dir.y;
  vec3 col;
  if (h >= 0.0) {
    float t = pow(clamp(h, 0.0, 1.0), 0.48);
    col = mix(uHorizon, uZenith, t);
  } else {
    float t = pow(clamp(-h, 0.0, 1.0), 0.35);
    col = mix(uHorizon, uGround, t);
  }

  float sunDot = max(dot(dir, normalize(uSunDir)), 0.0);
  float mie = pow(sunDot, 12.0) * 0.38 + pow(sunDot, 160.0) * 0.9;
  float disk = smoothstep(0.9991, 0.9996, sunDot) * 2.2;
  col += uSunColor * (mie + disk);

  if (uStarAlpha > 0.01 && h > 0.02) {
    vec3 cell = floor(dir * 260.0);
    float s = hash(cell);
    if (s > 0.9965) {
      float twinkle = (s - 0.9965) / 0.0035;
      col += vec3(0.85, 0.92, 1.0) * twinkle * uStarAlpha * smoothstep(0.02, 0.28, h);
    }
  }

  gl_FragColor = vec4(col, 1.0);
}
`;

function createWindsock() {
  const root = new Group();
  root.name = 'windsock_assembly';

  const poleMat = new MeshStandardMaterial({ color: 0xcfd6dc, metalness: 0.65, roughness: 0.35 });
  const pole = new Mesh(new CylinderGeometry(0.06, 0.09, 6.2, 10), poleMat);
  pole.position.y = 3.1;
  pole.castShadow = true;
  root.add(pole);

  const vane = new Group();
  vane.position.y = 6.0;
  root.add(vane);

  const arm = new Mesh(new CylinderGeometry(0.03, 0.03, 0.5, 8), poleMat);
  arm.rotation.z = Math.PI / 2;
  arm.position.x = 0.25;
  vane.add(arm);

  const orangeMat = new MeshStandardMaterial({ color: 0xff5e1f, roughness: 0.72, metalness: 0.04, side: 2 });
  const whiteMat = new MeshStandardMaterial({ color: 0xf4f7fa, roughness: 0.72, metalness: 0.04, side: 2 });

  const segments = [];
  let prev = vane;
  for (let i = 0; i < 5; i++) {
    const segGroup = new Group();
    segGroup.position.x = i === 0 ? 0.45 : 0.42;
    const r0 = 0.28 - i * 0.038;
    const r1 = 0.24 - i * 0.036;
    const cone = new Mesh(
      new CylinderGeometry(r1, r0, 0.44, 14, 1, true),
      i % 2 === 0 ? orangeMat : whiteMat
    );
    cone.rotation.z = -Math.PI / 2;
    cone.position.x = 0.22;
    cone.castShadow = true;
    segGroup.add(cone);
    prev.add(segGroup);
    segments.push(segGroup);
    prev = segGroup;
  }

  return {
    root,
    update(windThreeVec, timeS) {
      const horizSpeed = Math.hypot(windThreeVec.x, windThreeVec.z);
      if (horizSpeed > 0.15) {
        vane.rotation.y = Math.atan2(-windThreeVec.z, windThreeVec.x);
      }
      const inflate = Math.min(1, horizSpeed / 12);
      const droopBase = -(1 - inflate) * 0.34;
      for (let i = 0; i < segments.length; i++) {
        const flutter = Math.sin(timeS * (5 + horizSpeed * 0.7) - i * 0.9) * (0.04 + inflate * 0.08);
        segments[i].rotation.z = droopBase + flutter * (0.4 + i * 0.18);
        segments[i].rotation.y = Math.cos(timeS * (4.2 + horizSpeed * 0.5) - i * 1.1) * inflate * 0.09;
      }
    }
  };
}

export function createEnvironment(scene) {
  const pad = new Group();
  pad.name = 'landing_complex';

  const sunDir = new Vector3(0.55, 0.62, 0.42).normalize();
  const skyMat = new ShaderMaterial({
    vertexShader: SKY_VERTEX,
    fragmentShader: SKY_FRAGMENT,
    side: BackSide,
    depthWrite: false,
    uniforms: {
      uZenith: { value: new Color(PLANET_THEMES.earth.zenith) },
      uHorizon: { value: new Color(PLANET_THEMES.earth.horizon) },
      uGround: { value: new Color(PLANET_THEMES.earth.ground) },
      uSunDir: { value: sunDir.clone() },
      uSunColor: { value: new Color(PLANET_THEMES.earth.sunColor) },
      uStarAlpha: { value: PLANET_THEMES.earth.starAlpha }
    }
  });
  const skyDome = new Mesh(new SphereGeometry(4500, 32, 20), skyMat);
  skyDome.name = 'sky_dome';
  skyDome.frustumCulled = false;
  scene.add(skyDome);

  const sunLight = new DirectionalLight(PLANET_THEMES.earth.sunColor, PLANET_THEMES.earth.sunIntensity);
  sunLight.position.copy(sunDir).multiplyScalar(120);
  sunLight.castShadow = true;
  sunLight.shadow.mapSize.set(2048, 2048);
  sunLight.shadow.camera.near = 10;
  sunLight.shadow.camera.far = 340;
  sunLight.shadow.camera.left = -48;
  sunLight.shadow.camera.right = 48;
  sunLight.shadow.camera.top = 64;
  sunLight.shadow.camera.bottom = -28;
  sunLight.shadow.bias = -0.0004;
  sunLight.shadow.normalBias = 0.03;
  scene.add(sunLight);
  scene.add(sunLight.target);

  const hemiLight = new HemisphereLight(
    PLANET_THEMES.earth.hemiSky,
    PLANET_THEMES.earth.hemiGround,
    PLANET_THEMES.earth.hemiIntensity
  );
  scene.add(hemiLight);

  const rimLight = new DirectionalLight(0x8bb9e8, 0.75);
  rimLight.position.set(-70, 42, -65);
  scene.add(rimLight);

  const exhaustLight = new PointLight(0xff9c4a, 0, 95, 1.6);
  exhaustLight.position.set(0, 2, 0);
  scene.add(exhaustLight);

  const padTex = createPadTextures('earth');
  const padMat = new MeshStandardMaterial({
    color: 0xffffff,
    map: padTex.map,
    bumpMap: padTex.bumpMap,
    bumpScale: 0.04,
    roughnessMap: padTex.roughnessMap,
    roughness: 0.88,
    metalness: 0.06
  });
  const padTop = new Mesh(new BoxGeometry(10, 0.05, 10), padMat);
  padTop.name = 'pad';
  padTop.position.set(0, -0.025, 0);
  padTop.receiveShadow = true;
  pad.add(padTop);

  const complexDetails = new Group();
  complexDetails.name = 'complex_details';
  pad.add(complexDetails);

  const apronMat = new MeshStandardMaterial({ color: 0x383e44, roughness: 0.92, metalness: 0.08 });
  const apron = new Mesh(new CylinderGeometry(16, 17.5, 0.24, 32), apronMat);
  apron.position.y = -0.152;
  apron.receiveShadow = true;
  complexDetails.add(apron);

  const ringMat = new MeshStandardMaterial({ color: 0xd99b26, roughness: 0.72, metalness: 0.05 });
  const safetyRing = new Mesh(new RingGeometry(14.8, 15.2, 64), ringMat);
  safetyRing.rotation.x = -Math.PI / 2;
  safetyRing.position.y = -0.028;
  safetyRing.receiveShadow = true;
  complexDetails.add(safetyRing);

  const grateMat = new MeshStandardMaterial({ color: 0x202428, metalness: 0.72, roughness: 0.45 });
  for (const side of [-1, 1]) {
    const channel = new Mesh(new BoxGeometry(3.6, 0.08, 1.4), grateMat);
    channel.position.set(0, -0.032, side * 12.2);
    channel.receiveShadow = true;
    complexDetails.add(channel);
  }

  const mastMat = new MeshStandardMaterial({ color: 0x8b959e, metalness: 0.75, roughness: 0.38 });
  const beaconMat = new MeshStandardMaterial({
    color: 0xffaa33,
    emissive: 0xff7711,
    emissiveIntensity: 2.0,
    roughness: 0.25
  });
  for (const [bx, bz] of [[13.5, 13.5], [-13.5, 13.5], [13.5, -13.5], [-13.5, -13.5]]) {
    const mast = new Mesh(new CylinderGeometry(0.11, 0.16, 4.8, 10), mastMat);
    mast.position.set(bx, 2.38, bz);
    mast.castShadow = true;
    complexDetails.add(mast);

    const head = new Mesh(new BoxGeometry(0.55, 0.25, 0.35), grateMat);
    head.position.set(bx, 4.8, bz);
    head.lookAt(0, 1.5, 0);
    complexDetails.add(head);

    const bulb = new Mesh(new SphereGeometry(0.16, 12, 8), beaconMat);
    bulb.position.set(bx, 5.02, bz);
    complexDetails.add(bulb);

    const base = new Mesh(new CylinderGeometry(0.45, 0.55, 0.45, 8), apronMat);
    base.position.set(bx, 0.2, bz);
    base.castShadow = true;
    base.receiveShadow = true;
    complexDetails.add(base);
  }

  const windsock = createWindsock();
  windsock.root.position.set(14.5, -0.02, -6.5);
  complexDetails.add(windsock.root);

  const terrainTex = createTerrainTextures('earth');
  const terrainMat = new MeshStandardMaterial({
    color: 0xffffff,
    map: terrainTex.map,
    bumpMap: terrainTex.bumpMap,
    bumpScale: 0.28,
    roughness: 0.96,
    metalness: 0.02
  });
  const terrain = new Mesh(new PlaneGeometry(2600, 2600), terrainMat);
  terrain.rotation.x = -Math.PI / 2;
  terrain.position.y = -0.28;
  terrain.receiveShadow = true;
  complexDetails.add(terrain);

  const ridgeMat = new MeshStandardMaterial({ color: 0x3b4852, roughness: 0.95, metalness: 0.02 });
  const ridgeGroup = new Group();
  for (let i = 0; i < 36; i++) {
    const a = (i / 36) * Math.PI * 2;
    const dist = 850 + ((i * 137) % 260);
    const height = 45 + ((i * 97) % 95);
    const width = 120 + ((i * 53) % 110);
    const peak = new Mesh(new CylinderGeometry(width * 0.12, width, height, 6), ridgeMat);
    peak.position.set(Math.cos(a) * dist, height * 0.45 - 2, Math.sin(a) * dist);
    peak.rotation.y = i * 0.7;
    ridgeGroup.add(peak);
  }
  complexDetails.add(ridgeGroup);

  scene.fog = new FogExp2(PLANET_THEMES.earth.fogColor, PLANET_THEMES.earth.fogDensity);
  scene.add(pad);

  let currentPlanet = 'earth';
  let envMapRef = null;
  let rendererRef = null;

  function attachPMREM(renderer) {
    rendererRef = renderer;
    if (renderer && typeof renderer.getContext === 'function') {
      if (envMapRef) envMapRef.dispose();
      envMapRef = createEnvironmentMap(renderer, currentPlanet);
      scene.environment = envMapRef;
    } else {
      skyDome.visible = false;
    }
  }

  function setPlanet(planet = 'earth') {
    const key = PLANET_THEMES[planet] ? planet : 'earth';
    currentPlanet = key;
    const theme = PLANET_THEMES[key];

    skyMat.uniforms.uZenith.value.setHex(theme.zenith);
    skyMat.uniforms.uHorizon.value.setHex(theme.horizon);
    skyMat.uniforms.uGround.value.setHex(theme.ground);
    skyMat.uniforms.uSunColor.value.setHex(theme.sunColor);
    skyMat.uniforms.uStarAlpha.value = theme.starAlpha;

    sunLight.color.setHex(theme.sunColor);
    sunLight.intensity = theme.sunIntensity;
    hemiLight.color.setHex(theme.hemiSky);
    hemiLight.groundColor.setHex(theme.hemiGround);
    hemiLight.intensity = theme.hemiIntensity;

    scene.fog = new FogExp2(theme.fogColor, theme.fogDensity);

    const pTex = createPadTextures(key);
    padMat.map = pTex.map;
    padMat.bumpMap = pTex.bumpMap;
    padMat.roughnessMap = pTex.roughnessMap;
    padMat.needsUpdate = true;

    const tTex = createTerrainTextures(key);
    terrainMat.map = tTex.map;
    terrainMat.bumpMap = tTex.bumpMap;
    terrainMat.needsUpdate = true;

    ridgeMat.color.setHex(key === 'mars' ? 0x7b452d : key === 'moon' ? 0x3b3d42 : 0x3b4852);

    if (rendererRef && typeof rendererRef.getContext === 'function') {
      if (envMapRef) envMapRef.dispose();
      envMapRef = createEnvironmentMap(rendererRef, key);
      scene.environment = envMapRef;
    }
  }

  function setScaleMode(mode = 'v2') {
    const s = mode === 'v1' ? 0.45 : 1.0;
    windsock.root.scale.setScalar(s);
    windsock.root.position.set(mode === 'v1' ? 6.2 : 14.5, -0.02, mode === 'v1' ? -3.2 : -6.5);
  }

  function update({ windThree = new Vector3(), timeS = 0, exhaustPos = null, throttle = 0, rocketPos = null } = {}) {
    windsock.update(windThree, timeS);
    beaconMat.emissiveIntensity = 1.4 + 0.9 * Math.sin(timeS * 3.1);

    if (rocketPos) {
      const ty = Math.min(rocketPos.y * 0.5, 40);
      sunLight.target.position.set(rocketPos.x * 0.5, ty, rocketPos.z * 0.5);
      sunLight.position.copy(sunLight.target.position).addScaledVector(sunDir, 120);
      sunLight.target.updateMatrixWorld();
    }

    if (exhaustPos && throttle > 0.02) {
      const flicker = 0.88 + 0.24 * Math.sin(timeS * 67.3) * Math.cos(timeS * 41.7);
      exhaustLight.position.copy(exhaustPos);
      exhaustLight.position.y = Math.max(0.4, exhaustLight.position.y - 0.8);
      exhaustLight.intensity = throttle * 260 * flicker;
    } else {
      exhaustLight.intensity = 0;
    }
  }

  return {
    pad,
    skyDome,
    sunLight,
    exhaustLight,
    attachPMREM,
    setPlanet,
    setScaleMode,
    update,
    getPlanet: () => currentPlanet
  };
}

export const createLandingComplex = createEnvironment;
