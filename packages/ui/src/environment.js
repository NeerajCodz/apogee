import {
  AdditiveBlending,
  BackSide,
  BoxGeometry,
  Color,
  ConeGeometry,
  CylinderGeometry,
  DirectionalLight,
  FogExp2,
  Group,
  HemisphereLight,
  Mesh,
  MeshBasicMaterial,
  MeshStandardMaterial,
  PlaneGeometry,
  PointLight,
  Quaternion,
  RingGeometry,
  ShaderMaterial,
  SphereGeometry,
  SpotLight,
  Vector3
} from 'three';
import {
  createDroneshipDeckTextures,
  createEarthGlobeTexture,
  createEnvironmentMap,
  createPadTextures,
  createTerrainTextures
} from './textures.js';
import {
  createFloodlightConeMaterial,
  createGerstnerOceanMaterial
} from './shaders.js';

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
    rimColor: 0x8bb9e8,
    rimIntensity: 0.75,
    starAlpha: 0.05
  },
  mars: {
    zenith: 0x4b2b20,
    horizon: 0xd0895c,
    ground: 0x85492e,
    fogColor: 0xc27e54,
    fogDensity: 0.00085,
    sunColor: 0xffd7b0,
    sunIntensity: 2.45,
    hemiSky: 0xd6966c,
    hemiGround: 0x63331e,
    hemiIntensity: 0.85,
    rimColor: 0xe39e74,
    rimIntensity: 0.65,
    starAlpha: 0.16
  },
  moon: {
    zenith: 0x010205,
    horizon: 0x04060b,
    ground: 0x52545a,
    fogColor: 0x020306,
    fogDensity: 0.0,
    sunColor: 0xffffff,
    sunIntensity: 3.35,
    hemiSky: 0x1e2532,
    hemiGround: 0x2e3036,
    hemiIntensity: 0.32,
    rimColor: 0x6a90c4,
    rimIntensity: 0.45,
    starAlpha: 1.0
  }
};

export const TIME_OF_DAY_PRESETS = {
  day: {
    id: 'day',
    label: 'Daylight',
    sunDir: [0.55, 0.62, 0.42]
  },
  golden: {
    id: 'golden',
    label: 'Golden Hour',
    sunDir: [0.88, 0.14, 0.45]
  },
  night: {
    id: 'night',
    label: 'Night Floodlights',
    sunDir: [-0.45, 0.58, -0.52]
  }
};

const SKY_VERTEX = /* glsl */ `
varying vec3 vWorldDir;
void main() {
  vec4 wp = modelMatrix * vec4(position, 1.0);
  vWorldDir = normalize(position);
  gl_Position = projectionMatrix * viewMatrix * wp;
}
`;

const SKY_FRAGMENT = /* glsl */ `
uniform vec3 uZenith;
uniform vec3 uHorizon;
uniform vec3 uGround;
uniform vec3 uSunDir;
uniform vec3 uSunColor;
uniform float uStarAlpha;
uniform float uSunsetGlow;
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

  vec3 sDir = normalize(uSunDir);
  float sunDot = max(dot(dir, sDir), 0.0);
  float mie = pow(sunDot, 12.0) * (0.38 + uSunsetGlow * 0.55) + pow(sunDot, 160.0) * 0.92;
  float disk = smoothstep(0.9990, 0.9996, sunDot) * 2.4;
  col += uSunColor * (mie + disk);

  // Warm sunset horizon band during golden hour
  if (uSunsetGlow > 0.01 && h > -0.05) {
    float band = exp(-abs(h) * 8.5) * pow(max(0.0, dot(normalize(vec3(dir.x, 0.0, dir.z)), normalize(vec3(sDir.x, 0.0, sDir.z)))), 2.0);
    col += vec3(1.0, 0.38, 0.10) * band * uSunsetGlow * 0.72;
  }

  if (uStarAlpha > 0.01 && h > 0.015) {
    vec3 cell = floor(dir * 270.0);
    float s = hash(cell);
    if (s > 0.9958) {
      float twinkle = (s - 0.9958) / 0.0042;
      vec3 starTint = mix(vec3(0.82, 0.90, 1.0), vec3(1.0, 0.92, 0.78), fract(s * 91.7));
      col += starTint * (0.45 + 0.85 * twinkle) * uStarAlpha * smoothstep(0.015, 0.24, h);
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

function createDroneshipBarge() {
  const group = new Group();
  group.name = 'asds_droneship';
  group.visible = false;

  const deckTex = createDroneshipDeckTextures();
  const deckMat = new MeshStandardMaterial({
    color: 0xffffff,
    map: deckTex.map,
    bumpMap: deckTex.bumpMap,
    bumpScale: 0.035,
    roughnessMap: deckTex.roughnessMap,
    roughness: 0.74,
    metalness: 0.36
  });

  const hullDarkMat = new MeshStandardMaterial({ color: 0x1a2028, metalness: 0.45, roughness: 0.58 });
  const redWaterlineMat = new MeshStandardMaterial({ color: 0x7b2520, metalness: 0.22, roughness: 0.68 });
  const yellowRailMat = new MeshStandardMaterial({ color: 0xe6a820, metalness: 0.28, roughness: 0.45 });
  const steelMat = new MeshStandardMaterial({ color: 0x626e7a, metalness: 0.72, roughness: 0.38 });
  const containerMat = new MeshStandardMaterial({ color: 0x2c3844, metalness: 0.38, roughness: 0.52 });

  const W = 36;
  const D = 22;

  // Main flight deck surface flush at y = 0.0
  const deckMesh = new Mesh(new BoxGeometry(W, 0.26, D), deckMat);
  deckMesh.name = 'asds_deck';
  deckMesh.position.y = -0.13;
  deckMesh.receiveShadow = true;
  group.add(deckMesh);

  // Naval steel barge freeboard hull
  const upperHull = new Mesh(new BoxGeometry(W + 0.6, 1.85, D + 0.6), hullDarkMat);
  upperHull.position.y = -1.18;
  upperHull.castShadow = true;
  upperHull.receiveShadow = true;
  group.add(upperHull);

  // Anti-fouling red waterline boot-topping
  const lowerHull = new Mesh(new BoxGeometry(W + 0.3, 1.4, D + 0.3), redWaterlineMat);
  lowerHull.position.y = -2.75;
  group.add(lowerHull);

  // Perimeter rubber/yellow bumper trim
  for (const sz of [-1, 1]) {
    const railLong = new Mesh(new BoxGeometry(W + 0.8, 0.22, 0.22), yellowRailMat);
    railLong.position.set(0, 0.04, sz * (D * 0.5 + 0.22));
    group.add(railLong);
  }
  for (const sx of [-1, 1]) {
    const railSide = new Mesh(new BoxGeometry(0.22, 0.22, D + 0.8), yellowRailMat);
    railSide.position.set(sx * (W * 0.5 + 0.22), 0.04, 0);
    group.add(railSide);
  }

  // Safety hazard stanchion railings along bow/stern edges
  for (const sx of [-1, 1]) {
    const xPos = sx * (W * 0.5 - 0.35);
    const topBar = new Mesh(new BoxGeometry(0.08, 0.08, D - 2.4), yellowRailMat);
    topBar.position.set(xPos, 0.95, 0);
    group.add(topBar);
    const midBar = new Mesh(new BoxGeometry(0.07, 0.07, D - 2.4), yellowRailMat);
    midBar.position.set(xPos, 0.52, 0);
    group.add(midBar);
    for (let z = -D * 0.5 + 1.4; z <= D * 0.5 - 1.4; z += 3.2) {
      const post = new Mesh(new CylinderGeometry(0.04, 0.04, 0.98, 6), yellowRailMat);
      post.position.set(xPos, 0.49, z);
      group.add(post);
    }
  }

  // Blast-shielded equipment containers & power generator housings on fore/aft decks
  for (const [cx, cz, sx, sy, sz] of [
    [-W * 0.5 + 2.4, -D * 0.5 + 2.5, 3.2, 2.2, 2.4],
    [-W * 0.5 + 2.4, D * 0.5 - 2.5, 3.2, 2.0, 2.4],
    [W * 0.5 - 2.5, -D * 0.5 + 2.6, 3.4, 2.4, 2.8]
  ]) {
    const shelter = new Mesh(new BoxGeometry(sx, sy, sz), containerMat);
    shelter.position.set(cx, sy * 0.5, cz);
    shelter.castShadow = true;
    shelter.receiveShadow = true;
    group.add(shelter);
    // Sloped blast deflector wall facing deck center
    const wall = new Mesh(new BoxGeometry(0.18, sy * 1.15, sz + 0.4), steelMat);
    wall.position.set(cx + (cx < 0 ? sx * 0.55 : -sx * 0.55), sy * 0.52, cz);
    wall.rotation.z = cx < 0 ? -0.18 : 0.18;
    group.add(wall);
  }

  // 4 Corner Azimuth Station-Keeping Thruster Pods
  const thrusterGlowMat = new MeshStandardMaterial({
    color: 0x38d8ff,
    emissive: 0x22b8ff,
    emissiveIntensity: 1.8,
    roughness: 0.25
  });
  const strobeMats = [];

  const corners = [
    [-W * 0.5 - 0.55, -D * 0.5 - 0.55, 0xff3b2f],
    [-W * 0.5 - 0.55, D * 0.5 + 0.55, 0x38e0a8],
    [W * 0.5 + 0.55, -D * 0.5 - 0.55, 0xffaa22],
    [W * 0.5 + 0.55, D * 0.5 + 0.55, 0xffaa22]
  ];
  for (const [tx, tz, strobeCol] of corners) {
    const pod = new Group();
    pod.position.set(tx, -0.4, tz);

    const housing = new Mesh(new CylinderGeometry(1.15, 1.28, 2.6, 14), hullDarkMat);
    housing.position.y = -0.35;
    housing.castShadow = true;
    pod.add(housing);

    const collar = new Mesh(new CylinderGeometry(1.22, 1.22, 0.32, 14), yellowRailMat);
    collar.position.y = 0.85;
    pod.add(collar);

    const statusRing = new Mesh(new CylinderGeometry(0.95, 0.95, 0.18, 12), thrusterGlowMat);
    statusRing.position.y = 1.08;
    pod.add(statusRing);

    // Corner strobe mast
    const smast = new Mesh(new CylinderGeometry(0.06, 0.08, 2.2, 8), steelMat);
    smast.position.y = 2.05;
    pod.add(smast);

    const strobeMat = new MeshStandardMaterial({
      color: strobeCol,
      emissive: strobeCol,
      emissiveIntensity: 2.8,
      roughness: 0.2
    });
    const bulb = new Mesh(new SphereGeometry(0.22, 10, 8), strobeMat);
    bulb.position.y = 3.22;
    pod.add(bulb);
    strobeMats.push(strobeMat);

    group.add(pod);
  }

  // Starboard Communications & Telemetry Radar Mast
  const radarTower = new Group();
  radarTower.position.set(W * 0.5 - 2.4, 0, D * 0.5 - 2.5);
  const mastPole = new Mesh(new CylinderGeometry(0.14, 0.24, 6.2, 10), steelMat);
  mastPole.position.y = 3.1;
  mastPole.castShadow = true;
  radarTower.add(mastPole);

  const crossArm = new Mesh(new BoxGeometry(1.6, 0.14, 0.14), steelMat);
  crossArm.position.y = 5.4;
  radarTower.add(crossArm);

  const radarPivot = new Group();
  radarPivot.position.y = 6.35;
  const radarBar = new Mesh(new BoxGeometry(2.1, 0.26, 0.34), new MeshStandardMaterial({ color: 0xe6ecf2, roughness: 0.35, metalness: 0.3 }));
  radarPivot.add(radarBar);
  radarTower.add(radarPivot);

  const dish = new Mesh(new SphereGeometry(0.55, 16, 12), new MeshStandardMaterial({ color: 0xf2f6fa, roughness: 0.28, metalness: 0.15 }));
  dish.position.set(-0.7, 5.1, 0.5);
  radarTower.add(dish);

  group.add(radarTower);

  return {
    group,
    radarPivot,
    strobeMats,
    update(timeS) {
      radarPivot.rotation.y = timeS * 2.1;
      for (let i = 0; i < strobeMats.length; i++) {
        const pulse = Math.sin(timeS * 5.4 + i * 1.57);
        strobeMats[i].emissiveIntensity = pulse > 0.55 ? 4.2 : 0.45;
      }
    }
  };
}

function createLunarEarthInSky() {
  const earthGroup = new Group();
  earthGroup.name = 'lunar_earth_globe';
  earthGroup.visible = false;

  const tex = createEarthGlobeTexture();
  const earthMat = new MeshStandardMaterial({
    color: 0xffffff,
    map: tex,
    emissive: new Color(0x1b4c88),
    emissiveMap: tex,
    emissiveIntensity: 0.65,
    roughness: 0.68,
    metalness: 0.04
  });
  const globe = new Mesh(new SphereGeometry(135, 36, 24), earthMat);
  earthGroup.add(globe);

  // Subtle atmospheric blue limb halo
  const haloMat = new MeshBasicMaterial({
    color: 0x5ab8ff,
    transparent: true,
    opacity: 0.24,
    blending: AdditiveBlending,
    side: BackSide,
    depthWrite: false
  });
  const halo = new Mesh(new SphereGeometry(148, 32, 20), haloMat);
  earthGroup.add(halo);

  earthGroup.position.set(-820, 960, -1450);
  earthGroup.rotation.z = 0.35;
  return { group: earthGroup, globe };
}

export function createEnvironment(scene) {
  const pad = new Group();
  pad.name = 'landing_complex';

  const sunDir = new Vector3(...TIME_OF_DAY_PRESETS.day.sunDir).normalize();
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
      uStarAlpha: { value: PLANET_THEMES.earth.starAlpha },
      uSunsetGlow: { value: 0.0 }
    }
  });
  const skyDome = new Mesh(new SphereGeometry(4500, 32, 20), skyMat);
  skyDome.name = 'sky_dome';
  skyDome.frustumCulled = false;
  scene.add(skyDome);

  // Glowing blue Earth hanging in the lunar sky
  const lunarEarth = createLunarEarthInSky();
  scene.add(lunarEarth.group);

  const sunLight = new DirectionalLight(PLANET_THEMES.earth.sunColor, PLANET_THEMES.earth.sunIntensity);
  sunLight.position.copy(sunDir).multiplyScalar(120);
  sunLight.castShadow = true;
  sunLight.shadow.mapSize.set(2048, 2048);
  sunLight.shadow.camera.near = 10;
  sunLight.shadow.camera.far = 360;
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

  const exhaustLight = new PointLight(0xff9c4a, 0, 105, 1.5);
  exhaustLight.position.set(0, 2, 0);
  scene.add(exhaustLight);

  // Fixed concrete pad top — exact BoxGeometry(10, 0.05, 10) at y = -0.025 for v1 replay tests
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

  // Land complex details (hidden when in droneship mode)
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

  // Night stadium floodlights + volumetric light cones
  const floodlightGroup = new Group();
  floodlightGroup.name = 'night_floodlights';
  floodlightGroup.visible = false;
  pad.add(floodlightGroup);

  const floodConeMat = createFloodlightConeMaterial(0xffe9c8, 0.20);
  const floodLights = [];
  const mastCorners = [[13.5, 13.5], [-13.5, 13.5], [13.5, -13.5], [-13.5, -13.5]];

  for (const [bx, bz] of mastCorners) {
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

    // Night spotlight aimed at pad center / booster lower fuselage
    const spot = new SpotLight(0xfff0d6, 120, 95, Math.PI * 0.28, 0.55, 1.25);
    spot.position.set(bx, 5.1, bz);
    spot.target.position.set(0, 4.5, 0);
    floodlightGroup.add(spot);
    floodlightGroup.add(spot.target);
    floodLights.push(spot);

    // Volumetric cone beam from mast lamp head toward pad
    const beamLen = 21.0;
    const coneGeo = new ConeGeometry(6.8, beamLen, 20, 1, true);
    // Tip at origin (y=0), expanding downward along -Y
    coneGeo.translate(0, -beamLen * 0.5, 0);
    const beam = new Mesh(coneGeo, floodConeMat);
    beam.position.set(bx, 4.85, bz);
    const toPad = new Vector3(-bx, -2.6, -bz).normalize();
    beam.quaternion.setFromUnitVectors(new Vector3(0, -1, 0), toPad);
    beam.renderOrder = 6;
    floodlightGroup.add(beam);
  }

  const windsock = createWindsock();
  windsock.root.position.set(14.5, -0.02, -6.5);
  complexDetails.add(windsock.root);

  const terrainTex = createTerrainTextures('earth');
  const terrainMat = new MeshStandardMaterial({
    color: 0xffffff,
    map: terrainTex.map,
    bumpMap: terrainTex.bumpMap,
    bumpScale: 0.34,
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

  // Offshore Drone Ship (ASDS-01) mounted inside `pad` so pad heave/pitch/roll moves the barge!
  const droneship = createDroneshipBarge();
  pad.add(droneship.group);

  // Animated Gerstner Wave Ocean in world space (stays horizontal while barge heaves/pitches!)
  const oceanMat = createGerstnerOceanMaterial({
    sunDir,
    sunColor: PLANET_THEMES.earth.sunColor,
    skyZenith: PLANET_THEMES.earth.zenith,
    skyHorizon: PLANET_THEMES.earth.horizon,
    fogColor: PLANET_THEMES.earth.fogColor,
    fogDensity: PLANET_THEMES.earth.fogDensity
  });
  const oceanGeo = new PlaneGeometry(2400, 2400, 144, 144);
  oceanGeo.rotateX(-Math.PI / 2);
  const oceanMesh = new Mesh(oceanGeo, oceanMat);
  oceanMesh.name = 'gerstner_ocean';
  oceanMesh.position.y = -1.65;
  oceanMesh.visible = false;
  oceanMesh.receiveShadow = true;
  scene.add(oceanMesh);

  scene.fog = new FogExp2(PLANET_THEMES.earth.fogColor, PLANET_THEMES.earth.fogDensity);
  scene.add(pad);

  let currentPlanet = 'earth';
  let currentPadMode = 'fixed';
  let currentTimeOfDay = 'day';
  let isWebGL = true;
  let envMapRef = null;
  let rendererRef = null;

  function applyAtmosphereAndLighting() {
    const theme = PLANET_THEMES[currentPlanet] ?? PLANET_THEMES.earth;
    const tod = TIME_OF_DAY_PRESETS[currentTimeOfDay] ?? TIME_OF_DAY_PRESETS.day;
    const isNight = currentTimeOfDay === 'night';
    const isGolden = currentTimeOfDay === 'golden' && currentPlanet !== 'moon';

    sunDir.set(...tod.sunDir).normalize();
    if (currentPlanet === 'moon') {
      // Crisp oblique lunar sunlight for dramatic crater & rocket shadows
      sunDir.set(0.72, 0.36, 0.58).normalize();
    }

    let zenith = theme.zenith;
    let horizon = theme.horizon;
    let ground = theme.ground;
    let fogColor = theme.fogColor;
    let fogDensity = theme.fogDensity;
    let sunColor = theme.sunColor;
    let sunIntensity = theme.sunIntensity;
    let hemiSky = theme.hemiSky;
    let hemiGround = theme.hemiGround;
    let hemiIntensity = theme.hemiIntensity;
    let rimColor = theme.rimColor;
    let rimIntensity = theme.rimIntensity;
    let starAlpha = theme.starAlpha;
    let sunsetGlow = 0.0;

    if (isGolden) {
      zenith = currentPlanet === 'mars' ? 0x2b1514 : 0x18274a;
      horizon = currentPlanet === 'mars' ? 0xe07846 : 0xf08c4b;
      ground = currentPlanet === 'mars' ? 0x5c2b1a : 0x2c2924;
      fogColor = currentPlanet === 'mars' ? 0xc46b42 : 0xc87d52;
      fogDensity = currentPlanet === 'mars' ? 0.0009 : 0.00068;
      sunColor = 0xffa652;
      sunIntensity = 3.1;
      hemiSky = 0xffaa68;
      hemiGround = 0x3b2820;
      hemiIntensity = 0.85;
      rimColor = 0xff8d42;
      rimIntensity = 1.35;
      starAlpha = 0.22;
      sunsetGlow = 1.0;
    } else if (isNight) {
      zenith = 0x02050d;
      horizon = currentPlanet === 'moon' ? 0x03050a : 0x0a1628;
      ground = 0x090f18;
      fogColor = 0x08111e;
      fogDensity = currentPlanet === 'moon' ? 0.0 : 0.00065;
      sunColor = 0x8eb4e6;
      sunIntensity = currentPlanet === 'moon' ? 0.9 : 0.52;
      hemiSky = 0x1c304c;
      hemiGround = 0x121822;
      hemiIntensity = 0.42;
      rimColor = 0x5288cc;
      rimIntensity = 0.72;
      starAlpha = 0.95;
      sunsetGlow = 0.0;
    }

    skyMat.uniforms.uZenith.value.setHex(zenith);
    skyMat.uniforms.uHorizon.value.setHex(horizon);
    skyMat.uniforms.uGround.value.setHex(ground);
    skyMat.uniforms.uSunDir.value.copy(sunDir);
    skyMat.uniforms.uSunColor.value.setHex(sunColor);
    skyMat.uniforms.uStarAlpha.value = starAlpha;
    skyMat.uniforms.uSunsetGlow.value = sunsetGlow;

    sunLight.color.setHex(sunColor);
    sunLight.intensity = sunIntensity;
    sunLight.position.copy(sunDir).multiplyScalar(120);

    hemiLight.color.setHex(hemiSky);
    hemiLight.groundColor.setHex(hemiGround);
    hemiLight.intensity = hemiIntensity;

    rimLight.color.setHex(rimColor);
    rimLight.intensity = rimIntensity;

    scene.fog = fogDensity > 0 ? new FogExp2(fogColor, fogDensity) : null;

    // Lunar glowing blue Earth in sky
    lunarEarth.group.visible = currentPlanet === 'moon';

    // Night stadium floodlights
    floodlightGroup.visible = isNight;
    floodConeMat.uniforms.uOpacity.value = isNight ? (currentPadMode === 'droneship' ? 0.14 : 0.22) : 0.0;
    for (const spot of floodLights) {
      spot.intensity = isNight ? 135 : 0;
    }

    // Sync Gerstner Ocean lighting & sky reflections
    oceanMat.uniforms.uSunDir.value.copy(sunDir);
    oceanMat.uniforms.uSunColor.value.setHex(sunColor);
    oceanMat.uniforms.uSkyZenith.value.setHex(zenith);
    oceanMat.uniforms.uSkyHorizon.value.setHex(horizon);
    oceanMat.uniforms.uFogColor.value.setHex(fogColor);
    oceanMat.uniforms.uFogDensity.value = fogDensity;
    if (isNight) {
      oceanMat.uniforms.uDeepColor.value.setHex(0x020914);
      oceanMat.uniforms.uShallowColor.value.setHex(0x062034);
    } else if (isGolden) {
      oceanMat.uniforms.uDeepColor.value.setHex(0x06182c);
      oceanMat.uniforms.uShallowColor.value.setHex(0x144558);
    } else {
      oceanMat.uniforms.uDeepColor.value.setHex(0x051829);
      oceanMat.uniforms.uShallowColor.value.setHex(0x0f495e);
    }

    // Update pad/terrain textures for planet
    const pTex = createPadTextures(currentPlanet);
    padMat.map = pTex.map;
    padMat.bumpMap = pTex.bumpMap;
    padMat.roughnessMap = pTex.roughnessMap;
    padMat.needsUpdate = true;

    const tTex = createTerrainTextures(currentPlanet);
    terrainMat.map = tTex.map;
    terrainMat.bumpMap = tTex.bumpMap;
    terrainMat.needsUpdate = true;

    ridgeMat.color.setHex(
      currentPlanet === 'mars' ? 0x7b452d
        : currentPlanet === 'moon' ? 0x43464d
          : isNight ? 0x101822
            : 0x3b4852
    );

    // Fixed pad vs Offshore Drone Ship visibility
    const isDroneship = currentPadMode === 'droneship';
    padTop.visible = !isDroneship;
    complexDetails.visible = !isDroneship;
    droneship.group.visible = isDroneship;
    oceanMesh.visible = isDroneship && isWebGL;

    if (rendererRef && typeof rendererRef.getContext === 'function') {
      if (envMapRef) envMapRef.dispose();
      envMapRef = createEnvironmentMap(rendererRef, currentPlanet, currentTimeOfDay);
      scene.environment = envMapRef;
    }
  }

  function attachPMREM(renderer) {
    rendererRef = renderer;
    isWebGL = Boolean(renderer && typeof renderer.getContext === 'function');
    if (isWebGL) {
      if (envMapRef) envMapRef.dispose();
      envMapRef = createEnvironmentMap(renderer, currentPlanet, currentTimeOfDay);
      scene.environment = envMapRef;
      skyDome.visible = true;
      oceanMesh.visible = currentPadMode === 'droneship';
    } else {
      skyDome.visible = false;
      oceanMesh.visible = false;
    }
  }

  function setPlanet(planet = 'earth') {
    currentPlanet = PLANET_THEMES[planet] ? planet : 'earth';
    applyAtmosphereAndLighting();
  }

  function setPadMode(padMode = 'fixed') {
    currentPadMode = padMode === 'droneship' ? 'droneship' : 'fixed';
    if (currentPadMode === 'fixed') {
      pad.position.set(0, 0, 0);
      pad.quaternion.identity();
    }
    applyAtmosphereAndLighting();
  }

  function setTimeOfDay(timeOfDay = 'day') {
    currentTimeOfDay = TIME_OF_DAY_PRESETS[timeOfDay] ? timeOfDay : 'day';
    applyAtmosphereAndLighting();
  }

  function setEnvironmentMode({ planet, padMode, timeOfDay } = {}) {
    if (planet && PLANET_THEMES[planet]) currentPlanet = planet;
    if (padMode === 'fixed' || padMode === 'droneship') currentPadMode = padMode;
    if (timeOfDay && TIME_OF_DAY_PRESETS[timeOfDay]) currentTimeOfDay = timeOfDay;
    if (currentPadMode === 'fixed') {
      pad.position.set(0, 0, 0);
      pad.quaternion.identity();
    }
    applyAtmosphereAndLighting();
  }

  const _tmpQuat = new Quaternion();

  function setPadPose(padPose) {
    if (!padPose) return;
    if (padPose.position && padPose.rotation) {
      pad.position.copy(padPose.position);
      pad.quaternion.copy(padPose.rotation);
    } else if (Array.isArray(padPose.position_m) && Array.isArray(padPose.orientation_wxyz)) {
      const [x, y, z] = padPose.position_m;
      const [w, i, j, k] = padPose.orientation_wxyz;
      pad.position.set(x, z, -y);
      pad.quaternion.set(i, k, -j, w).normalize();
    } else if (
      Number.isFinite(padPose.heave_m) ||
      Number.isFinite(padPose.pitch_rad) ||
      Number.isFinite(padPose.roll_rad)
    ) {
      pad.position.set(padPose.x_m || 0, padPose.heave_m || 0, -(padPose.y_m || 0));
      pad.rotation.set(padPose.pitch_rad || 0, padPose.yaw_rad || 0, padPose.roll_rad || 0);
    }
    oceanMat.uniforms.uPadPos.value.copy(pad.position);
  }

  function setScaleMode(mode = 'v2') {
    const s = mode === 'v1' ? 0.45 : 1.0;
    windsock.root.scale.setScalar(s);
    windsock.root.position.set(mode === 'v1' ? 6.2 : 14.5, -0.02, mode === 'v1' ? -3.2 : -6.5);
  }

  function update({
    windThree = new Vector3(),
    timeS = 0,
    exhaustPos = null,
    throttle = 0,
    rocketPos = null,
    padPose = null
  } = {}) {
    windsock.update(windThree, timeS);
    const nightBoost = currentTimeOfDay === 'night' ? 1.8 : 1.0;
    beaconMat.emissiveIntensity = (1.5 + 1.0 * Math.sin(timeS * 3.1)) * nightBoost;

    if (padPose) {
      setPadPose(padPose);
    } else if (currentPadMode === 'droneship') {
      // Gentle default ocean swell motion when no explicit padPose is supplied
      const heave = Math.sin(timeS * 0.95) * 0.42 + Math.cos(timeS * 1.45) * 0.18;
      const pitch = Math.sin(timeS * 0.78 + 0.4) * 0.032;
      const roll = Math.cos(timeS * 0.64) * 0.042;
      pad.position.set(0, heave, 0);
      _tmpQuat.setFromAxisAngle(new Vector3(1, 0, 0), pitch)
        .multiply(new Quaternion().setFromAxisAngle(new Vector3(0, 0, 1), roll));
      pad.quaternion.copy(_tmpQuat);
      oceanMat.uniforms.uPadPos.value.copy(pad.position);
    }

    if (currentPadMode === 'droneship') {
      oceanMat.uniforms.uTime.value = timeS;
      droneship.update(timeS);
    }

    if (lunarEarth.group.visible) {
      lunarEarth.globe.rotation.y = timeS * 0.008;
    }

    if (rocketPos) {
      const ty = Math.min(rocketPos.y * 0.5, 40);
      sunLight.target.position.set(rocketPos.x * 0.5, ty, rocketPos.z * 0.5);
      sunLight.position.copy(sunLight.target.position).addScaledVector(sunDir, 120);
      sunLight.target.updateMatrixWorld();
    }

    if (exhaustPos && throttle > 0.02) {
      const flicker = 0.88 + 0.24 * Math.sin(timeS * 67.3) * Math.cos(timeS * 41.7);
      exhaustLight.position.copy(exhaustPos);
      exhaustLight.position.y = Math.max(pad.position.y + 0.4, exhaustLight.position.y - 0.8);
      exhaustLight.intensity = throttle * (currentTimeOfDay === 'night' ? 360 : 260) * flicker;
    } else {
      exhaustLight.intensity = 0;
    }
  }

  return {
    pad,
    skyDome,
    sunLight,
    exhaustLight,
    oceanMesh,
    droneship: droneship.group,
    attachPMREM,
    setPlanet,
    setPadMode,
    setTimeOfDay,
    setEnvironmentMode,
    setPadPose,
    setScaleMode,
    update,
    getPlanet: () => currentPlanet,
    getEnvironmentMode: () => ({
      planet: currentPlanet,
      padMode: currentPadMode,
      timeOfDay: currentTimeOfDay
    })
  };
}

export const createLandingComplex = createEnvironment;
