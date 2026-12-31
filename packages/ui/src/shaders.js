import {
  AdditiveBlending,
  Color,
  DoubleSide,
  NormalBlending,
  ShaderMaterial,
  Vector3
} from 'three';

// ============================================================================
// 1. VOLUMETRIC SUPERSONIC EXHAUST PLUME SHADER (MACH SHOCK DIAMONDS + VACUUM)
// ============================================================================

const VOLUMETRIC_PLUME_VERT = /* glsl */ `
uniform float uTime;
uniform float uThrottle;
uniform float uPressureRatio;
varying vec2 vUv;
varying vec3 vViewNormal;
varying vec3 vViewDir;

void main() {
  vUv = uv;
  // uv.y = 1.0 at nozzle exit, 0.0 at exhaust tail
  float distFromNozzle = 1.0 - uv.y;
  vec3 pos = position;

  // Vacuum bell expansion: wider billowing plume at low ambient pressure
  float vacFlare = (1.0 - clamp(uPressureRatio, 0.0, 1.0)) * 1.45;
  float radialExpand = 1.0 + vacFlare * pow(distFromNozzle, 0.72);

  // Subtle high-frequency supersonic shear-layer flutter
  float flutter = sin(uTime * 68.0 - distFromNozzle * 24.0 + atan(pos.z, pos.x) * 3.0)
    * 0.045 * distFromNozzle * (0.4 + 0.6 * uThrottle);
  pos.xz *= radialExpand * (1.0 + flutter);

  vec4 mvPos = modelViewMatrix * vec4(pos, 1.0);
  vViewNormal = normalize(normalMatrix * normal);
  vViewDir = normalize(-mvPos.xyz);
  gl_Position = projectionMatrix * mvPos;
}
`;

const VOLUMETRIC_PLUME_FRAG = /* glsl */ `
uniform float uTime;
uniform float uThrottle;
uniform float uPressureRatio;
uniform float uLayer;
uniform float uPropellantMode;
uniform vec3 uTint;
varying vec2 vUv;
varying vec3 vViewNormal;
varying vec3 vViewDir;

float hash21(vec2 p) {
  p = fract(p * vec2(123.34, 456.21));
  p += dot(p, p + 45.32);
  return fract(p.x * p.y);
}

float valueNoise(vec2 p) {
  vec2 i = floor(p);
  vec2 f = fract(p);
  vec2 u = f * f * (3.0 - 2.0 * f);
  float a = hash21(i);
  float b = hash21(i + vec2(1.0, 0.0));
  float c = hash21(i + vec2(0.0, 1.0));
  float d = hash21(i + vec2(1.0, 1.0));
  return mix(mix(a, b, u.x), mix(c, d, u.x), u.y);
}

float fbm(vec2 p) {
  float v = 0.0;
  float amp = 0.52;
  for (int i = 0; i < 4; i++) {
    v += amp * valueNoise(p);
    p = p * 2.07 + vec2(17.1, 31.7);
    amp *= 0.48;
  }
  return v;
}

// Kerolox (LOX/RP-1) blackbody thermal emission ramp: crimson -> amber -> gold -> hot white core
vec3 blackbodyRamp(float t) {
  vec3 c0 = vec3(0.72, 0.12, 0.02);
  vec3 c1 = vec3(1.00, 0.42, 0.07);
  vec3 c2 = vec3(1.00, 0.78, 0.34);
  vec3 c3 = vec3(0.98, 0.97, 1.00);
  vec3 col = mix(c0, c1, smoothstep(0.0, 0.35, t));
  col = mix(col, c2, smoothstep(0.30, 0.72, t));
  col = mix(col, c3, smoothstep(0.68, 1.0, t));
  return col;
}

// Methalox (LOX/CH4 Raptor-style) clean stoichiometric blue-violet-white emission ramp
vec3 methaloxRamp(float t) {
  vec3 c0 = vec3(0.24, 0.08, 0.55);
  vec3 c1 = vec3(0.28, 0.38, 0.98);
  vec3 c2 = vec3(0.55, 0.78, 1.00);
  vec3 c3 = vec3(0.94, 0.96, 1.00);
  vec3 col = mix(c0, c1, smoothstep(0.0, 0.32, t));
  col = mix(col, c2, smoothstep(0.28, 0.70, t));
  col = mix(col, c3, smoothstep(0.68, 1.0, t));
  return col;
}

void main() {
  float throttle = clamp(uThrottle, 0.0, 1.0);
  if (throttle < 0.01) discard;

  // axial: 1.0 at nozzle exit, 0.0 at far tail
  float axial = clamp(vUv.y, 0.0, 1.0);
  float dist = 1.0 - axial;
  float atm = clamp(uPressureRatio, 0.0, 1.0);
  float methalox = clamp(uPropellantMode, 0.0, 1.0);

  // Fresnel volumetric edge softness so cone never looks hard-edged
  float ndv = abs(dot(normalize(vViewNormal), normalize(vViewDir)));
  float fresnelSoft = pow(clamp(ndv, 0.0, 1.0), mix(1.55, 1.05, uLayer));

  // Seamless periodic angle coordinate for supersonic turbulent flow noise
  float angle = vUv.x * 6.2831853;
  vec2 flowUv = vec2(cos(angle) * 1.4 + sin(angle) * 0.7, dist * 5.2 - uTime * (14.5 + throttle * 11.0));
  float turb = fbm(flowUv);
  float fine = valueNoise(vec2(angle * 2.5, dist * 16.0 - uTime * 34.0));

  // Standing supersonic Mach shock diamonds (crisp at sea level, ultra-sharp in Methalox, diffuse in vacuum)
  float diamondFreq = mix(10.0, 26.0, atm) * (0.85 + 0.30 * throttle) * mix(1.0, 1.18, methalox);
  float shockPhase = dist * diamondFreq - sin(uTime * 38.0) * 0.12;
  float shockPower = mix(8.0, 13.0, methalox);
  float shockWave = pow(max(0.0, cos(shockPhase)), shockPower);
  float shockEnvelope = exp(-dist * mix(2.2, 3.3, atm)) * smoothstep(0.0, 0.055, dist);
  float shockDiamonds = shockWave * shockEnvelope * smoothstep(0.06, 0.78, atm) * (0.55 + 0.85 * uLayer) * mix(1.0, 1.38, methalox);

  // Vacuum glow envelope (subtle violet-cyan ionized outer bell in near-vacuum)
  float vacMode = 1.0 - atm;
  vec3 vacGlow = mix(vec3(0.62, 0.68, 1.0), vec3(0.45, 0.62, 1.0), methalox)
    * vacMode * smoothstep(0.0, 0.85, axial) * (1.0 - uLayer * 0.5) * 0.55;

  // Temperature field combining axial decay, turbulent filaments, and shock reheating
  float temp = clamp(
    axial * 0.92 + (turb - 0.45) * mix(0.34, 0.22, methalox) + (fine - 0.5) * 0.12 + shockDiamonds * 0.58,
    0.0,
    1.0
  );
  vec3 keroCol = blackbodyRamp(temp);
  vec3 methCol = methaloxRamp(temp);
  vec3 col = mix(keroCol, methCol, methalox);

  // Intense shock node cores (warm white-cyan for Kerolox, electric violet-blue-white for Methalox)
  vec3 shockTint = mix(vec3(0.85, 0.94, 1.0), vec3(0.72, 0.82, 1.0), methalox);
  col += shockTint * shockDiamonds * mix(1.35, 1.85, methalox);
  col += vec3(0.42, 0.22, 1.0) * methalox * (1.0 - uLayer) * smoothstep(0.05, 0.75, axial) * 0.35;
  col += vacGlow;
  col *= uTint;

  // Axial fade-in right at nozzle lip & smooth turbulent fade-out at tail
  float lipFade = smoothstep(0.0, 0.045, dist);
  float tailFade = smoothstep(0.0, 0.32 + turb * 0.22, axial);
  float flicker = 0.92 + 0.08 * sin(uTime * 79.0 + dist * 19.0) * cos(uTime * 53.0);

  float layerWeight = mix(0.62, 1.15, uLayer) * mix(1.0, 0.88, methalox * (1.0 - uLayer));
  float alpha = fresnelSoft * lipFade * tailFade * throttle * layerWeight * flicker;
  alpha *= mix(0.46, 0.92, atm) + shockDiamonds * mix(0.35, 0.52, methalox);
  alpha = clamp(alpha, 0.0, 0.96);

  if (alpha < 0.005) discard;
  gl_FragColor = vec4(col * (1.25 + 0.45 * uLayer), alpha);
}
`;

export function createVolumetricPlumeMaterial({
  layer = 0.0,
  tint = 0xffffff,
  propellantType = 'kerolox'
} = {}) {
  return new ShaderMaterial({
    vertexShader: VOLUMETRIC_PLUME_VERT,
    fragmentShader: VOLUMETRIC_PLUME_FRAG,
    transparent: true,
    depthWrite: false,
    blending: AdditiveBlending,
    side: DoubleSide,
    uniforms: {
      uTime: { value: 0 },
      uThrottle: { value: 0 },
      uPressureRatio: { value: 1.0 },
      uLayer: { value: layer },
      uPropellantMode: { value: propellantType === 'methalox' ? 1.0 : 0.0 },
      uTint: { value: new Color(tint) }
    }
  });
}

// ============================================================================
// 2. REENTRY AERO-HEATING PLASMA SHEATH SHADER
// ============================================================================

const REENTRY_PLASMA_VERT = /* glsl */ `
uniform float uTime;
uniform float uIntensity;
varying vec2 vUv;
varying vec3 vViewNormal;
varying vec3 vViewDir;

void main() {
  vUv = uv;
  // Subtle ionized bow-shock compression ripple along aft shield
  float wave = sin(uTime * 28.0 + position.y * 8.0 + atan(position.z, position.x) * 4.0) * 0.014 * uIntensity;
  vec3 pos = position + normal * wave;
  vec4 mvPos = modelViewMatrix * vec4(pos, 1.0);
  vViewNormal = normalize(normalMatrix * normal);
  vViewDir = normalize(-mvPos.xyz);
  gl_Position = projectionMatrix * mvPos;
}
`;

const REENTRY_PLASMA_FRAG = /* glsl */ `
uniform float uTime;
uniform float uIntensity;
varying vec2 vUv;
varying vec3 vViewNormal;
varying vec3 vViewDir;

float hash21(vec2 p) {
  p = fract(p * vec2(234.12, 567.89));
  p += dot(p, p + 34.17);
  return fract(p.x * p.y);
}

float noise(vec2 p) {
  vec2 i = floor(p);
  vec2 f = fract(p);
  vec2 u = f * f * (3.0 - 2.0 * f);
  return mix(
    mix(hash21(i), hash21(i + vec2(1.0, 0.0)), u.x),
    mix(hash21(i + vec2(0.0, 1.0)), hash21(i + vec2(1.0, 1.0)), u.x),
    u.y
  );
}

void main() {
  float intensity = clamp(uIntensity, 0.0, 1.0);
  if (intensity < 0.01) discard;

  // vUv.y = 0 at aft stagnation heatshield, 1.0 further up fuselage
  float aftFocus = pow(clamp(1.0 - vUv.y, 0.0, 1.0), 1.45);
  float ndv = abs(dot(normalize(vViewNormal), normalize(vViewDir)));
  float limb = pow(1.0 - clamp(ndv, 0.0, 1.0), 1.65);

  float angle = vUv.x * 6.2831853;
  float n1 = noise(vec2(cos(angle) * 3.0 + sin(angle) * 2.0, vUv.y * 7.0 - uTime * 11.0));
  float n2 = noise(vec2(angle * 4.0, vUv.y * 14.0 - uTime * 21.0));
  float streaks = n1 * 0.65 + n2 * 0.35;

  // Ionized reentry plasma palette: hot amber-orange bow shock -> magenta-violet slipstream
  vec3 bowOrange = vec3(1.00, 0.46, 0.10);
  vec3 ionMagenta = vec3(1.00, 0.18, 0.56);
  vec3 slipViolet = vec3(0.58, 0.24, 1.00);

  vec3 col = mix(slipViolet, ionMagenta, smoothstep(0.15, 0.65, aftFocus + streaks * 0.2));
  col = mix(col, bowOrange, smoothstep(0.52, 0.96, aftFocus + (1.0 - limb) * 0.15));
  col += vec3(1.0, 0.85, 0.65) * pow(aftFocus, 3.0) * intensity * 0.65;

  float edgeFade = smoothstep(1.0, 0.72, vUv.y);
  float alpha = intensity * edgeFade * (0.28 * aftFocus + 0.88 * limb) * (0.55 + 0.65 * streaks);
  alpha = clamp(alpha, 0.0, 0.88);
  if (alpha < 0.005) discard;

  gl_FragColor = vec4(col * 1.45, alpha);
}
`;

export function createReentryPlasmaMaterial() {
  return new ShaderMaterial({
    vertexShader: REENTRY_PLASMA_VERT,
    fragmentShader: REENTRY_PLASMA_FRAG,
    transparent: true,
    depthWrite: false,
    blending: AdditiveBlending,
    side: DoubleSide,
    uniforms: {
      uTime: { value: 0 },
      uIntensity: { value: 0 }
    }
  });
}

// ============================================================================
// 3. GERSTNER WAVE OCEAN SHADER (OFFSHORE DRONE SHIP ASDS ENVIRONMENT)
// ============================================================================

// Shared wave parameters for shader + JS wave height sampling
const GERSTNER_WAVES = [
  { dx: 0.84, dz: 0.54, steep: 0.18, len: 42.0, amp: 0.55, speed: 1.05 },
  { dx: -0.42, dz: 0.91, steep: 0.15, len: 27.0, amp: 0.34, speed: 1.25 },
  { dx: 0.31, dz: -0.95, steep: 0.12, len: 16.5, amp: 0.19, speed: 1.45 },
  { dx: -0.88, dz: -0.47, steep: 0.10, len: 9.8, amp: 0.10, speed: 1.75 }
];

export function sampleGerstnerWaveHeight(x, z, timeS, waveScale = 1.0) {
  let y = 0;
  for (let i = 0; i < GERSTNER_WAVES.length; i++) {
    const w = GERSTNER_WAVES[i];
    const k = (Math.PI * 2) / w.len;
    const c = Math.sqrt(9.81 / k) * w.speed;
    const phase = k * (w.dx * x + w.dz * z - c * timeS);
    y += Math.sin(phase) * w.amp * waveScale;
  }
  return y;
}

const GERSTNER_OCEAN_VERT = /* glsl */ `
uniform float uTime;
uniform float uWaveScale;
varying vec3 vWorldPos;
varying vec3 vWorldNormal;
varying float vCrest;

void addWave(
  vec2 dir, float steepness, float wavelength, float amp, float speedMul,
  vec2 xz, inout vec3 disp, inout vec3 tangent, inout vec3 binormal, inout float crest
) {
  float k = 6.2831853 / wavelength;
  float c = sqrt(9.81 / k) * speedMul;
  vec2 d = normalize(dir);
  float f = k * (dot(d, xz) - c * uTime);
  float a = amp * uWaveScale;
  float s = sin(f);
  float co = cos(f);
  float qa = min(0.32, steepness) * a;

  disp.x += d.x * (qa * co);
  disp.y += a * s;
  disp.z += d.y * (qa * co);

  float wa = k * a;
  tangent += vec3(
    -d.x * d.x * (steepness * s),
    d.x * (wa * co),
    -d.x * d.y * (steepness * s)
  );
  binormal += vec3(
    -d.x * d.y * (steepness * s),
    d.y * (wa * co),
    -d.y * d.y * (steepness * s)
  );
  crest += max(0.0, s) * a;
}

void main() {
  vec4 baseWorld = modelMatrix * vec4(position, 1.0);
  vec2 xz = baseWorld.xz;

  // Attenuate wave vertex displacement smoothly in the far distance to prevent aliasing
  float dist = length(xz);
  float distAtten = 1.0 - smoothstep(260.0, 950.0, dist);

  vec3 disp = vec3(0.0);
  vec3 tangent = vec3(1.0, 0.0, 0.0);
  vec3 binormal = vec3(0.0, 0.0, 1.0);
  float crest = 0.0;

  addWave(vec2(0.84, 0.54), 0.18, 42.0, 0.55 * distAtten, 1.05, xz, disp, tangent, binormal, crest);
  addWave(vec2(-0.42, 0.91), 0.15, 27.0, 0.34 * distAtten, 1.25, xz, disp, tangent, binormal, crest);
  addWave(vec2(0.31, -0.95), 0.12, 16.5, 0.19 * distAtten, 1.45, xz, disp, tangent, binormal, crest);
  addWave(vec2(-0.88, -0.47), 0.10, 9.8, 0.10 * distAtten, 1.75, xz, disp, tangent, binormal, crest);

  vec3 displacedWorld = baseWorld.xyz + disp;
  vWorldPos = displacedWorld;
  vWorldNormal = normalize(cross(binormal, tangent));
  vCrest = crest;

  gl_Position = projectionMatrix * viewMatrix * vec4(displacedWorld, 1.0);
}
`;

const GERSTNER_OCEAN_FRAG = /* glsl */ `
uniform float uTime;
uniform vec3 uSunDir;
uniform vec3 uSunColor;
uniform vec3 uSkyZenith;
uniform vec3 uSkyHorizon;
uniform vec3 uDeepColor;
uniform vec3 uShallowColor;
uniform vec3 uFogColor;
uniform float uFogDensity;
uniform vec3 uPadPos;
varying vec3 vWorldPos;
varying vec3 vWorldNormal;
varying float vCrest;

float hash21(vec2 p) {
  p = fract(p * vec2(127.1, 311.7));
  p += dot(p, p + 34.23);
  return fract(p.x * p.y);
}

float noise(vec2 p) {
  vec2 i = floor(p);
  vec2 f = fract(p);
  vec2 u = f * f * (3.0 - 2.0 * f);
  return mix(
    mix(hash21(i), hash21(i + vec2(1.0, 0.0)), u.x),
    mix(hash21(i + vec2(0.0, 1.0)), hash21(i + vec2(1.0, 1.0)), u.x),
    u.y
  );
}

void main() {
  vec3 V = normalize(cameraPosition - vWorldPos);
  vec3 L = normalize(uSunDir);

  // Micro-ripple normal perturbation for crisp sea sparkle
  vec2 p1 = vWorldPos.xz * 0.24 + vec2(uTime * 0.42, uTime * 0.26);
  vec2 p2 = vWorldPos.xz * 0.58 - vec2(uTime * 0.31, -uTime * 0.48);
  float r1 = noise(p1);
  float r2 = noise(p2);
  float nx = (noise(p1 + vec2(0.15, 0.0)) - r1) * 0.24 + (noise(p2 + vec2(0.15, 0.0)) - r2) * 0.14;
  float nz = (noise(p1 + vec2(0.0, 0.15)) - r1) * 0.24 + (noise(p2 + vec2(0.0, 0.15)) - r2) * 0.14;

  float camDist = length(cameraPosition - vWorldPos);
  float microFade = 1.0 - smoothstep(140.0, 700.0, camDist);
  vec3 N = normalize(vWorldNormal + vec3(nx, 0.0, nz) * microFade);

  // Schlick Fresnel reflection
  float ndv = clamp(dot(N, V), 0.0, 1.0);
  float fresnel = 0.025 + 0.975 * pow(1.0 - ndv, 4.4);

  // Reflected sky color
  vec3 R = reflect(-V, N);
  float reflUp = clamp(R.y, 0.0, 1.0);
  vec3 skyRefl = mix(uSkyHorizon, uSkyZenith, pow(reflUp, 0.55));

  // Subsurface scattering emerald-teal glint in thin wave crests facing the sun
  float sss = pow(clamp(dot(V, -L + N * 0.45), 0.0, 1.0), 3.0) * smoothstep(0.12, 0.85, vCrest);
  vec3 waterBody = mix(uDeepColor, uShallowColor, clamp(vCrest * 0.65 + sss * 0.85, 0.0, 1.0));
  waterBody += uShallowColor * sss * 0.55;

  // Dual-lobe specular sun glints
  vec3 H = normalize(L + V);
  float ndh = clamp(dot(N, H), 0.0, 1.0);
  float specBroad = pow(ndh, 38.0) * 0.28;
  float specSharp = pow(ndh, 320.0) * 2.4;
  float sunVis = smoothstep(-0.02, 0.12, L.y);
  vec3 sunSpec = uSunColor * (specBroad + specSharp) * sunVis;

  // Whitecap foam on steep wave crests + churning foam wake around drone ship barge
  float foamNoise = noise(vWorldPos.xz * 0.35 + vec2(uTime * 0.25, -uTime * 0.18)) * 0.65
    + noise(vWorldPos.xz * 1.15 - vec2(uTime * 0.4, uTime * 0.35)) * 0.35;
  float crestFoam = smoothstep(0.56, 0.98, vCrest * 0.85 + foamNoise * 0.42) * microFade;

  // Rectangular-elliptical wake halo around ASDS barge (~36m x 22m)
  vec2 dPad = abs(vWorldPos.xz - uPadPos.xz);
  vec2 bargeHalf = vec2(18.5, 11.5);
  float edgeDist = length(max(dPad - bargeHalf, 0.0));
  float bargeWake = exp(-edgeDist * 0.32) * smoothstep(0.22, 0.72, foamNoise) * 0.85;

  float foam = clamp(crestFoam * 0.72 + bargeWake, 0.0, 0.92);
  vec3 foamCol = mix(vec3(0.72, 0.80, 0.88), vec3(0.96, 0.98, 1.0), sunVis) * (0.45 + 0.55 * clamp(dot(N, L), 0.2, 1.0));

  vec3 col = mix(waterBody, skyRefl, clamp(fresnel * 0.88, 0.0, 0.94)) + sunSpec;
  col = mix(col, foamCol, foam);

  // Exponential distance fog matching Three.js FogExp2
  float fogFactor = 1.0 - exp(-(uFogDensity * camDist) * (uFogDensity * camDist));
  col = mix(col, uFogColor, clamp(fogFactor, 0.0, 1.0));

  gl_FragColor = vec4(col, 1.0);
}
`;

export function createGerstnerOceanMaterial({
  sunDir = new Vector3(0.55, 0.62, 0.42).normalize(),
  sunColor = 0xfff4e0,
  skyZenith = 0x12325a,
  skyHorizon = 0x7aa4c9,
  deepColor = 0x051829,
  shallowColor = 0x0f495e,
  fogColor = 0x6f96ba,
  fogDensity = 0.00055,
  waveScale = 1.0
} = {}) {
  return new ShaderMaterial({
    vertexShader: GERSTNER_OCEAN_VERT,
    fragmentShader: GERSTNER_OCEAN_FRAG,
    transparent: false,
    depthWrite: true,
    blending: NormalBlending,
    uniforms: {
      uTime: { value: 0 },
      uWaveScale: { value: waveScale },
      uSunDir: { value: sunDir.clone().normalize() },
      uSunColor: { value: new Color(sunColor) },
      uSkyZenith: { value: new Color(skyZenith) },
      uSkyHorizon: { value: new Color(skyHorizon) },
      uDeepColor: { value: new Color(deepColor) },
      uShallowColor: { value: new Color(shallowColor) },
      uFogColor: { value: new Color(fogColor) },
      uFogDensity: { value: fogDensity },
      uPadPos: { value: new Vector3(0, 0, 0) }
    }
  });
}

// ============================================================================
// 4. VOLUMETRIC NIGHT STADIUM FLOODLIGHT CONE SHADER
// ============================================================================

const FLOODLIGHT_CONE_VERT = /* glsl */ `
varying vec2 vUv;
varying vec3 vViewNormal;
varying vec3 vViewDir;

void main() {
  vUv = uv;
  vec4 mvPos = modelViewMatrix * vec4(position, 1.0);
  vViewNormal = normalize(normalMatrix * normal);
  vViewDir = normalize(-mvPos.xyz);
  gl_Position = projectionMatrix * mvPos;
}
`;

const FLOODLIGHT_CONE_FRAG = /* glsl */ `
uniform vec3 uColor;
uniform float uOpacity;
varying vec2 vUv;
varying vec3 vViewNormal;
varying vec3 vViewDir;

void main() {
  float ndv = abs(dot(normalize(vViewNormal), normalize(vViewDir)));
  float edge = pow(clamp(ndv, 0.0, 1.0), 1.8);
  // vUv.y = 1 near lamp head, 0 at ground
  float axial = smoothstep(0.0, 0.68, vUv.y) * smoothstep(1.0, 0.90, vUv.y);
  float alpha = edge * axial * uOpacity;
  if (alpha < 0.002) discard;
  gl_FragColor = vec4(uColor, alpha);
}
`;

export function createFloodlightConeMaterial(color = 0xfff0d4, opacity = 0.22) {
  return new ShaderMaterial({
    vertexShader: FLOODLIGHT_CONE_VERT,
    fragmentShader: FLOODLIGHT_CONE_FRAG,
    transparent: true,
    depthWrite: false,
    blending: AdditiveBlending,
    side: DoubleSide,
    uniforms: {
      uColor: { value: new Color(color) },
      uOpacity: { value: opacity }
    }
  });
}
