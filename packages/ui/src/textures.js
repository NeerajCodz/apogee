import {
  BackSide,
  CanvasTexture,
  Color,
  DirectionalLight,
  HemisphereLight,
  Mesh,
  MeshBasicMaterial,
  PMREMGenerator,
  RepeatWrapping,
  SRGBColorSpace,
  Scene,
  SphereGeometry
} from 'three';

const HAS_DOM = typeof document !== 'undefined' && typeof document.createElement === 'function';

function mulberry32(seed) {
  let a = seed >>> 0;
  return () => {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function makeCanvas(width, height) {
  if (!HAS_DOM) return null;
  const canvas = document.createElement('canvas');
  canvas.width = width;
  canvas.height = height;
  return canvas;
}

function configureTexture(canvas, { srgb = false, repeatX = 1, repeatY = 1 } = {}) {
  const tex = new CanvasTexture(canvas);
  tex.wrapS = RepeatWrapping;
  tex.wrapT = RepeatWrapping;
  tex.repeat.set(repeatX, repeatY);
  if (srgb) tex.colorSpace = SRGBColorSpace;
  tex.anisotropy = 8;
  tex.needsUpdate = true;
  return tex;
}

export const MATERIAL_PRESETS = {
  al_li_2195: {
    id: 'al_li_2195',
    label: 'Al-Li 2195 Aerospace Alloy',
    density_kgm3: 2710,
    baseColor: 0xe4e9ee,
    metalness: 0.34,
    roughness: 0.42,
    clearcoat: 0.25,
    clearcoatRoughness: 0.35
  },
  steel_304l: {
    id: 'steel_304l',
    label: '304L Brushed Stainless Steel',
    density_kgm3: 8000,
    baseColor: 0xd0d6dc,
    metalness: 0.88,
    roughness: 0.26,
    clearcoat: 0.12,
    clearcoatRoughness: 0.22
  },
  carbon_composite: {
    id: 'carbon_composite',
    label: 'Carbon-Epoxy Composite',
    density_kgm3: 1600,
    baseColor: 0x262c33,
    metalness: 0.18,
    roughness: 0.46,
    clearcoat: 0.45,
    clearcoatRoughness: 0.28
  }
};

const hullCache = new Map();

export function createHullTextures(preset = 'al_li_2195') {
  if (!HAS_DOM) return { map: null, bumpMap: null, roughnessMap: null };
  const key = MATERIAL_PRESETS[preset] ? preset : 'al_li_2195';
  if (hullCache.has(key)) return hullCache.get(key);

  const w = 1024;
  const h = 1024;
  const albedoCanvas = makeCanvas(w, h);
  const bumpCanvas = makeCanvas(w, h);
  const roughCanvas = makeCanvas(w, h);
  const actx = albedoCanvas.getContext('2d');
  const bctx = bumpCanvas.getContext('2d');
  const rctx = roughCanvas.getContext('2d');
  const rand = mulberry32(key === 'steel_304l' ? 304 : key === 'carbon_composite' ? 1600 : 2195);

  if (key === 'al_li_2195') {
    const grad = actx.createLinearGradient(0, 0, 0, h);
    grad.addColorStop(0.0, '#edf1f5');
    grad.addColorStop(0.45, '#e6ebf0');
    grad.addColorStop(0.75, '#d5dce2');
    grad.addColorStop(1.0, '#9ba2a8');
    actx.fillStyle = grad;
    actx.fillRect(0, 0, w, h);

    rctx.fillStyle = '#6c6c6c';
    rctx.fillRect(0, 0, w, h);
  } else if (key === 'steel_304l') {
    const grad = actx.createLinearGradient(0, 0, 0, h);
    grad.addColorStop(0.0, '#d8dde3');
    grad.addColorStop(0.5, '#c5ccd4');
    grad.addColorStop(0.85, '#b2bac4');
    grad.addColorStop(1.0, '#7c838c');
    actx.fillStyle = grad;
    actx.fillRect(0, 0, w, h);

    rctx.fillStyle = '#3f3f3f';
    rctx.fillRect(0, 0, w, h);
  } else {
    actx.fillStyle = '#1e242b';
    actx.fillRect(0, 0, w, h);
    rctx.fillStyle = '#707070';
    rctx.fillRect(0, 0, w, h);
  }

  bctx.fillStyle = '#808080';
  bctx.fillRect(0, 0, w, h);

  if (key === 'carbon_composite') {
    const cell = 8;
    for (let y = 0; y < h; y += cell) {
      for (let x = 0; x < w; x += cell) {
        const phase = ((x / cell) + (y / cell)) % 4;
        const bright = phase < 2;
        actx.fillStyle = bright ? 'rgba(62, 70, 82, 0.52)' : 'rgba(14, 18, 22, 0.58)';
        actx.fillRect(x, y, cell, cell);
        bctx.fillStyle = bright ? '#989898' : '#686868';
        bctx.fillRect(x, y, cell - 1, cell - 1);
        rctx.fillStyle = bright ? '#545454' : '#858585';
        rctx.fillRect(x, y, cell, cell);
      }
    }
  } else {
    const streakCount = key === 'steel_304l' ? 900 : 450;
    for (let i = 0; i < streakCount; i++) {
      const y = rand() * h;
      const alpha = key === 'steel_304l' ? 0.04 + rand() * 0.07 : 0.02 + rand() * 0.035;
      const light = rand() > 0.5 ? 255 : 40;
      actx.fillStyle = `rgba(${light},${light},${light},${alpha})`;
      actx.fillRect(0, y, w, 1 + rand() * 2.2);
      const rv = Math.floor(55 + rand() * 55);
      rctx.fillStyle = `rgba(${rv},${rv},${rv},0.22)`;
      rctx.fillRect(0, y, w, 2);
    }
  }

  const ringYs = [96, 210, 340, 470, 560, 680, 800, 910];
  for (const ry of ringYs) {
    const shade = (rand() - 0.5) * 14;
    actx.fillStyle = shade > 0
      ? `rgba(255,255,255,${Math.abs(shade) / 255})`
      : `rgba(0,0,0,${Math.abs(shade) / 255})`;
    actx.fillRect(0, ry, w, 90);

    actx.fillStyle = key === 'steel_304l'
      ? 'rgba(72, 82, 98, 0.55)'
      : key === 'carbon_composite'
        ? 'rgba(95, 108, 122, 0.45)'
        : 'rgba(95, 105, 115, 0.36)';
    actx.fillRect(0, ry - 2, w, 4);

    if (key === 'steel_304l') {
      const haz = actx.createLinearGradient(0, ry - 12, 0, ry + 12);
      haz.addColorStop(0, 'rgba(130,110,85,0)');
      haz.addColorStop(0.5, 'rgba(115,125,148,0.22)');
      haz.addColorStop(1, 'rgba(130,110,85,0)');
      actx.fillStyle = haz;
      actx.fillRect(0, ry - 12, w, 24);
    }

    bctx.fillStyle = '#c8c8c8';
    bctx.fillRect(0, ry - 2, w, 3);
    bctx.fillStyle = '#484848';
    bctx.fillRect(0, ry + 1, w, 2);

    rctx.fillStyle = '#b0b0b0';
    rctx.fillRect(0, ry - 3, w, 6);

    for (let rx = 8; rx < w; rx += 16) {
      bctx.fillStyle = '#d8d8d8';
      bctx.fillRect(rx, ry - 6, 2, 2);
      bctx.fillRect(rx, ry + 5, 2, 2);
    }
  }

  const panelCount = 8;
  for (let p = 0; p < panelCount; p++) {
    const px = Math.floor((p / panelCount) * w);
    actx.fillStyle = 'rgba(20, 28, 36, 0.24)';
    actx.fillRect(px, 0, 2, h);
    bctx.fillStyle = '#555555';
    bctx.fillRect(px, 0, 2, h);
  }

  if (key !== 'carbon_composite') {
    const frost = actx.createLinearGradient(0, 175, 0, 465);
    frost.addColorStop(0, 'rgba(235, 247, 255, 0)');
    frost.addColorStop(0.2, 'rgba(236, 248, 255, 0.42)');
    frost.addColorStop(0.75, 'rgba(228, 243, 255, 0.34)');
    frost.addColorStop(1, 'rgba(235, 247, 255, 0)');
    actx.fillStyle = frost;
    actx.fillRect(0, 175, w, 290);

    for (let i = 0; i < 600; i++) {
      const fx = rand() * w;
      const fy = 190 + rand() * 250;
      const fr = 2 + rand() * 14;
      actx.fillStyle = `rgba(244, 251, 255, ${0.03 + rand() * 0.08})`;
      actx.beginPath();
      actx.arc(fx, fy, fr, 0, Math.PI * 2);
      actx.fill();
      rctx.fillStyle = 'rgba(220, 220, 220, 0.14)';
      rctx.beginPath();
      rctx.arc(fx, fy, fr, 0, Math.PI * 2);
      rctx.fill();
    }
  }

  const sootGrad = actx.createLinearGradient(0, h * 0.56, 0, h);
  sootGrad.addColorStop(0, 'rgba(20, 18, 16, 0)');
  sootGrad.addColorStop(0.45, key === 'carbon_composite' ? 'rgba(12, 11, 10, 0.28)' : 'rgba(34, 30, 27, 0.36)');
  sootGrad.addColorStop(0.8, 'rgba(22, 19, 17, 0.68)');
  sootGrad.addColorStop(1, 'rgba(14, 12, 11, 0.88)');
  actx.fillStyle = sootGrad;
  actx.fillRect(0, h * 0.56, w, h * 0.44);

  for (let i = 0; i < 180; i++) {
    const sx = rand() * w;
    const sh = 140 + rand() * 280;
    const sw = 4 + rand() * 18;
    const sg = actx.createLinearGradient(0, h - sh, 0, h);
    sg.addColorStop(0, 'rgba(18, 15, 13, 0)');
    sg.addColorStop(1, `rgba(18, 15, 13, ${0.08 + rand() * 0.18})`);
    actx.fillStyle = sg;
    actx.fillRect(sx, h - sh, sw, sh);
    rctx.fillStyle = 'rgba(230, 230, 230, 0.18)';
    rctx.fillRect(sx, h - sh * 0.7, sw, sh * 0.7);
  }

  actx.fillStyle = key === 'carbon_composite' ? '#d95b26' : '#182430';
  actx.fillRect(0, 52, w, 34);
  actx.fillStyle = '#ff6b35';
  actx.fillRect(0, 86, w, 9);

  for (let c = 0; c < 16; c++) {
    actx.fillStyle = c % 2 === 0 ? '#11161c' : '#eef3f7';
    actx.fillRect(c * 32, 474, 32, 14);
  }

  const stencilColor = key === 'carbon_composite' ? '#f2f5f8' : '#13202c';
  const accentColor = '#ff6b35';
  for (const cx of [w * 0.25, w * 0.75]) {
    actx.fillStyle = accentColor;
    actx.fillRect(cx - 24, 150, 48, 8);
    actx.fillStyle = stencilColor;
    actx.font = '700 42px "Segoe UI", Arial, sans-serif';
    actx.textAlign = 'center';
    actx.textBaseline = 'middle';
    const letters = 'APOGEE'.split('');
    letters.forEach((ch, idx) => {
      actx.fillText(ch, cx, 215 + idx * 44);
    });
    actx.font = '600 18px ui-monospace, Consolas, monospace';
    actx.fillStyle = accentColor;
    actx.fillText('MK-II · VTVL', cx, 515);
    actx.fillStyle = stencilColor;
    actx.font = '600 14px ui-monospace, Consolas, monospace';
    actx.fillText(
      key === 'steel_304l' ? '304L CRYO' : key === 'carbon_composite' ? 'CFRP-01' : 'AL-LI 2195',
      cx,
      542
    );
  }

  const bundle = {
    map: configureTexture(albedoCanvas, { srgb: true }),
    bumpMap: configureTexture(bumpCanvas),
    roughnessMap: configureTexture(roughCanvas)
  };
  hullCache.set(key, bundle);
  return bundle;
}

const padCache = new Map();

export function createPadTextures(planet = 'earth') {
  if (!HAS_DOM) return { map: null, bumpMap: null, roughnessMap: null };
  if (padCache.has(planet)) return padCache.get(planet);

  const w = 1024;
  const h = 1024;
  const albedo = makeCanvas(w, h);
  const bump = makeCanvas(w, h);
  const rough = makeCanvas(w, h);
  const actx = albedo.getContext('2d');
  const bctx = bump.getContext('2d');
  const rctx = rough.getContext('2d');
  const rand = mulberry32(planet === 'mars' ? 401 : planet === 'moon' ? 402 : 400);

  actx.fillStyle = planet === 'mars' ? '#584a44' : planet === 'moon' ? '#4a4c50' : '#4a5056';
  actx.fillRect(0, 0, w, h);
  bctx.fillStyle = '#808080';
  bctx.fillRect(0, 0, w, h);
  rctx.fillStyle = '#c8c8c8';
  rctx.fillRect(0, 0, w, h);

  for (let i = 0; i < 16000; i++) {
    const x = rand() * w;
    const y = rand() * h;
    const sz = 1 + rand() * 3.5;
    const d = Math.floor((rand() - 0.5) * 44);
    const base = planet === 'mars' ? 84 : 76;
    const v = Math.max(25, Math.min(180, base + d));
    actx.fillStyle = planet === 'mars'
      ? `rgba(${v + 18}, ${v}, ${v - 8}, 0.35)`
      : `rgba(${v}, ${v + 2}, ${v + 4}, 0.32)`;
    actx.fillRect(x, y, sz, sz);
    const bv = Math.max(40, Math.min(215, 128 + d * 1.4));
    bctx.fillStyle = `rgb(${bv},${bv},${bv})`;
    bctx.fillRect(x, y, sz, sz);
  }

  const slabs = 8;
  for (let i = 1; i < slabs; i++) {
    const pos = Math.floor((i / slabs) * w);
    actx.fillStyle = 'rgba(20, 22, 25, 0.58)';
    actx.fillRect(pos - 1, 0, 3, h);
    actx.fillRect(0, pos - 1, w, 3);
    bctx.fillStyle = '#323232';
    bctx.fillRect(pos - 1, 0, 3, h);
    bctx.fillRect(0, pos - 1, w, 3);
  }

  const cx = w / 2;
  const cy = h / 2;

  actx.strokeStyle = '#d49a2a';
  actx.lineWidth = 18;
  actx.strokeRect(24, 24, w - 48, h - 48);

  actx.save();
  actx.strokeStyle = '#1b1d20';
  actx.lineWidth = 14;
  actx.setLineDash([24, 24]);
  actx.strokeRect(24, 24, w - 48, h - 48);
  actx.restore();

  actx.strokeStyle = 'rgba(236, 240, 244, 0.85)';
  actx.lineWidth = 14;
  actx.beginPath();
  actx.arc(cx, cy, 380, 0, Math.PI * 2);
  actx.stroke();

  actx.strokeStyle = 'rgba(255, 126, 56, 0.92)';
  actx.lineWidth = 16;
  actx.beginPath();
  actx.arc(cx, cy, 240, 0, Math.PI * 2);
  actx.stroke();

  actx.strokeStyle = 'rgba(236, 240, 244, 0.72)';
  actx.lineWidth = 10;
  for (let a = 0; a < 4; a++) {
    const ang = a * Math.PI / 2;
    actx.beginPath();
    actx.moveTo(cx + Math.cos(ang) * 140, cy + Math.sin(ang) * 140);
    actx.lineTo(cx + Math.cos(ang) * 355, cy + Math.sin(ang) * 355);
    actx.stroke();
  }

  actx.strokeStyle = 'rgba(255, 245, 232, 0.88)';
  actx.lineWidth = 18;
  actx.beginPath();
  actx.moveTo(cx - 72, cy + 78);
  actx.lineTo(cx, cy - 88);
  actx.lineTo(cx + 72, cy + 78);
  actx.moveTo(cx - 42, cy + 16);
  actx.lineTo(cx + 42, cy + 16);
  actx.stroke();

  const scorch = actx.createRadialGradient(cx, cy, 12, cx, cy, 320);
  scorch.addColorStop(0, 'rgba(12, 11, 10, 0.88)');
  scorch.addColorStop(0.28, 'rgba(20, 18, 16, 0.62)');
  scorch.addColorStop(0.65, 'rgba(34, 30, 26, 0.28)');
  scorch.addColorStop(1, 'rgba(34, 30, 26, 0)');
  actx.fillStyle = scorch;
  actx.fillRect(0, 0, w, h);

  for (let i = 0; i < 64; i++) {
    const ang = (i / 64) * Math.PI * 2 + (rand() - 0.5) * 0.08;
    const len = 180 + rand() * 240;
    actx.strokeStyle = `rgba(18, 16, 15, ${0.08 + rand() * 0.14})`;
    actx.lineWidth = 6 + rand() * 14;
    actx.beginPath();
    actx.moveTo(cx + Math.cos(ang) * 20, cy + Math.sin(ang) * 20);
    actx.lineTo(cx + Math.cos(ang) * len, cy + Math.sin(ang) * len);
    actx.stroke();
  }

  if (planet === 'mars' || planet === 'moon') {
    const dustColor = planet === 'mars' ? 'rgba(168, 92, 54, 0.42)' : 'rgba(128, 130, 134, 0.36)';
    const edge = actx.createRadialGradient(cx, cy, 290, cx, cy, 560);
    edge.addColorStop(0, 'rgba(0,0,0,0)');
    edge.addColorStop(1, dustColor);
    actx.fillStyle = edge;
    actx.fillRect(0, 0, w, h);
  }

  const bundle = {
    map: configureTexture(albedo, { srgb: true }),
    bumpMap: configureTexture(bump),
    roughnessMap: configureTexture(rough)
  };
  padCache.set(planet, bundle);
  return bundle;
}

const terrainCache = new Map();

export function createTerrainTextures(planet = 'earth') {
  if (!HAS_DOM) return { map: null, bumpMap: null };
  if (terrainCache.has(planet)) return terrainCache.get(planet);

  const w = 512;
  const h = 512;
  const albedo = makeCanvas(w, h);
  const bump = makeCanvas(w, h);
  const actx = albedo.getContext('2d');
  const bctx = bump.getContext('2d');
  const rand = mulberry32(planet === 'mars' ? 901 : planet === 'moon' ? 902 : 900);

  if (planet === 'mars') actx.fillStyle = '#8b4d32';
  else if (planet === 'moon') actx.fillStyle = '#5a5c60';
  else actx.fillStyle = '#3c453a';
  actx.fillRect(0, 0, w, h);
  bctx.fillStyle = '#808080';
  bctx.fillRect(0, 0, w, h);

  for (let i = 0; i < 6500; i++) {
    const x = rand() * w;
    const y = rand() * h;
    const r = 1 + rand() * 8;
    const alpha = 0.05 + rand() * 0.14;
    if (planet === 'mars') {
      actx.fillStyle = rand() > 0.5 ? `rgba(176, 98, 58, ${alpha})` : `rgba(84, 42, 26, ${alpha})`;
    } else if (planet === 'moon') {
      actx.fillStyle = rand() > 0.5 ? `rgba(154, 158, 166, ${alpha})` : `rgba(48, 50, 56, ${alpha})`;
    } else {
      actx.fillStyle = rand() > 0.45 ? `rgba(74, 86, 64, ${alpha})` : `rgba(48, 54, 46, ${alpha})`;
    }
    actx.beginPath();
    actx.arc(x, y, r, 0, Math.PI * 2);
    actx.fill();

    const bv = rand() > 0.5 ? 165 : 95;
    bctx.fillStyle = `rgba(${bv},${bv},${bv},0.22)`;
    bctx.beginPath();
    bctx.arc(x, y, r, 0, Math.PI * 2);
    bctx.fill();
  }

  // Procedural impact craters for Mars & Lunar regolith
  if (planet === 'mars' || planet === 'moon') {
    const craterCount = planet === 'moon' ? 48 : 28;
    for (let c = 0; c < craterCount; c++) {
      const cx = rand() * w;
      const cy = rand() * h;
      const cr = 8 + rand() * (planet === 'moon' ? 38 : 28);

      // Raised bright rim
      const rimCol = planet === 'moon' ? 'rgba(182, 186, 194, 0.34)' : 'rgba(188, 114, 72, 0.28)';
      actx.strokeStyle = rimCol;
      actx.lineWidth = Math.max(2, cr * 0.14);
      actx.beginPath();
      actx.arc(cx, cy, cr, 0, Math.PI * 2);
      actx.stroke();

      // Depressed shadowed bowl
      const bowl = actx.createRadialGradient(cx + cr * 0.18, cy + cr * 0.18, cr * 0.1, cx, cy, cr);
      bowl.addColorStop(0, planet === 'moon' ? 'rgba(34, 36, 40, 0.48)' : 'rgba(66, 30, 18, 0.40)');
      bowl.addColorStop(0.75, 'rgba(0, 0, 0, 0.14)');
      bowl.addColorStop(1, 'rgba(0, 0, 0, 0)');
      actx.fillStyle = bowl;
      actx.beginPath();
      actx.arc(cx, cy, cr * 0.94, 0, Math.PI * 2);
      actx.fill();

      // Bump crater ring + depression
      bctx.strokeStyle = 'rgba(225, 225, 225, 0.55)';
      bctx.lineWidth = Math.max(2, cr * 0.14);
      bctx.beginPath();
      bctx.arc(cx, cy, cr, 0, Math.PI * 2);
      bctx.stroke();
      bctx.fillStyle = 'rgba(42, 42, 42, 0.45)';
      bctx.beginPath();
      bctx.arc(cx, cy, cr * 0.85, 0, Math.PI * 2);
      bctx.fill();
    }
  }

  const bundle = {
    map: configureTexture(albedo, { srgb: true, repeatX: 28, repeatY: 28 }),
    bumpMap: configureTexture(bump, { repeatX: 28, repeatY: 28 })
  };
  terrainCache.set(planet, bundle);
  return bundle;
}

let particleCache = null;

export function createParticleTextures() {
  if (!HAS_DOM) return { fire: null, smoke: null, spark: null };
  if (particleCache) return particleCache;

  const fc = makeCanvas(128, 128);
  const fctx = fc.getContext('2d');
  const fg = fctx.createRadialGradient(64, 64, 0, 64, 64, 64);
  fg.addColorStop(0.0, 'rgba(255, 255, 255, 1.0)');
  fg.addColorStop(0.25, 'rgba(255, 240, 200, 0.92)');
  fg.addColorStop(0.55, 'rgba(255, 160, 60, 0.45)');
  fg.addColorStop(1.0, 'rgba(255, 80, 10, 0.0)');
  fctx.fillStyle = fg;
  fctx.fillRect(0, 0, 128, 128);

  const sc = makeCanvas(128, 128);
  const sctx = sc.getContext('2d');
  const rand = mulberry32(777);
  for (let i = 0; i < 18; i++) {
    const a = rand() * Math.PI * 2;
    const dist = rand() * 24;
    const px = 64 + Math.cos(a) * dist;
    const py = 64 + Math.sin(a) * dist;
    const rad = 24 + rand() * 24;
    const g = sctx.createRadialGradient(px, py, 0, px, py, rad);
    g.addColorStop(0, 'rgba(255, 255, 255, 0.24)');
    g.addColorStop(0.55, 'rgba(240, 242, 246, 0.10)');
    g.addColorStop(1, 'rgba(220, 224, 230, 0)');
    sctx.fillStyle = g;
    sctx.beginPath();
    sctx.arc(px, py, rad, 0, Math.PI * 2);
    sctx.fill();
  }

  const kc = makeCanvas(64, 64);
  const kctx = kc.getContext('2d');
  const kg = kctx.createRadialGradient(32, 32, 0, 32, 32, 30);
  kg.addColorStop(0.0, 'rgba(255, 255, 255, 1)');
  kg.addColorStop(0.2, 'rgba(255, 235, 175, 0.95)');
  kg.addColorStop(0.5, 'rgba(255, 140, 40, 0.35)');
  kg.addColorStop(1.0, 'rgba(255, 80, 0, 0)');
  kctx.fillStyle = kg;
  kctx.fillRect(0, 0, 64, 64);

  particleCache = {
    fire: configureTexture(fc, { srgb: true }),
    smoke: configureTexture(sc, { srgb: true }),
    spark: configureTexture(kc, { srgb: true })
  };
  return particleCache;
}

let droneshipDeckCache = null;

export function createDroneshipDeckTextures() {
  if (!HAS_DOM) return { map: null, bumpMap: null, roughnessMap: null };
  if (droneshipDeckCache) return droneshipDeckCache;

  const w = 1024;
  const h = 1024;
  const albedo = makeCanvas(w, h);
  const bump = makeCanvas(w, h);
  const rough = makeCanvas(w, h);
  const actx = albedo.getContext('2d');
  const bctx = bump.getContext('2d');
  const rctx = rough.getContext('2d');
  const rand = mulberry32(8051);

  // Dark weathered naval non-skid steel deck
  actx.fillStyle = '#252c34';
  actx.fillRect(0, 0, w, h);
  bctx.fillStyle = '#808080';
  bctx.fillRect(0, 0, w, h);
  rctx.fillStyle = '#a8a8a8';
  rctx.fillRect(0, 0, w, h);

  // Steel plate grid & welded seams
  const cols = 10;
  const rows = 8;
  for (let r = 0; r < rows; r++) {
    for (let c = 0; c < cols; c++) {
      const px = (c / cols) * w;
      const py = (r / rows) * h;
      const pw = w / cols;
      const ph = h / rows;
      const shade = Math.floor((rand() - 0.5) * 18);
      actx.fillStyle = shade > 0
        ? `rgba(255,255,255,${shade / 255})`
        : `rgba(0,0,0,${Math.abs(shade) / 255})`;
      actx.fillRect(px, py, pw, ph);
      actx.strokeStyle = 'rgba(12, 16, 20, 0.72)';
      actx.lineWidth = 3;
      actx.strokeRect(px, py, pw, ph);

      bctx.strokeStyle = '#3c3c3c';
      bctx.lineWidth = 3;
      bctx.strokeRect(px, py, pw, ph);
    }
  }

  // Salt spray, marine rust patina, and non-skid grit
  for (let i = 0; i < 12000; i++) {
    const x = rand() * w;
    const y = rand() * h;
    const sz = 1 + rand() * 3.2;
    const rust = rand() > 0.92;
    actx.fillStyle = rust
      ? `rgba(116, 62, 34, ${0.08 + rand() * 0.16})`
      : `rgba(${42 + Math.floor(rand() * 38)}, ${48 + Math.floor(rand() * 38)}, ${56 + Math.floor(rand() * 40)}, 0.25)`;
    actx.fillRect(x, y, sz, sz);
    const rv = 135 + Math.floor(rand() * 75);
    rctx.fillStyle = `rgba(${rv},${rv},${rv},0.22)`;
    rctx.fillRect(x, y, sz, sz);
  }

  // Bold yellow-black diagonal hazard chevron perimeter
  const border = 42;
  actx.strokeStyle = '#e8aa24';
  actx.lineWidth = 24;
  actx.strokeRect(border, border, w - border * 2, h - border * 2);

  actx.save();
  actx.strokeStyle = '#14171a';
  actx.lineWidth = 20;
  actx.setLineDash([28, 28]);
  actx.strokeRect(border, border, w - border * 2, h - border * 2);
  actx.restore();

  // Inner deck safety border line
  actx.strokeStyle = 'rgba(235, 242, 248, 0.72)';
  actx.lineWidth = 6;
  actx.strokeRect(border + 34, border + 34, w - (border + 34) * 2, h - (border + 34) * 2);

  // Center landing target X / Circle / APOGEE insignia
  const cx = w / 2;
  const cy = h / 2;

  actx.strokeStyle = 'rgba(244, 247, 250, 0.88)';
  actx.lineWidth = 18;
  actx.beginPath();
  actx.arc(cx, cy, 295, 0, Math.PI * 2);
  actx.stroke();

  actx.strokeStyle = 'rgba(255, 132, 46, 0.92)';
  actx.lineWidth = 14;
  actx.beginPath();
  actx.arc(cx, cy, 195, 0, Math.PI * 2);
  actx.stroke();

  // Crosshair ticks
  actx.strokeStyle = 'rgba(244, 247, 250, 0.82)';
  actx.lineWidth = 12;
  for (let a = 0; a < 4; a++) {
    const ang = (a * Math.PI) / 2;
    actx.beginPath();
    actx.moveTo(cx + Math.cos(ang) * 120, cy + Math.sin(ang) * 120);
    actx.lineTo(cx + Math.cos(ang) * 345, cy + Math.sin(ang) * 345);
    actx.stroke();
  }

  // Stylized A-X centerpiece
  actx.strokeStyle = 'rgba(255, 246, 232, 0.92)';
  actx.lineWidth = 20;
  actx.beginPath();
  actx.moveTo(cx - 64, cy + 72);
  actx.lineTo(cx, cy - 82);
  actx.lineTo(cx + 64, cy + 72);
  actx.moveTo(cx - 38, cy + 14);
  actx.lineTo(cx + 38, cy + 14);
  actx.stroke();

  // Stencil deck lettering
  actx.fillStyle = 'rgba(240, 246, 252, 0.88)';
  actx.font = '800 54px "Segoe UI", Arial, sans-serif';
  actx.textAlign = 'center';
  actx.textBaseline = 'middle';
  actx.fillText('APOGEE ASDS-01', cx, 132);
  actx.font = '700 32px ui-monospace, Consolas, monospace';
  actx.fillStyle = 'rgba(232, 170, 36, 0.90)';
  actx.fillText('AUTONOMOUS RECOVERY BARGE', cx, h - 122);

  // Heavy central rocket exhaust scorch mark
  const scorch = actx.createRadialGradient(cx, cy, 14, cx, cy, 270);
  scorch.addColorStop(0, 'rgba(10, 10, 10, 0.82)');
  scorch.addColorStop(0.35, 'rgba(18, 17, 16, 0.54)');
  scorch.addColorStop(0.7, 'rgba(30, 26, 24, 0.22)');
  scorch.addColorStop(1, 'rgba(30, 26, 24, 0)');
  actx.fillStyle = scorch;
  actx.fillRect(0, 0, w, h);

  droneshipDeckCache = {
    map: configureTexture(albedo, { srgb: true }),
    bumpMap: configureTexture(bump),
    roughnessMap: configureTexture(rough)
  };
  return droneshipDeckCache;
}

let earthGlobeCache = null;

export function createEarthGlobeTexture() {
  if (!HAS_DOM) return null;
  if (earthGlobeCache) return earthGlobeCache;

  const w = 512;
  const h = 256;
  const c = makeCanvas(w, h);
  const ctx = c.getContext('2d');
  const rand = mulberry32(1969);

  // Deep space-view ocean gradient
  const grad = ctx.createLinearGradient(0, 0, 0, h);
  grad.addColorStop(0.0, '#d8e8f8');
  grad.addColorStop(0.12, '#1d5ca8');
  grad.addColorStop(0.5, '#0f4288');
  grad.addColorStop(0.88, '#1b549c');
  grad.addColorStop(1.0, '#d8e8f8');
  ctx.fillStyle = grad;
  ctx.fillRect(0, 0, w, h);

  // Continents
  for (let i = 0; i < 38; i++) {
    const cx = rand() * w;
    const cy = 36 + rand() * (h - 72);
    const rx = 14 + rand() * 52;
    const ry = 10 + rand() * 34;
    ctx.fillStyle = rand() > 0.35 ? 'rgba(62, 128, 76, 0.82)' : 'rgba(164, 142, 98, 0.78)';
    ctx.beginPath();
    ctx.ellipse(cx, cy, rx, ry, (rand() - 0.5) * 1.2, 0, Math.PI * 2);
    ctx.fill();
  }

  // Swirling white cloud bands
  for (let i = 0; i < 85; i++) {
    const cx = rand() * w;
    const cy = 18 + rand() * (h - 36);
    const rx = 16 + rand() * 74;
    const ry = 4 + rand() * 14;
    ctx.fillStyle = `rgba(246, 251, 255, ${0.22 + rand() * 0.45})`;
    ctx.beginPath();
    ctx.ellipse(cx, cy, rx, ry, (rand() - 0.5) * 0.35, 0, Math.PI * 2);
    ctx.fill();
  }

  earthGlobeCache = configureTexture(c, { srgb: true });
  return earthGlobeCache;
}

export function createEnvironmentMap(renderer, planet = 'earth', timeOfDay = 'day') {
  if (!renderer || typeof renderer.getContext !== 'function') return null;
  const pmrem = new PMREMGenerator(renderer);
  pmrem.compileEquirectangularShader();

  const envScene = new Scene();
  let topColor = planet === 'mars' ? 0xc27b56 : planet === 'moon' ? 0x090b10 : 0x4b7cb8;
  let botColor = planet === 'mars' ? 0x5c3420 : planet === 'moon' ? 0x26282c : 0x3b4139;
  let sunCol = planet === 'mars' ? 0xffe4c4 : 0xfff8eb;
  let sunPos = [22, 24, 12];
  let bounceCol = planet === 'mars' ? 0xd99b70 : planet === 'moon' ? 0x565b66 : 0xa9c8e8;
  let hemiInt = 2.0;
  let keyInt = 3.0;

  if (timeOfDay === 'golden' && planet !== 'moon') {
    topColor = planet === 'mars' ? 0x3c1d18 : 0x26355a;
    botColor = planet === 'mars' ? 0x4e2718 : 0x382820;
    sunCol = 0xff9a44;
    sunPos = [32, 6.5, 16];
    bounceCol = 0xffb46e;
    hemiInt = 1.65;
    keyInt = 3.4;
  } else if (timeOfDay === 'night') {
    topColor = 0x070d1a;
    botColor = 0x101824;
    sunCol = 0x7ea2d4;
    sunPos = [-20, 22, -14];
    bounceCol = 0xffb978;
    hemiInt = 0.85;
    keyInt = 1.25;
  }

  envScene.background = new Color(topColor);

  const dome = new Mesh(
    new SphereGeometry(40, 24, 16),
    new MeshBasicMaterial({ color: topColor, side: BackSide })
  );
  envScene.add(dome);

  const sunBall = new Mesh(
    new SphereGeometry(5.5, 16, 12),
    new MeshBasicMaterial({ color: sunCol })
  );
  sunBall.position.set(sunPos[0], sunPos[1], sunPos[2]);
  envScene.add(sunBall);

  const horizonBounce = new Mesh(
    new SphereGeometry(4.8, 12, 8),
    new MeshBasicMaterial({ color: bounceCol })
  );
  horizonBounce.position.set(-24, 8, -14);
  envScene.add(horizonBounce);

  envScene.add(new HemisphereLight(topColor, botColor, hemiInt));
  const key = new DirectionalLight(sunCol, keyInt);
  key.position.set(sunPos[0] * 0.8, sunPos[1] * 0.8, sunPos[2] * 0.8);
  envScene.add(key);

  const rt = pmrem.fromScene(envScene, 0.035);
  pmrem.dispose();
  dome.geometry.dispose();
  dome.material.dispose();
  sunBall.geometry.dispose();
  sunBall.material.dispose();
  horizonBounce.geometry.dispose();
  horizonBounce.material.dispose();
  return rt.texture;
}
