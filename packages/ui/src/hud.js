// Reusable APOGEE Telemetry HUD, Engineering SVG Charts & Multi-App Switcher

const SVG_NS = 'http://www.w3.org/2000/svg';

export const APP_CATALOG = [
  { id: 'apogee', label: 'APOGEE', serverPath: '/apogee/', staticPath: '../apogee/dist/index.html' },
  { id: 'launch-tower', label: 'Tower & Launch', serverPath: '/launch-tower/', staticPath: '../launch-tower/dist/index.html' },
  { id: 'policy-xray', label: 'Policy X-Ray', serverPath: '/policy-xray/', staticPath: '../policy-xray/dist/index.html' },
  { id: 'vehicle-lab', label: 'Vehicle Lab', serverPath: '/vehicle-lab/', staticPath: '../vehicle-lab/dist/index.html' },
  { id: 'flight-forensics', label: 'Forensics', serverPath: '/flight-forensics/', staticPath: '../flight-forensics/dist/index.html' },
  { id: 'fleet-arena', label: 'Fleet Arena', serverPath: '/fleet-arena/', staticPath: '../fleet-arena/dist/index.html' },
  { id: 'mission-planner', label: 'Planner', serverPath: '/mission-planner/', staticPath: '../mission-planner/dist/index.html' },
  { id: 'wind-tunnel', label: 'Wind Tunnel', serverPath: '/wind-tunnel/', staticPath: '../wind-tunnel/dist/index.html' },
  { id: 'rl-lab', label: 'RL Lab', serverPath: '/rl-lab/', staticPath: '../rl-lab/dist/index.html' },
  { id: 'viewer', label: 'Replay', serverPath: '/viewer/', staticPath: '../viewer/dist/index.html' }
];

export function resolveAppHref(appEntry) {
  if (typeof window === 'undefined') return appEntry.serverPath;
  const proto = window.location?.protocol ?? 'http:';
  const path = window.location?.pathname ?? '/';
  if (proto === 'file:' || path.includes('/dist/')) {
    return appEntry.staticPath;
  }
  return appEntry.serverPath;
}

export function createAppSwitcher(activeAppId) {
  if (typeof document === 'undefined') return null;
  const nav = document.createElement('nav');
  nav.className = 'apogee-app-switcher';
  nav.setAttribute('aria-label', 'APOGEE Applications');
  for (const app of APP_CATALOG) {
    const a = document.createElement('a');
    a.className = 'apogee-app-tab' + (app.id === activeAppId ? ' active' : '');
    a.href = resolveAppHref(app);
    a.textContent = app.label;
    if (app.id === activeAppId) a.setAttribute('aria-current', 'page');
    nav.append(a);
  }
  return nav;
}

export function formatNum(v, digits = 1, fallback = '—') {
  if (!Number.isFinite(v)) return fallback;
  const clean = Math.abs(v) < Math.pow(10, -(digits + 1)) ? 0 : v;
  return clean.toFixed(digits);
}

export function renderSparkline(svgEl, values, {
  color = '#3fd8f4',
  fill = 'rgba(63, 216, 244, 0.14)',
  min = null,
  max = null
} = {}) {
  if (!svgEl || !Array.isArray(values) || values.length < 2) return;
  const w = 160;
  const h = 38;
  const lo = min !== null ? min : Math.min(...values);
  const hi = max !== null ? max : Math.max(...values);
  const span = Math.max(1e-6, hi - lo);

  const pts = values.map((v, i) => {
    const x = (i / (values.length - 1)) * w;
    const y = h - 3 - ((v - lo) / span) * (h - 6);
    return `${x.toFixed(1)},${y.toFixed(1)}`;
  });

  svgEl.setAttribute('viewBox', `0 0 ${w} ${h}`);
  svgEl.innerHTML =
    `<polygon points="0,${h} ${pts.join(' ')} ${w},${h}" fill="${fill}"/>` +
    `<polyline points="${pts.join(' ')}" fill="none" stroke="${color}" stroke-width="1.8" stroke-linejoin="round"/>`;
}

export function renderPolarChart(svgEl, polarSweep, currentAoADeg = 0) {
  if (!svgEl || !Array.isArray(polarSweep) || polarSweep.length < 2) return;
  const w = 320;
  const h = 150;
  const padL = 34;
  const padR = 12;
  const padT = 14;
  const padB = 24;
  const pw = w - padL - padR;
  const ph = h - padT - padB;

  const minA = polarSweep[0].aoa_deg;
  const maxA = polarSweep.at(-1).aoa_deg;
  const maxVal = Math.max(1.5, ...polarSweep.map(p => Math.max(Math.abs(p.cd), Math.abs(p.cl))));

  const xOf = deg => padL + ((deg - minA) / Math.max(1, maxA - minA)) * pw;
  const yOf = val => padT + ph * 0.5 - (val / maxVal) * (ph * 0.45);

  const cdPts = polarSweep.map(p => `${xOf(p.aoa_deg).toFixed(1)},${yOf(p.cd).toFixed(1)}`).join(' ');
  const clPts = polarSweep.map(p => `${xOf(p.aoa_deg).toFixed(1)},${yOf(p.cl).toFixed(1)}`).join(' ');
  const cx = xOf(currentAoADeg).toFixed(1);
  const zeroY = yOf(0).toFixed(1);

  svgEl.setAttribute('viewBox', `0 0 ${w} ${h}`);
  svgEl.innerHTML = `
    <line x1="${padL}" y1="${zeroY}" x2="${w - padR}" y2="${zeroY}" stroke="#284154" stroke-width="1"/>
    <line x1="${xOf(0).toFixed(1)}" y1="${padT}" x2="${xOf(0).toFixed(1)}" y2="${h - padB}" stroke="#284154" stroke-dasharray="3,3"/>
    <line x1="${cx}" y1="${padT}" x2="${cx}" y2="${h - padB}" stroke="#ffb838" stroke-width="1.3" stroke-dasharray="4,2"/>
    <polyline points="${cdPts}" fill="none" stroke="#2ee6a6" stroke-width="2"/>
    <polyline points="${clPts}" fill="none" stroke="#3fd8f4" stroke-width="2"/>
    <text x="${padL}" y="11" fill="#2ee6a6" font-size="10" font-family="monospace">Cd (Drag)</text>
    <text x="${padL + 68}" y="11" fill="#3fd8f4" font-size="10" font-family="monospace">Cl (Lift)</text>
    <text x="${w - padR}" y="${h - 6}" text-anchor="end" fill="#8ea6b8" font-size="10" font-family="monospace">AoA ${currentAoADeg.toFixed(1)}°</text>
  `;
}

export function renderPadBullseye(svgEl, points = [], radiusM = 15) {
  if (!svgEl) return;
  const sz = 200;
  const c = sz / 2;
  const rMax = 84;
  const scale = rMax / Math.max(1, radiusM);

  const circles = [1.0, 0.66, 0.33].map((f, idx) =>
    `<circle cx="${c}" cy="${c}" r="${(rMax * f).toFixed(1)}" fill="none" stroke="${idx === 2 ? '#ff7a3d' : '#294257'}" stroke-width="${idx === 2 ? 1.5 : 1}"/>`
  ).join('');

  const dots = points.map(pt => {
    const px = c + Math.max(-rMax, Math.min(rMax, (pt.x || 0) * scale));
    const py = c - Math.max(-rMax, Math.min(rMax, (pt.y || 0) * scale));
    const col = pt.outcome === 'landed' ? '#38e0a8' : pt.outcome === 'crashed' ? '#ff5647' : '#ffb838';
    return `<circle cx="${px.toFixed(1)}" cy="${py.toFixed(1)}" r="4.2" fill="${col}" fill-opacity="0.9" stroke="#060b12" stroke-width="1"/>`;
  }).join('');

  svgEl.setAttribute('viewBox', `0 0 ${sz} ${sz}`);
  svgEl.innerHTML = `
    <circle cx="${c}" cy="${c}" r="${rMax}" fill="#0a141f"/>
    ${circles}
    <line x1="${c - rMax}" y1="${c}" x2="${c + rMax}" y2="${c}" stroke="#203447" stroke-width="1"/>
    <line x1="${c}" y1="${c - rMax}" x2="${c}" y2="${c + rMax}" stroke="#203447" stroke-width="1"/>
    ${dots}
    <text x="${sz - 6}" y="${sz - 6}" text-anchor="end" fill="#8ea6b8" font-size="9.5" font-family="monospace">R=${radiusM}m</text>
  `;
}

export function renderDonutChart(svgEl, segments = [], {
  centerLabel = '',
  centerSub = ''
} = {}) {
  if (!svgEl) return;
  const w = 264;
  const h = 156;
  const cx = 64;
  const cy = 78;
  const r = 46;
  const strokeW = 17;
  const circ = 2 * Math.PI * r;
  const valid = segments.filter(s => (Number(s.value) || 0) > 0);
  const total = valid.reduce((acc, s) => acc + Number(s.value), 0) || 1;

  let accFrac = 0;
  const arcs = valid.map(s => {
    const frac = Number(s.value) / total;
    const dashLen = Math.max(0.5, frac * circ - 1.2);
    const offset = -accFrac * circ;
    accFrac += frac;
    return `<circle cx="${cx}" cy="${cy}" r="${r}" fill="none" stroke="${s.color || '#3fd8f4'}" stroke-width="${strokeW}" stroke-dasharray="${dashLen.toFixed(2)} ${circ.toFixed(2)}" stroke-dashoffset="${offset.toFixed(2)}" transform="rotate(-90 ${cx} ${cy})"/>`;
  }).join('');

  const legend = valid.slice(0, 7).map((s, idx) => {
    const y = 20 + idx * 20;
    const pct = ((Number(s.value) / total) * 100).toFixed(0);
    return `<g transform="translate(128,${y})">
      <rect x="0" y="-7" width="8" height="8" rx="2" fill="${s.color || '#3fd8f4'}"/>
      <text x="12" y="0" fill="#bfd0de" font-size="9.5" font-family="monospace">${s.label}</text>
      <text x="130" y="0" text-anchor="end" fill="#eef5fa" font-size="9.5" font-family="monospace">${pct}%</text>
    </g>`;
  }).join('');

  svgEl.setAttribute('viewBox', `0 0 ${w} ${h}`);
  svgEl.innerHTML = `
    <circle cx="${cx}" cy="${cy}" r="${r}" fill="none" stroke="#132232" stroke-width="${strokeW}"/>
    ${arcs}
    <text x="${cx}" y="${cy - 2}" text-anchor="middle" fill="#eef5fa" font-size="13" font-weight="700" font-family="monospace">${centerLabel}</text>
    <text x="${cx}" y="${cy + 13}" text-anchor="middle" fill="#8ea6b8" font-size="8.5" font-family="monospace">${centerSub}</text>
    ${legend}
  `;
}

export function renderDeltaVWaterfall(svgEl, dv = {}) {
  if (!svgEl) return;
  const total = Math.max(1, Number(dv.total_expended_mps ?? dv.total_mps ?? 0));
  const grav = Math.max(0, Number(dv.gravity_loss_mps ?? 0));
  const drag = Math.max(0, Number(dv.drag_loss_mps ?? 0));
  const steer = Math.max(0, Number(dv.steering_loss_mps ?? 0));
  const net = Math.max(0, Number(dv.net_velocity_change_mps ?? Math.max(0, total - grav - drag - steer)));

  const w = 360;
  const h = 158;
  const padL = 38;
  const padR = 14;
  const padT = 18;
  const padB = 28;
  const pw = w - padL - padR;
  const ph = h - padT - padB;
  const maxVal = Math.max(total * 1.12, grav + drag + steer + net, 10);
  const yOf = v => padT + ph - (Math.max(0, v) / maxVal) * ph;

  const bars = [
    { label: 'TOTAL Δv', start: 0, end: total, val: total, color: '#3fd8f4' },
    { label: 'GRAVITY', start: Math.max(0, total - grav), end: total, val: -grav, color: '#ff7a3d' },
    { label: 'AERO DRAG', start: Math.max(0, total - grav - drag), end: Math.max(0, total - grav), val: -drag, color: '#ffb838' },
    { label: 'STEERING', start: Math.max(0, total - grav - drag - steer), end: Math.max(0, total - grav - drag), val: -steer, color: '#9b8aff' },
    { label: 'NET Δv', start: 0, end: net, val: net, color: '#38e0a8' }
  ];

  const colW = pw / bars.length;
  const barW = colW * 0.58;
  const grid = [0.25, 0.5, 0.75, 1.0].map(f => {
    const gy = (padT + ph * (1 - f)).toFixed(1);
    const gv = Math.round(maxVal * f);
    return `<line x1="${padL}" y1="${gy}" x2="${w - padR}" y2="${gy}" stroke="#1a2c3d" stroke-dasharray="3,3"/>
      <text x="${padL - 5}" y="${Number(gy) + 3}" text-anchor="end" fill="#6f8799" font-size="8.5" font-family="monospace">${gv}</text>`;
  }).join('');

  const barSvg = bars.map((b, i) => {
    const x = padL + i * colW + (colW - barW) * 0.5;
    const yTop = yOf(Math.max(b.start, b.end));
    const yBot = yOf(Math.min(b.start, b.end));
    const bh = Math.max(2, yBot - yTop);
    const txt = b.val < 0 ? `${b.val.toFixed(0)}` : `${b.val.toFixed(0)}`;
    const conn = i > 0 && i < bars.length - 1
      ? `<line x1="${(x - (colW - barW)).toFixed(1)}" y1="${yTop.toFixed(1)}" x2="${x.toFixed(1)}" y2="${yTop.toFixed(1)}" stroke="#314b61" stroke-dasharray="2,2"/>`
      : '';
    return `${conn}
      <rect x="${x.toFixed(1)}" y="${yTop.toFixed(1)}" width="${barW.toFixed(1)}" height="${bh.toFixed(1)}" rx="3" fill="${b.color}" fill-opacity="0.88"/>
      <text x="${(x + barW * 0.5).toFixed(1)}" y="${(yTop - 4).toFixed(1)}" text-anchor="middle" fill="#eef5fa" font-size="9.5" font-weight="600" font-family="monospace">${txt}</text>
      <text x="${(x + barW * 0.5).toFixed(1)}" y="${h - 10}" text-anchor="middle" fill="#8ea6b8" font-size="8.5" font-family="monospace">${b.label}</text>`;
  }).join('');

  svgEl.setAttribute('viewBox', `0 0 ${w} ${h}`);
  svgEl.innerHTML = `
    ${grid}
    <line x1="${padL}" y1="${padT + ph}" x2="${w - padR}" y2="${padT + ph}" stroke="#2b4358"/>
    ${barSvg}
    <text x="${padL}" y="11" fill="#8ea6b8" font-size="8.5" font-family="monospace">m/s</text>
  `;
}

export function renderMonteCarloEllipse(svgEl, mcResult = {}, {
  radiusM = null,
  selectedIndex = -1
} = {}) {
  if (!svgEl) return;
  const runs = Array.isArray(mcResult.runs)
    ? mcResult.runs
    : Array.isArray(mcResult.trials)
      ? mcResult.trials
      : [];
  const cep50 = Number(mcResult.cep50_m ?? 0);
  const cep90 = Number(mcResult.cep90_m ?? 0);
  const ell = mcResult.error_ellipse_95 ?? {};
  const meanX = Number(ell.mean_xy_m?.[0] ?? 0);
  const meanY = Number(ell.mean_xy_m?.[1] ?? 0);
  const semiA = Number(ell.semi_major_m ?? 0);
  const semiB = Number(ell.semi_minor_m ?? 0);
  const angleRad = Number(ell.angle_rad ?? 0);

  const maxPt = runs.reduce((m, r) => Math.max(m, Math.hypot(r.x_m || 0, r.y_m || 0)), 4);
  const padR = radiusM ?? Math.max(12, Math.ceil(Math.max(maxPt, cep90, semiA + Math.hypot(meanX, meanY)) * 1.18));

  const sz = 280;
  const c = sz / 2;
  const rMax = 118;
  const scale = rMax / Math.max(1, padR);

  const gridRings = [1.0, 0.66, 0.33].map((f, idx) =>
    `<circle cx="${c}" cy="${c}" r="${(rMax * f).toFixed(1)}" fill="none" stroke="${idx === 2 ? '#2f516c' : '#1b3042'}" stroke-width="1"/>`
  ).join('');

  // Landing pad physical 10m marker
  const padZoneR = Math.min(rMax, 10 * scale);
  const padRing = `<circle cx="${c}" cy="${c}" r="${padZoneR.toFixed(1)}" fill="rgba(56,224,168,0.05)" stroke="#2f6c5a" stroke-width="1.2"/>`;

  const cep50Svg = cep50 > 0
    ? `<circle cx="${c}" cy="${c}" r="${Math.min(rMax, cep50 * scale).toFixed(1)}" fill="none" stroke="#3fd8f4" stroke-width="1.4" stroke-dasharray="4,3"/>`
    : '';
  const cep90Svg = cep90 > 0
    ? `<circle cx="${c}" cy="${c}" r="${Math.min(rMax, cep90 * scale).toFixed(1)}" fill="none" stroke="#ffb838" stroke-width="1.4" stroke-dasharray="6,3"/>`
    : '';

  const mx = c + meanX * scale;
  const my = c - meanY * scale;
  const angleDeg = (-angleRad * 180) / Math.PI;
  const ellSvg = semiA > 0.05 && semiB > 0.05
    ? `<ellipse cx="${mx.toFixed(1)}" cy="${my.toFixed(1)}" rx="${Math.min(rMax, semiA * scale).toFixed(1)}" ry="${Math.min(rMax, semiB * scale).toFixed(1)}" transform="rotate(${angleDeg.toFixed(1)} ${mx.toFixed(1)} ${my.toFixed(1)})" fill="rgba(155,138,255,0.14)" stroke="#9b8aff" stroke-width="1.7"/>
       <path d="M${(mx - 4).toFixed(1)},${my.toFixed(1)} L${(mx + 4).toFixed(1)},${my.toFixed(1)} M${mx.toFixed(1)},${(my - 4).toFixed(1)} L${mx.toFixed(1)},${(my + 4).toFixed(1)}" stroke="#eef5fa" stroke-width="1.4"/>`
    : '';

  const dots = runs.map((pt, idx) => {
    const px = c + Math.max(-rMax, Math.min(rMax, (pt.x_m || 0) * scale));
    const py = c - Math.max(-rMax, Math.min(rMax, (pt.y_m || 0) * scale));
    const col = pt.outcome === 'landed' ? '#38e0a8' : pt.outcome === 'crashed' ? '#ff5647' : '#ffb838';
    const isSel = idx === selectedIndex;
    return `<circle class="mc-dot" data-run-idx="${idx}" cx="${px.toFixed(1)}" cy="${py.toFixed(1)}" r="${isSel ? 6.2 : 4.2}" fill="${col}" fill-opacity="0.92" stroke="${isSel ? '#ffffff' : '#060b12'}" stroke-width="${isSel ? 2 : 1}" style="cursor:pointer"/>`;
  }).join('');

  svgEl.setAttribute('viewBox', `0 0 ${sz} ${sz}`);
  svgEl.innerHTML = `
    <circle cx="${c}" cy="${c}" r="${rMax}" fill="#071019" stroke="#22384c"/>
    ${gridRings}
    ${padRing}
    <line x1="${c - rMax}" y1="${c}" x2="${c + rMax}" y2="${c}" stroke="#192c3d"/>
    <line x1="${c}" y1="${c - rMax}" x2="${c}" y2="${c + rMax}" stroke="#192c3d"/>
    ${cep90Svg}
    ${cep50Svg}
    ${ellSvg}
    ${dots}
    <text x="10" y="16" fill="#3fd8f4" font-size="9.5" font-family="monospace">CEP50 ${cep50.toFixed(2)}m</text>
    <text x="10" y="29" fill="#ffb838" font-size="9.5" font-family="monospace">CEP90 ${cep90.toFixed(2)}m</text>
    <text x="${sz - 8}" y="16" text-anchor="end" fill="#9b8aff" font-size="9.5" font-family="monospace">95% Ell</text>
    <text x="${sz - 8}" y="${sz - 8}" text-anchor="end" fill="#8ea6b8" font-size="9.5" font-family="monospace">R=${padR.toFixed(0)}m</text>
  `;
}

export function renderStripChart(svgEl, seriesList = [], {
  times = [],
  currentTimeS = null,
  anomalies = [],
  unit = ''
} = {}) {
  if (!svgEl || !Array.isArray(seriesList) || seriesList.length === 0) return;
  const w = 380;
  const h = 92;
  const padL = 36;
  const padR = 10;
  const padT = 16;
  const padB = 18;
  const pw = w - padL - padR;
  const ph = h - padT - padB;

  const allVals = seriesList.flatMap(s => s.values || []).filter(Number.isFinite);
  if (allVals.length < 2) {
    svgEl.innerHTML = '';
    return;
  }
  let lo = Math.min(...allVals);
  let hi = Math.max(...allVals);
  if (Math.abs(hi - lo) < 1e-4) {
    lo -= 1;
    hi += 1;
  }
  const t0 = times.length ? times[0] : 0;
  const t1 = times.length > 1 ? times[times.length - 1] : Math.max(1, (seriesList[0].values?.length || 2) - 1);
  const tSpan = Math.max(1e-4, t1 - t0);

  const xAt = (idx, len) => {
    if (times.length === len) return padL + ((times[idx] - t0) / tSpan) * pw;
    return padL + (idx / Math.max(1, len - 1)) * pw;
  };
  const yAt = v => padT + ph - ((v - lo) / (hi - lo)) * ph;

  const grid = [0, 0.5, 1].map(f => {
    const gy = padT + ph * (1 - f);
    const val = lo + (hi - lo) * f;
    return `<line x1="${padL}" y1="${gy.toFixed(1)}" x2="${w - padR}" y2="${gy.toFixed(1)}" stroke="#162838" stroke-dasharray="2,3"/>
      <text x="${padL - 4}" y="${(gy + 3).toFixed(1)}" text-anchor="end" fill="#6f8799" font-size="8" font-family="monospace">${val.toFixed(Math.abs(hi - lo) > 20 ? 0 : 1)}</text>`;
  }).join('');

  const anomSvg = (anomalies || []).map(a => {
    const t = Number(a.time_s);
    if (!Number.isFinite(t)) return '';
    const ax = padL + Math.max(0, Math.min(1, (t - t0) / tSpan)) * pw;
    return `<line x1="${ax.toFixed(1)}" y1="${padT}" x2="${ax.toFixed(1)}" y2="${padT + ph}" stroke="#ff5647" stroke-width="1" stroke-dasharray="2,2" opacity="0.75"/>`;
  }).join('');

  const paths = seriesList.map(s => {
    const vals = s.values || [];
    const pts = vals.map((v, i) => `${xAt(i, vals.length).toFixed(1)},${yAt(v).toFixed(1)}`).join(' ');
    return `<polyline points="${pts}" fill="none" stroke="${s.color || '#3fd8f4'}" stroke-width="1.65" stroke-linejoin="round"/>`;
  }).join('');

  const legend = seriesList.map((s, idx) =>
    `<text x="${padL + idx * 102}" y="11" fill="${s.color || '#3fd8f4'}" font-size="8.8" font-family="monospace">${s.label || ''}</text>`
  ).join('');

  let cursorSvg = '';
  if (Number.isFinite(currentTimeS)) {
    const cx = padL + Math.max(0, Math.min(1, (currentTimeS - t0) / tSpan)) * pw;
    cursorSvg = `<line x1="${cx.toFixed(1)}" y1="${padT}" x2="${cx.toFixed(1)}" y2="${padT + ph}" stroke="#eef5fa" stroke-width="1.2" opacity="0.85"/>`;
  }

  svgEl.setAttribute('viewBox', `0 0 ${w} ${h}`);
  svgEl.innerHTML = `
    ${grid}
    ${anomSvg}
    ${paths}
    ${cursorSvg}
    ${legend}
    <text x="${w - padR}" y="11" text-anchor="end" fill="#6f8799" font-size="8.5" font-family="monospace">${unit}</text>
    <text x="${padL}" y="${h - 4}" fill="#6f8799" font-size="8" font-family="monospace">${t0.toFixed(1)}s</text>
    <text x="${w - padR}" y="${h - 4}" text-anchor="end" fill="#6f8799" font-size="8" font-family="monospace">${t1.toFixed(1)}s</text>
  `;
}

// ============================================================================
// PHASE 4 NEURAL POLICY X-RAY & RL ZOO OOD SVG RENDERERS
// ============================================================================

const DEFAULT_OBS_SHORT = [
  'Px', 'Py', 'Pz', 'Vx', 'Vy', 'Vz',
  'Qw', 'Qx', 'Qy', 'Qz', 'Wx', 'Wy', 'Wz',
  'Fuel', 'CoM', 'Wx_w', 'Wy_w', 'Wz_w',
  'GmbP', 'GmbY', 'DynQ', 'AGL'
];

const DEFAULT_ACT_LABELS = ['Throttle', 'Gimbal P', 'Gimbal Y', 'RCS Roll'];

function downsampleArray(arr, targetLen) {
  if (!Array.isArray(arr) || arr.length === 0) {
    return new Array(targetLen).fill(0);
  }
  if (arr.length <= targetLen) {
    const out = arr.slice();
    while (out.length < targetLen) out.push(0);
    return out;
  }
  const out = [];
  const step = arr.length / targetLen;
  for (let i = 0; i < targetLen; i++) {
    const start = Math.floor(i * step);
    const end = Math.max(start + 1, Math.floor((i + 1) * step));
    let best = 0;
    for (let j = start; j < end && j < arr.length; j++) {
      if (Math.abs(arr[j]) > Math.abs(best)) best = arr[j];
    }
    out.push(Number(best) || 0);
  }
  return out;
}

function neuronFill(val) {
  const v = Math.max(-1, Math.min(1, Number(val) || 0));
  const mag = Math.abs(v);
  if (v >= 0) {
    const r = Math.round(24 + 39 * mag);
    const g = Math.round(70 + 160 * mag);
    const b = Math.round(92 + 152 * mag);
    return `rgb(${r},${g},${b})`;
  }
  const r = Math.round(75 + 180 * mag);
  const g = Math.round(35 + 88 * mag);
  const b = Math.round(32 + 28 * mag);
  return `rgb(${r},${g},${b})`;
}

/**
 * Animated 22 -> 16 -> 16 -> 4 MLP Neural Activation Graph colored by real neuron
 * activation & saliency/edge weight.
 */
export function renderNeuralNetworkGraph(svgEl, activations = {}, saliency = {}) {
  if (!svgEl) return;
  const w = 520;
  const h = 290;

  const inputRaw = Array.isArray(activations.input)
    ? activations.input
    : Array.isArray(saliency.channel_importance)
      ? saliency.channel_importance
      : new Array(22).fill(0);
  const h0Raw = activations.layer_0_top16 ?? activations.layer_0 ?? [];
  const h1Raw = activations.layer_1_top16 ?? activations.layer_1 ?? [];
  const outRaw = activations.output ?? activations.actions ?? [0, 0, 0, 0];

  const lIn = downsampleArray(inputRaw, 22);
  const lH0 = downsampleArray(h0Raw, 16);
  const lH1 = downsampleArray(h1Raw, 16);
  const lOut = downsampleArray(outRaw, 4);
  const sal = downsampleArray(saliency.channel_importance ?? saliency.saliency ?? lIn.map(Math.abs), 22);
  const maxSal = Math.max(0.05, ...sal.map(Math.abs));

  const layers = [
    { name: 'OBS (22)', x: 64, vals: lIn, r: 4.3, labels: DEFAULT_OBS_SHORT },
    { name: 'MLP H0 (64→16)', x: 196, vals: lH0, r: 5.2, labels: null },
    { name: 'MLP H1 (64→16)', x: 328, vals: lH1, r: 5.2, labels: null },
    { name: 'ACTION (4)', x: 446, vals: lOut, r: 7.4, labels: DEFAULT_ACT_LABELS }
  ];

  const topPad = 28;
  const botPad = 18;
  const usableH = h - topPad - botPad;

  const coords = layers.map(layer => {
    const n = layer.vals.length;
    return layer.vals.map((val, idx) => {
      const frac = n === 1 ? 0.5 : idx / (n - 1);
      const y = topPad + frac * usableH;
      return { x: layer.x, y, val };
    });
  });

  // Draw sparse, high-salience weighted edges so the graph stays crisp and legible
  const edges = [];
  for (let l = 0; l < layers.length - 1; l++) {
    const src = coords[l];
    const dst = coords[l + 1];
    for (let i = 0; i < src.length; i++) {
      for (let j = 0; j < dst.length; j++) {
        // Connect nearest neighbors + strongest activations so visual clutter stays clean
        const ratioDiff = Math.abs(i / Math.max(1, src.length - 1) - j / Math.max(1, dst.length - 1));
        const prod = src[i].val * dst[j].val;
        const salBoost = l === 0 ? Math.abs(sal[i]) / maxSal : 1;
        const strength = Math.abs(prod) * (0.45 + 0.55 * salBoost);
        if (ratioDiff < 0.16 || strength > 0.24 || l === 2) {
          const alpha = Math.max(0.05, Math.min(0.68, 0.08 + strength * 0.65));
          const stroke = prod >= 0 ? '#3fd8f4' : '#ff7a3d';
          const sw = 0.55 + Math.min(1.6, strength * 1.4);
          edges.push(
            `<line x1="${src[i].x.toFixed(1)}" y1="${src[i].y.toFixed(1)}" x2="${dst[j].x.toFixed(1)}" y2="${dst[j].y.toFixed(1)}" stroke="${stroke}" stroke-opacity="${alpha.toFixed(2)}" stroke-width="${sw.toFixed(2)}"/>`
          );
        }
      }
    }
  }

  // Draw neurons + labels
  const nodes = [];
  for (let l = 0; l < layers.length; l++) {
    const layer = layers[l];
    const pts = coords[l];
    nodes.push(
      `<text x="${layer.x}" y="15" text-anchor="middle" fill="#8ea6b8" font-size="9" font-weight="600" font-family="monospace">${layer.name}</text>`
    );
    for (let i = 0; i < pts.length; i++) {
      const p = pts[i];
      const fill = neuronFill(p.val);
      const isHot = Math.abs(p.val) > 0.55;
      const strokeCol = l === 0 && (Math.abs(sal[i]) / maxSal) > 0.6 ? '#ffb838' : isHot ? '#e8f7ff' : '#264157';
      nodes.push(
        `<circle cx="${p.x.toFixed(1)}" cy="${p.y.toFixed(1)}" r="${layer.r}" fill="${fill}" stroke="${strokeCol}" stroke-width="${isHot ? 1.4 : 0.9}"/>`
      );
      if (l === 0 && layer.labels) {
        nodes.push(
          `<text x="${(p.x - 9).toFixed(1)}" y="${(p.y + 3).toFixed(1)}" text-anchor="end" fill="#8ea6b8" font-size="7.5" font-family="monospace">${layer.labels[i]}</text>`
        );
      } else if (l === 3 && layer.labels) {
        nodes.push(
          `<text x="${(p.x + 12).toFixed(1)}" y="${(p.y - 1).toFixed(1)}" fill="#eef5fa" font-size="8.5" font-weight="600" font-family="monospace">${layer.labels[i]}</text>` +
          `<text x="${(p.x + 12).toFixed(1)}" y="${(p.y + 9).toFixed(1)}" fill="#3fd8f4" font-size="8" font-family="monospace">${Number(p.val).toFixed(2)}</text>`
        );
      }
    }
  }

  svgEl.setAttribute('viewBox', `0 0 ${w} ${h}`);
  svgEl.innerHTML = `
    <rect x="0" y="0" width="${w}" height="${h}" rx="6" fill="#071019"/>
    ${edges.join('')}
    ${nodes.join('')}
  `;
}

/**
 * 4 x 22 Jacobian Saliency Attribution Heatmap + Grouped Physical Importance Bars.
 */
export function renderSaliencyHeatmap(svgEl, jacobian = [], labels = DEFAULT_OBS_SHORT, {
  actionLabels = DEFAULT_ACT_LABELS,
  groupAttribution = null
} = {}) {
  if (!svgEl) return;
  const w = 520;
  const h = 216;
  const rows = 4;
  const cols = 22;

  const mat = [];
  let maxAbs = 0.05;
  for (let r = 0; r < rows; r++) {
    const row = Array.isArray(jacobian[r]) ? jacobian[r] : new Array(cols).fill(0);
    const normRow = [];
    for (let c = 0; c < cols; c++) {
      const v = Number(row[c]) || 0;
      normRow.push(v);
      if (Math.abs(v) > maxAbs) maxAbs = Math.abs(v);
    }
    mat.push(normRow);
  }

  const gridX = 64;
  const gridY = 24;
  const cellW = 19.6;
  const cellH = 22;

  const cells = [];
  for (let c = 0; c < cols; c++) {
    const rawLbl = labels[c] ?? DEFAULT_OBS_SHORT[c] ?? `s${c}`;
    const lbl = rawLbl.length > 3 ? (DEFAULT_OBS_SHORT[c] ?? rawLbl.slice(0, 3)) : rawLbl;
    const cx = gridX + c * cellW + cellW * 0.5;
    cells.push(
      `<text x="${cx.toFixed(1)}" y="${gridY - 6}" text-anchor="middle" fill="#8ea6b8" font-size="6.8" font-family="monospace">${lbl}</text>`
    );
  }

  for (let r = 0; r < rows; r++) {
    const ry = gridY + r * cellH;
    cells.push(
      `<text x="${gridX - 6}" y="${(ry + 14).toFixed(1)}" text-anchor="end" fill="#cfe0eb" font-size="8.2" font-family="monospace">${actionLabels[r] ?? `a${r}`}</text>`
    );
    for (let c = 0; c < cols; c++) {
      const v = mat[r][c] / maxAbs;
      const mag = Math.min(1, Math.abs(v));
      const fill = v >= 0
        ? `rgba(63, 216, 244, ${(0.08 + mag * 0.88).toFixed(2)})`
        : `rgba(255, 122, 61, ${(0.08 + mag * 0.88).toFixed(2)})`;
      cells.push(
        `<rect x="${(gridX + c * cellW + 1).toFixed(1)}" y="${(ry + 1).toFixed(1)}" width="${(cellW - 2).toFixed(1)}" height="${(cellH - 2).toFixed(1)}" rx="2.5" fill="${fill}" stroke="#132434" stroke-width="0.6"/>`
      );
    }
  }

  // Grouped physical importance bar chart along bottom
  const groupDefs = [
    { key: 'position', label: 'Position', cols: [0, 1, 2], color: '#3fd8f4' },
    { key: 'velocity', label: 'Velocity', cols: [3, 4, 5], color: '#38e0a8' },
    { key: 'attitude', label: 'Attitude', cols: [6, 7, 8, 9], color: '#ffb838' },
    { key: 'ang_vel', label: 'AngVel', cols: [10, 11, 12], color: '#ff7a3d' },
    { key: 'fuel_com', label: 'Fuel/CoM', cols: [13, 14], color: '#9b8aff' },
    { key: 'wind', label: 'Wind', cols: [15, 16, 17], color: '#58b8ff' },
    { key: 'gimbal_q_agl', label: 'Q/AGL', cols: [18, 19, 20, 21], color: '#f278b8' }
  ];

  const groupVals = groupDefs.map(g => {
    if (groupAttribution && Number.isFinite(Number(groupAttribution[g.key]))) {
      return Number(groupAttribution[g.key]);
    }
    let acc = 0;
    for (const c of g.cols) {
      for (let r = 0; r < rows; r++) acc += Math.abs(mat[r][c]);
    }
    return acc;
  });
  const totalG = groupVals.reduce((a, b) => a + b, 0) || 1;
  const barY = 136;
  const barW = (w - 32) / groupDefs.length;
  const bars = groupDefs.map((g, i) => {
    const pct = (groupVals[i] / totalG) * 100;
    const bx = 16 + i * barW;
    const fillW = Math.max(2, (Math.min(60, pct) / 60) * (barW - 14));
    return `
      <text x="${bx.toFixed(1)}" y="${barY}" fill="#bfd0de" font-size="8.2" font-family="monospace">${g.label}</text>
      <text x="${(bx + barW - 14).toFixed(1)}" y="${barY}" text-anchor="end" fill="#eef5fa" font-size="8.2" font-weight="600" font-family="monospace">${pct.toFixed(0)}%</text>
      <rect x="${bx.toFixed(1)}" y="${barY + 5}" width="${(barW - 14).toFixed(1)}" height="8" rx="3" fill="#0d1b28" stroke="#1b3042"/>
      <rect x="${bx.toFixed(1)}" y="${barY + 5}" width="${fillW.toFixed(1)}" height="8" rx="3" fill="${g.color}"/>
    `;
  });

  svgEl.setAttribute('viewBox', `0 0 ${w} ${h}`);
  svgEl.innerHTML = `
    <rect x="0" y="0" width="${w}" height="${h}" rx="6" fill="#071019"/>
    ${cells.join('')}
    <text x="16" y="${barY - 12}" fill="#6f8799" font-size="8" font-family="monospace">PHYSICAL CHANNEL ATTRIBUTION (|∂a/∂s| SHARE)</text>
    ${bars.join('')}
    <text x="16" y="${h - 10}" fill="#3fd8f4" font-size="8" font-family="monospace">■ +∂a/∂s</text>
    <text x="74" y="${h - 10}" fill="#ff7a3d" font-size="8" font-family="monospace">■ −∂a/∂s</text>
    <text x="${w - 16}" y="${h - 10}" text-anchor="end" fill="#6f8799" font-size="8" font-family="monospace">Peak |J| = ${maxAbs.toFixed(3)}</text>
  `;
}

/**
 * Multi-Algorithm RL Zoo OOD Stress Frontier Chart (PPO vs SAC vs TD3 vs G-FOLD/MPC)
 * across Wind, Tilt, or Planet Gravity Transfer.
 */
export function renderStressFrontierChart(svgEl, curves = {}, {
  xLabels = [],
  xTitle = 'OOD Sweep',
  yTitle = 'Landing Rate %'
} = {}) {
  if (!svgEl) return;
  const w = 440;
  const h = 176;
  const padL = 38;
  const padR = 14;
  const padT = 24;
  const padB = 30;
  const pw = w - padL - padR;
  const ph = h - padT - padB;

  const palette = {
    rl_ppo: { label: 'PPO', color: '#3fd8f4' },
    rl_sac: { label: 'SAC', color: '#38e0a8' },
    rl_td3: { label: 'TD3', color: '#ffb838' },
    gfold: { label: 'G-FOLD', color: '#9b8aff' },
    mpc: { label: 'MPC', color: '#ff7a3d' }
  };

  const seriesEntries = Object.entries(curves || {}).filter(([, arr]) => Array.isArray(arr) && arr.length > 0);
  const nPts = Math.max(2, xLabels.length, ...seriesEntries.map(([, arr]) => arr.length));
  const xAt = i => padL + (i / Math.max(1, nPts - 1)) * pw;
  const yAt = pct => padT + ph - (Math.max(0, Math.min(100, pct)) / 100) * ph;

  const grid = [0, 25, 50, 75, 100].map(pct => {
    const gy = yAt(pct).toFixed(1);
    return `
      <line x1="${padL}" y1="${gy}" x2="${w - padR}" y2="${gy}" stroke="#172a3b" stroke-dasharray="3,3"/>
      <text x="${padL - 5}" y="${Number(gy) + 3}" text-anchor="end" fill="#6f8799" font-size="8" font-family="monospace">${pct}%</text>
    `;
  }).join('');

  const xTicks = Array.from({ length: nPts }, (_, i) => {
    const lbl = xLabels[i] ?? `${i}`;
    return `<text x="${xAt(i).toFixed(1)}" y="${h - 12}" text-anchor="middle" fill="#8ea6b8" font-size="8.2" font-family="monospace">${lbl}</text>`;
  }).join('');

  const lines = [];
  const legend = [];
  seriesEntries.forEach(([key, arr], sIdx) => {
    const style = palette[key] ?? { label: key.toUpperCase(), color: '#eef5fa' };
    const vals = arr.map(v => (v <= 1.01 ? v * 100 : v));
    const pts = vals.map((v, i) => `${xAt(i).toFixed(1)},${yAt(v).toFixed(1)}`).join(' ');
    const dots = vals.map((v, i) =>
      `<circle cx="${xAt(i).toFixed(1)}" cy="${yAt(v).toFixed(1)}" r="3.1" fill="${style.color}" stroke="#060b12" stroke-width="1"/>`
    ).join('');
    lines.push(`<polyline points="${pts}" fill="none" stroke="${style.color}" stroke-width="2.1" stroke-linejoin="round"/>${dots}`);
    const lx = padL + sIdx * 54;
    legend.push(
      `<rect x="${lx}" y="7" width="7" height="3" rx="1" fill="${style.color}"/>` +
      `<text x="${lx + 10}" y="11" fill="${style.color}" font-size="8" font-weight="600" font-family="monospace">${style.label}</text>`
    );
  });

  svgEl.setAttribute('viewBox', `0 0 ${w} ${h}`);
  svgEl.innerHTML = `
    <rect x="0" y="0" width="${w}" height="${h}" rx="6" fill="#071019"/>
    ${grid}
    <line x1="${padL}" y1="${padT + ph}" x2="${w - padR}" y2="${padT + ph}" stroke="#2b4358"/>
    ${lines.join('')}
    ${legend.join('')}
    ${xTicks}
    <text x="${w - padR}" y="11" text-anchor="end" fill="#6f8799" font-size="7.5" font-family="monospace">${xTitle}</text>
  `;
}

export { SVG_NS };
