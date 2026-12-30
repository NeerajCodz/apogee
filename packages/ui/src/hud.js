// Reusable APOGEE Telemetry HUD, Engineering SVG Charts & Multi-App Switcher

const SVG_NS = 'http://www.w3.org/2000/svg';

export const APP_CATALOG = [
  { id: 'apogee', label: 'APOGEE Sim', serverPath: '/apogee/', staticPath: '../apogee/dist/index.html' },
  { id: 'fleet-arena', label: 'Fleet Arena', serverPath: '/fleet-arena/', staticPath: '../fleet-arena/dist/index.html' },
  { id: 'mission-planner', label: 'Mission Planner', serverPath: '/mission-planner/', staticPath: '../mission-planner/dist/index.html' },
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

export { SVG_NS };
