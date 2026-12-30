import { ACESFilmicToneMapping, Box3, PCFSoftShadowMap, PerspectiveCamera, SRGBColorSpace, WebGLRenderer, Vector3 } from 'three';
import { OrbitControls } from './OrbitControls.js';
import { SVGRenderer } from './renderers/SVGRenderer.js';
import { atTime, recording } from './replay.js';
import { createScene } from './scene.js';

const el = id => document.getElementById(id);
const view = el('view');
const timeline = el('timeline');
const error = el('error');
const camera = new PerspectiveCamera(40, 1, 0.05, 200000);
const model = createScene();

function rendererForScreen() {
  const canvas = document.createElement('canvas');
  const context = canvas.getContext('webgl2', { antialias: true });
  if (context) {
    const renderer = new WebGLRenderer({ canvas, context, antialias: true });
    renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    renderer.shadowMap.enabled = true;
    renderer.shadowMap.type = PCFSoftShadowMap;
    renderer.toneMapping = ACESFilmicToneMapping;
    renderer.toneMappingExposure = 1.15;
    renderer.outputColorSpace = SRGBColorSpace;
    el('engine').textContent = 'Three.js · WebGL 2 PBR';
    return renderer;
  }
  // Software projection for browsers without WebGL 2.
  el('engine').textContent = 'Three.js · SVG';
  return new SVGRenderer();
}

const renderer = rendererForScreen();
model.attachRenderer(renderer);
renderer.setClearColor(0x0a1923);
view.append(renderer.domElement);
const controls = new OrbitControls(camera, renderer.domElement);
controls.minDistance = 0.5;
controls.maxDistance = 150000;
const directions = [new Vector3(1, 0, 0), new Vector3(0, 0, -1), new Vector3(0, 1, 0)];
const axes = Array.from(el('axes').children);
function render() {
  renderer.render(model.scene, camera);
  const inverse = camera.quaternion.clone().invert();
  axes.forEach((group, i) => {
    const v = directions[i].clone().applyQuaternion(inverse);
    const [line, label] = group.children;
    line.setAttribute('x2', v.x * 25);
    line.setAttribute('y2', -v.y * 25);
    label.setAttribute('x', v.x * 33);
    label.setAttribute('y', -v.y * 33);
  });
}
controls.addEventListener('change', render);

let record;
let current;
let playing = false;
let previous;
let animation;
let loadId = 0;

function home() {
  if (!record) return;
  const bounds = new Box3().expandByPoint(record.pad.position);
  for (const sample of record.frames) bounds.expandByPoint(sample.position);
  bounds.getCenter(controls.target);
  const radius = bounds.getSize(new Vector3()).length() / 2 + 1.5;
  // Reserve space below the readouts on compact portrait screens.
  const margin = view.clientWidth < 360 ? 1.15 : 1;
  const distance = margin * Math.max(10, radius * 3.2) / Math.min(1, camera.aspect);
  camera.position.set(0.55, 0.38, 0.78).setLength(Math.min(distance, 150000))
    .add(controls.target);
  controls.update();
  render();
}

function resize() {
  const w = view.clientWidth;
  const h = view.clientHeight;
  if (!w || !h) return;
  camera.aspect = w / h;
  camera.updateProjectionMatrix();
  renderer.setSize(w, h);
  home();
}

resize();
new ResizeObserver(resize).observe(view);
el('home').onclick = home;

function metres(value) {
  // Avoid displaying numerical noise from contact as negative zero.
  return Math.abs(value) < 0.0005 ? '0.000' : value.toFixed(3);
}

function show(time) {
  current = atTime(record, time);
  model.show(current);
  const { index, position, action, status } = current;
  el('x').textContent = metres(position.x);
  el('y').textContent = metres(-position.z);
  el('z').textContent = metres(position.y);
  el('status').textContent = status.replaceAll('_', ' ');
  el('time').textContent = current.time.toFixed(3) + ' s';
  el('frame').textContent = '· ' + (index + 1) + ' / ' + record.frames.length;
  el('action').textContent = 'Throttle ' + (action ? ((action[0] + 1) * 50).toFixed(1) + '%' : '—');
  const duration = record.end - record.start;
  timeline.value = duration ? (current.time - record.start) / duration * timeline.max : 0;
  timeline.setAttribute('aria-valuetext', el('time').textContent);
  el('toggle').textContent = playing ? 'Pause' : current.time === record.end ? 'Replay' : 'Play';
  render();
}

function pause() {
  playing = false;
  cancelAnimationFrame(animation);
  el('toggle').textContent = current?.time === record?.end ? 'Replay' : 'Play';
}

function tick(now) {
  const dt = Math.max(0, now - previous) / 1000;
  previous = now;
  const time = current.time + dt * Number(el('speed').value);
  if (time >= record.end) pause();
  show(time);
  if (playing) animation = requestAnimationFrame(tick);
}

el('toggle').onclick = () => {
  if (playing) return pause();
  playing = true;
  if (current.time === record.end) show(record.start);
  previous = performance.now();
  el('toggle').textContent = 'Pause';
  animation = requestAnimationFrame(tick);
};
el('reset').onclick = () => {
  pause();
  show(record.start);
};
timeline.oninput = () => {
  pause();
  const t = timeline.valueAsNumber / Number(timeline.max);
  show(t === 1 ? record.end : record.start + t * (record.end - record.start));
};

async function load(file) {
  pause();
  error.hidden = true;
  const id = ++loadId;
  try {
    let data;
    if (file) {
      if (file.size > 16 * 1024 * 1024) throw new Error('Select a recording under 16 MiB.');
      data = JSON.parse(await file.text());
    } else {
      const response = await fetch('./pid-debug-v1.json');
      if (!response.ok) throw new Error('Cannot load the sample. Select a local JSON recording.');
      data = await response.json();
    }
    if (id !== loadId) return;
    const next = recording(data);
    pause();
    record = next;
    model.load(record);
    el('name').textContent = file?.name ?? 'Debug · Seed 42';
    el('type').textContent = file ? 'Local recording · v1' : 'Simulated PID · v1';
    el('speed').value = '1';
    el('toggle').disabled = timeline.disabled = record.frames.length === 1;
    el('reset').disabled = el('home').disabled = false;
    home();
    show(record.start);
  } catch (reason) {
    if (id !== loadId) return;
    el('message').textContent = 'Could not open replay. ' + reason.message;
    error.hidden = false;
    if (!record) {
      el('name').textContent = 'No recording';
      el('status').textContent = 'Unavailable';
    }
  }
}

el('dismiss').onclick = () => { error.hidden = true; };
el('open').disabled = false;
el('open').onclick = () => el('file').click();
el('file').onchange = () => {
  const [file] = el('file').files;
  el('file').value = '';
  if (file) load(file);
};
load();
