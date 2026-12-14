import { copyFile, mkdir } from 'node:fs/promises';

// Static ES modules. Ship the exact repository fixture and locked local dependencies.
await mkdir('dist/renderers', { recursive: true });
const files = {
  '../../tests/fixtures/telemetry/landing-v1.json': 'landing-v1.json',
  'node_modules/three/LICENSE': 'three-LICENSE.txt',
  'node_modules/three/build/three.module.js': 'three.module.js',
  'node_modules/three/build/three.core.js': 'three.core.js',
  'node_modules/three/examples/jsm/controls/OrbitControls.js': 'OrbitControls.js',
  'node_modules/three/examples/jsm/renderers/SVGRenderer.js': 'renderers/SVGRenderer.js',
  'node_modules/three/examples/jsm/renderers/Projector.js': 'renderers/Projector.js'
};
for (const name of ['index.html', 'style.css', 'replay.js', 'scene.js', 'main.js']) {
  files[name] = name;
}
await Promise.all(Object.entries(files).map(([source, target]) =>
  copyFile(source, 'dist/' + target)));
