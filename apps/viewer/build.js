import { copyFile, mkdir, readdir } from 'node:fs/promises';
import path from 'node:path';

// Static ES modules. Ship the recorded simulation, shared @apogee/ui, and locked local dependencies.
await mkdir('dist/renderers', { recursive: true });
await mkdir('dist/ui', { recursive: true });

const files = {
  'pid-debug-v1.json': 'pid-debug-v1.json',
  'realistic-demo-v2.json': 'realistic-demo-v2.json',
  'node_modules/three/LICENSE': 'three-LICENSE.txt',
  'node_modules/three/build/three.module.js': 'three.module.js',
  'node_modules/three/build/three.core.js': 'three.core.js',
  'node_modules/three/examples/jsm/controls/OrbitControls.js': 'OrbitControls.js',
  'node_modules/three/examples/jsm/renderers/SVGRenderer.js': 'renderers/SVGRenderer.js',
  'node_modules/three/examples/jsm/renderers/Projector.js': 'renderers/Projector.js',
  '../../packages/ui/styles/tokens.css': 'ui/tokens.css'
};

const uiSrcDir = '../../packages/ui/src';
for (const entry of await readdir(uiSrcDir)) {
  if (entry.endsWith('.js')) {
    files[path.posix.join(uiSrcDir, entry)] = 'ui/' + entry;
  }
}

for (const name of ['index.html', 'style.css', 'replay.js', 'scene.js', 'main.js']) {
  files[name] = name;
}

await Promise.all(
  Object.entries(files).map(([source, target]) => copyFile(source, 'dist/' + target))
);
