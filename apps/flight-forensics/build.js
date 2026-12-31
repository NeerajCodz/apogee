'use strict';

const { copyFile, mkdir, readdir, stat } = require('node:fs/promises');
const { join, resolve } = require('node:path');

const appDir = __dirname;
const repoRoot = resolve(appDir, '..', '..');
const distDir = join(appDir, 'dist');
const threeRoot = join(repoRoot, 'apps', 'viewer', 'node_modules', 'three');
const uiSrcDir = join(repoRoot, 'packages', 'ui', 'src');
const uiStylesDir = join(repoRoot, 'packages', 'ui', 'styles');

async function exists(p) {
  try {
    await stat(p);
    return true;
  } catch {
    return false;
  }
}

async function build() {
  await mkdir(join(distDir, 'renderers'), { recursive: true });
  await mkdir(join(distDir, 'ui'), { recursive: true });

  const copies = [
    [join(threeRoot, 'LICENSE'), join(distDir, 'three-LICENSE.txt')],
    [join(threeRoot, 'build', 'three.module.js'), join(distDir, 'three.module.js')],
    [join(threeRoot, 'build', 'three.core.js'), join(distDir, 'three.core.js')],
    [join(threeRoot, 'examples', 'jsm', 'controls', 'OrbitControls.js'), join(distDir, 'OrbitControls.js')],
    [join(threeRoot, 'examples', 'jsm', 'renderers', 'SVGRenderer.js'), join(distDir, 'renderers', 'SVGRenderer.js')],
    [join(threeRoot, 'examples', 'jsm', 'renderers', 'Projector.js'), join(distDir, 'renderers', 'Projector.js')],
    [join(appDir, 'index.html'), join(distDir, 'index.html')],
    [join(appDir, 'style.css'), join(distDir, 'style.css')],
    [join(appDir, 'main.js'), join(distDir, 'main.js')],
  ];

  if (await exists(uiSrcDir)) {
    const uiFiles = await readdir(uiSrcDir);
    for (const file of uiFiles) {
      if (file.endsWith('.js')) {
        copies.push([join(uiSrcDir, file), join(distDir, 'ui', file)]);
      }
    }
  }

  const tokensCss = join(uiStylesDir, 'tokens.css');
  if (await exists(tokensCss)) {
    copies.push([tokensCss, join(distDir, 'ui', 'tokens.css')]);
  }

  await Promise.all(copies.map(([src, dest]) => copyFile(src, dest)));
  console.log(`[flight-forensics] Built ${copies.length} files into ${distDir}`);
}

build().catch((err) => {
  console.error(err);
  process.exitCode = 1;
});
