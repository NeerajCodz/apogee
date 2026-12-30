import assert from 'node:assert/strict';
import { execFileSync } from 'node:child_process';
import { access, readFile, readdir } from 'node:fs/promises';
import { join, resolve } from 'node:path';
import test from 'node:test';
import { fileURLToPath } from 'node:url';

const repoRoot = resolve(fileURLToPath(new URL('../..', import.meta.url)));
const apps = ['apogee', 'wind-tunnel', 'rl-lab'];

async function exists(p) {
  try {
    await access(p);
    return true;
  } catch {
    return false;
  }
}

for (const app of apps) {
  test(`apps/${app}: build.js succeeds and bundles required runtime assets`, async () => {
    const appDir = join(repoRoot, 'apps', app);
    execFileSync(process.execPath, [join(appDir, 'build.js')], { cwd: repoRoot, stdio: 'pipe' });

    const distDir = join(appDir, 'dist');
    const required = [
      'index.html',
      'style.css',
      'main.js',
      'three.module.js',
      'three.core.js',
      'OrbitControls.js',
      'three-LICENSE.txt',
      join('renderers', 'SVGRenderer.js'),
      join('renderers', 'Projector.js'),
    ];
    for (const rel of required) {
      assert.equal(await exists(join(distDir, rel)), true, `Missing ${app}/dist/${rel}`);
    }

    const html = await readFile(join(distDir, 'index.html'), 'utf8');
    for (const route of ['/apogee/', '/wind-tunnel/', '/rl-lab/', '/viewer/']) {
      assert.match(html, new RegExp(`href="${route}"`), `Missing switcher link ${route}`);
    }

    const uiSrc = join(repoRoot, 'packages', 'ui', 'src');
    if (await exists(uiSrc)) {
      const uiFiles = (await readdir(uiSrc)).filter((f) => f.endsWith('.js'));
      for (const f of uiFiles) {
        assert.equal(await exists(join(distDir, 'ui', f)), true, `Missing @apogee/ui file ${f} in ${app}/dist/ui`);
      }
    }
  });
}
