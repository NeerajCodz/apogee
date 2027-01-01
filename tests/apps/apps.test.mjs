import assert from 'node:assert/strict';
import { execFileSync } from 'node:child_process';
import { access, readFile, readdir } from 'node:fs/promises';
import { join, resolve } from 'node:path';
import test from 'node:test';
import { fileURLToPath } from 'node:url';

const repoRoot = resolve(fileURLToPath(new URL('../..', import.meta.url)));
const apps = [
  'apogee',
  'launch-tower',
  'policy-xray',
  'vehicle-lab',
  'flight-forensics',
  'mission-planner',
  'fleet-arena',
  'wind-tunnel',
  'rl-lab',
];
const switcherRoutes = [
  '/apogee/',
  '/launch-tower/',
  '/policy-xray/',
  '/vehicle-lab/',
  '/flight-forensics/',
  '/fleet-arena/',
  '/mission-planner/',
  '/wind-tunnel/',
  '/rl-lab/',
  '/viewer/',
];

async function exists(p) {
  try {
    await access(p);
    return true;
  } catch {
    return false;
  }
}

for (const app of apps) {
  test(`apps/${app}: build.js bundles Three.js, @apogee/ui, and resolves all imports`, async () => {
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
    for (const route of switcherRoutes) {
      assert.match(html, new RegExp(`href="${route}"`), `Missing switcher link ${route}`);
    }

    const uiSrc = join(repoRoot, 'packages', 'ui', 'src');
    if (await exists(uiSrc)) {
      const uiFiles = (await readdir(uiSrc)).filter((f) => f.endsWith('.js'));
      for (const f of uiFiles) {
        assert.equal(await exists(join(distDir, 'ui', f)), true, `Missing @apogee/ui file ${f} in ${app}/dist/ui`);
      }
      assert.equal(await exists(join(distDir, 'ui', 'tokens.css')), true, `Missing tokens.css in ${app}/dist/ui`);

      // Verify every named symbol imported from '@apogee/ui' is actually exported by packages/ui/src/index.js
      const mainSrc = await readFile(join(distDir, 'main.js'), 'utf8');
      const uiIndexSrc = await readFile(join(distDir, 'ui', 'index.js'), 'utf8');
      const importMatch = mainSrc.match(/import\s*\{([^}]+)\}\s*from\s*['"]@apogee\/ui['"]/);
      assert.ok(importMatch, `apps/${app}/main.js should import directly from @apogee/ui`);
      const symbols = importMatch[1]
        .split(',')
        .map((s) => s.trim())
        .filter(Boolean);
      for (const sym of symbols) {
        assert.match(
          uiIndexSrc,
          new RegExp(`\\b${sym}\\b`),
          `Symbol "${sym}" imported in apps/${app}/main.js is not exported by @apogee/ui`,
        );
      }
    }
  });
}
