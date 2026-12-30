import { register } from 'node:module';
import { fileURLToPath, pathToFileURL } from 'node:url';
import path from 'node:path';

const viewerDir = path.dirname(fileURLToPath(import.meta.url));
const uiSrcUrl = pathToFileURL(path.resolve(viewerDir, '../../packages/ui/src')).href + '/';
const threeUrl = pathToFileURL(path.resolve(viewerDir, 'node_modules/three/build/three.module.js')).href;

const hookSource = `
const UI_SRC = ${JSON.stringify(uiSrcUrl)};
const THREE_URL = ${JSON.stringify(threeUrl)};
export async function resolve(specifier, context, nextResolve) {
  if (specifier === '@apogee/ui') {
    return { url: UI_SRC + 'index.js', shortCircuit: true };
  }
  if (specifier.startsWith('@apogee/ui/')) {
    return { url: UI_SRC + specifier.slice('@apogee/ui/'.length), shortCircuit: true };
  }
  if (specifier === 'three' && context.parentURL && context.parentURL.startsWith(UI_SRC)) {
    return { url: THREE_URL, shortCircuit: true };
  }
  return nextResolve(specifier, context);
}
`;

register('data:text/javascript,' + encodeURIComponent(hookSource));
