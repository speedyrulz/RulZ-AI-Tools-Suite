// Loads TypeScript modules of a checkout, bundled with that checkout's esbuild.
import { createRequire } from 'node:module'
import { mkdtempSync, rmSync, existsSync, mkdirSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join, dirname, resolve } from 'node:path'
import { fileURLToPath, pathToFileURL } from 'node:url'
export const here = dirname(fileURLToPath(import.meta.url))
export async function load(app, entries, { external = [], alias = {}, platform = 'node' } = {}) {
  const require = createRequire(join(app, 'package.json'))
  let esbuild
  try { esbuild = require('esbuild') } catch { esbuild = createRequire(require.resolve('vite'))('esbuild') }
  mkdirSync(join(here, 'tmp'), { recursive: true })
  const out = mkdtempSync(join(here, 'tmp', 'b-'))
  const src = entries.map((e) => `export * from ${JSON.stringify(join(app, e))}`).join('\n')
  await esbuild.build({ stdin: { contents: src, resolveDir: app, loader: 'ts' }, bundle: true, platform, format: 'esm', target: 'node22', outfile: join(out, 'm.mjs'), logLevel: 'error', external: ['electron', ...external], alias: { '@shared': join(app, 'src/shared'), ...alias }, nodePaths: [join(app, 'node_modules')], jsx: 'automatic', loader: { '.png': 'dataurl', '.css': 'empty' }, banner: platform === 'node' ? { js: "import { createRequire as __cr } from 'node:module'; const require = __cr(import.meta.url);" } : {} })
  const m = await import(pathToFileURL(join(out, 'm.mjs')).href)
  rmSync(out, { recursive: true, force: true })
  return m
}
export const median = (a) => a.slice().sort((x, y) => x - y)[a.length >> 1]
export const cpu = () => { const u = process.cpuUsage(); return (u.user + u.system) / 1e6 }
