// Builds the Coding Agent of both checkouts and starts each in turn, each with a profile of its own (the first start of each is
// left out). usage: node ca-start.mjs <old> <new> [starts]
import { spawnSync } from 'node:child_process'
import { mkdtempSync, rmSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { dirname, join, resolve } from 'node:path'
import { fileURLToPath } from 'node:url'
const here = dirname(fileURLToPath(import.meta.url)), names = ['old', 'new']
const app = Object.fromEntries(names.map((k, i) => [k, resolve(process.argv[2 + i], 'apps/rulz-coding-agent')]))
const win = process.platform === 'win32', prof = {}, res = { old: [], new: [] }
for (const k of names) {
  const r = spawnSync(process.execPath, ['node_modules/electron-vite/bin/electron-vite.js', 'build'], { cwd: app[k], encoding: 'utf8' })
  if (r.status !== 0) throw new Error(r.stdout + r.stderr)
  prof[k] = mkdtempSync(join(tmpdir(), 'ca-'))
}
const one = (k) => {
  const env = { ...process.env, HOME: prof[k], APPDATA: join(prof[k], 'a'), LOCALAPPDATA: join(prof[k], 'l'), W_APP: app[k], W_MS: '4000' }
  const exe = join(app[k], 'node_modules/electron/dist', win ? 'electron.exe' : 'electron')
  const args = ['--no-sandbox', `--user-data-dir=${join(prof[k], 'p')}`, join(here, 'wrap')]
  const r = win ? spawnSync(exe, args, { encoding: 'utf8', env }) : spawnSync('xvfb-run', ['-a', exe, ...args], { encoding: 'utf8', env })
  if (r.error) throw r.error
  const line = r.stdout.split('\n').find((l) => l.includes('"ev"'))
  if (!line) throw new Error('no start: ' + r.stdout + r.stderr)
  const o = JSON.parse(line), at = (n) => o.ev.find((e) => e[0] === n)?.[1]
  return { imported: at('main imported'), ready: at('ready'), shown: at('ready-to-show'), main: o.cpu * 1000, page: o.tab * 1000, calls: o.ev.filter((e) => e[0].startsWith('< ')).length }
}
for (let i = 0; i <= +(process.argv[4] ?? 10); i++) for (const k of i % 2 ? ['new', 'old'] : names) { const r = one(k); if (i) res[k].push(r); else console.log(k, 'first start', JSON.stringify(r)) }
const med = (a) => Math.round(a.slice().sort((x, y) => x - y)[a.length >> 1])
for (const k of names) console.log(k, 'ms:', Object.keys(res[k][0]).map((f) => `${f} ${med(res[k].map((r) => r[f]))} (best ${Math.round(Math.min(...res[k].map((r) => r[f])))})`).join(' | '))
for (const p of Object.values(prof)) try { rmSync(p, { recursive: true, force: true, maxRetries: 5 }) } catch {}
