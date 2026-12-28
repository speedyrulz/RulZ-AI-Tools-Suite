// Pasting 3,000 selected files of one folder (4 KB each) into another one, through the File Manager's real engine, with
// Windows paths kept in a temporary folder. usage: node fm-paste.mjs <checkout>
import * as fs from 'node:fs'
import { createHash } from 'node:crypto'
import { tmpdir } from 'node:os'
import { join, relative, resolve, sep } from 'node:path'
import { load, median, cpu } from './lib.mjs'
const FILES = 3000
const m = await load(resolve(process.argv[2], 'apps/rulz-file-manager'), ['src/main/fileSystem.ts', 'src/main/operations.ts'])
const dir = fs.realpathSync.native(fs.mkdtempSync(join(tmpdir(), 'fm-paste-')))
const count = {}
try {
  const at = (p) => join(dir, p[0], ...p.slice(3).split('\\'))
  const back = (path) => { const [l, ...rest] = relative(dir, path).split(sep); return `${l}:\\${rest.join('\\')}` }
  const real = m.nodeFileSystem()
  const F = {}
  for (const k of Object.keys(real)) F[k] = (...a) => { count[k] = (count[k] ?? 0) + 1; return k === 'realpath' ? real.realpath(at(a[0])).then(back) : ['rename', 'link', 'copyFile'].includes(k) ? real[k](at(a[0]), at(a[1])) : real[k](at(a[0]), ...a.slice(1)) }
  fs.mkdirSync(join(dir, 'C/from'), { recursive: true })
  for (let i = 0; i < FILES; i++) fs.writeFileSync(join(dir, `C/from/photo ${i}.jpg`), `${i} `.repeat(1000).slice(0, 4096))
  const sources = Array.from({ length: FILES }, (_, i) => `C:\\from\\photo ${i}.jpg`)
  const engine = new m.Engine({ fs: F, trashItem: async () => {}, recycleLimit: async () => ({ ok: true, bytes: 1e12 }) })
  const report = { signal: new AbortController().signal, progress() {} }
  const runs = [], cpus = []
  let check = '', calls = ''
  for (let i = 0; i < 11; i++) {
    fs.rmSync(join(dir, 'D'), { recursive: true, force: true }); fs.mkdirSync(join(dir, 'D/to'), { recursive: true })
    for (const k in count) delete count[k]
    const t = performance.now(), c = cpu()
    const conflicts = await engine.conflicts(sources, 'D:\\to')
    const r = await engine.transfer({ mode: 'copy', sources, target: 'D:\\to', conflicts: [], choice: 'skip' }, report)
    if (i > 0) { runs.push((performance.now() - t) / 1000); cpus.push(cpu() - c) }
    const h = createHash('sha256').update(JSON.stringify([conflicts, r]))
    for (const n of fs.readdirSync(join(dir, 'D/to')).sort()) h.update(n).update(fs.readFileSync(join(dir, 'D/to', n)))
    check = `${r.created.length} copied ${h.digest('hex').slice(0, 16)}`; calls = JSON.stringify(count)
  }
  console.log(JSON.stringify({ id: 'fm-paste', metric: 'seconds to paste 3,000 files of 4 KB', value: +median(runs).toFixed(4), runs: runs.map((x) => +x.toFixed(4)), best: +Math.min(...runs).toFixed(4), cpu: +median(cpus).toFixed(3), bestCpu: +Math.min(...cpus).toFixed(3), check, calls }))
} finally { fs.rmSync(dir, { recursive: true, force: true }) }
