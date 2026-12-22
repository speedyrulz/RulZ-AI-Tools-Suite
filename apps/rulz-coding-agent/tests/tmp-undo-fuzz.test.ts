import { execFileSync } from 'node:child_process'
import { existsSync, mkdirSync, mkdtempSync, readFileSync, readdirSync, renameSync, rmSync, statSync, truncateSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { dirname, join } from 'node:path'
import { expect, it } from 'vitest'
import { GitSnapshots } from '../src/main/project/snapshots'
const walk = (r: string, d = ''): string[] => readdirSync(join(r, d), { withFileTypes: true }).flatMap((e) => (e.isDirectory() ? walk(r, join(d, e.name)) : [join(d, e.name)]))
const sig = (p: string): string => (statSync(p).size > 1e6 ? `big${statSync(p).size}` : readFileSync(p, 'utf8'))
const end = Date.now() + 45_000
it('undo fuzz', { timeout: 100_000 }, async () => {
  const bad: string[] = []; let n = 0
  for (let seed = Number(process.env.SEED ?? 1); Date.now() < end; seed += 4) {
    let x = seed * 7919; const rnd = (k: number): number => ((x = (x * 1103515245 + 12345) & 0x7fffffff) >> 8) % k
    const base = mkdtempSync(join(tmpdir(), 'uf-')); const root = join(base, 'p'); mkdirSync(root)
    const w = (r: string, t: string): void => { mkdirSync(dirname(join(root, r)), { recursive: true }); writeFileSync(join(root, r), t) }
    w('.gitignore', 'photos/\n.env\n'); w('.env', 'K=1'); w('src/a.js', 'a'); w('src/__init__.py', ''); w('src/b/c.js', 'cc')
    const many = rnd(2) ? 1010 : 5; for (let i = 0; i < many; i++) w(`photos/${i}.txt`, i % 3 ? `p${i}` : '')
    w('v.mp4', 'v'); truncateSync(join(root, 'v.mp4'), 52 * 1024 * 1024)
    if (rnd(2)) { w('lib/x.js', 'x'); execFileSync('git', ['init', '-q', join(root, 'lib')]) }
    const g = new GitSnapshots(join(base, 'g.git'), root); const snaps: { s: Awaited<ReturnType<typeof g.begin>>; m: Map<string, string> }[] = []
    const log: string[] = []; const lost = new Set<string>(); const steps = 1 + rnd(2)
    for (let t = 0; t < steps; t++) {
      await new Promise((r) => setTimeout(r, 15))
      snaps.push({ s: await g.begin('t', 't'), m: new Map(walk(root).filter((f) => !f.includes('.git/')).map((f) => [f, sig(join(root, f))])) })
      await new Promise((r) => setTimeout(r, 15))
      for (let k = 0; k < 1 + rnd(4); k++) {
        const fs = walk(root).filter((f) => !f.includes('.git/')); const f = fs[rnd(fs.length)]; const op = rnd(7)
        if (op === 0) w(`new${rnd(9)}/n${k}.txt`, `n${seed}${k}`)
        if (op === 1) { rmSync(join(root, f)); lost.add(f); log.push('rm ' + f) }
        if (op === 2 && f !== 'v.mp4') { w(f, `edit${k}`); lost.add(f); log.push('edit ' + f) }
        if (op === 3 && existsSync(join(root, 'v.mp4'))) { truncateSync(join(root, 'v.mp4'), 1000); lost.add('v.mp4'); log.push('shrink') }
        if (op === 4) { w('.gitignore', rnd(2) ? '' : '*.zip\n'); log.push('ignore') }
        if (op === 5 && existsSync(join(root, 'photos')) && !existsSync(join(root, 'pics'))) { renameSync(join(root, 'photos'), join(root, 'pics')); log.push('mv photos') }
        if (op === 6 && many > 5) for (let i = 0; i < 20; i++) { const p = `photos/${i}.txt`; if (existsSync(join(root, p))) { rmSync(join(root, p)); lost.add(p) } }
      }
    }
    const target = snaps[rnd(snaps.length)]
    try { await g.restore(target.s, 'x') } catch (e) { bad.push(`${seed} THROW ${(e as Error).message} ${log}`) }
    for (const [f, c] of target.m) {
      const leftOut = f === 'v.mp4' || (many > 5 && f.startsWith('photos/')) ; const here = existsSync(join(root, f)); const moved = f.replace(/^photos/, 'pics')
      if (!leftOut) { if (!here || sig(join(root, f)) !== c) bad.push(`${seed} not restored ${f} [${log}]`) }
      else if (!here && !existsSync(join(root, moved)) && !lost.has(f) && !lost.has(moved)) bad.push(`${seed} LOST ${f} [${log}]`)
      else if (f === 'v.mp4' && !here && !log.includes('rm v.mp4')) bad.push(`${seed} VIDEO LOST [${log}]`)
    }
    for (const f of walk(root)) if (/^new\d/.test(f) && !target.m.has(f)) bad.push(`${seed} new file stays ${f}`)
    n++; rmSync(base, { recursive: true, force: true })
  }
  console.log('RUNS', n, 'BAD', bad.length, bad.slice(0, 12).join('\n')); expect(bad).toEqual([])
})
