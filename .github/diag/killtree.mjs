// TEMPORARY diagnosis of killTreeAndWait (removed before the merge). Same steps as src/main/process.ts, with a report.
import { spawn, execFile } from 'node:child_process'
import { cpus } from 'node:os'

const SYS = (process.env.SystemRoot ?? 'C:\\Windows') + '\\System32\\'
const [mode, secs = '75', load = 'none'] = process.argv.slice(2)
const sleep = (ms) => new Promise((r) => setTimeout(r, ms))
const say = (o) => console.log(JSON.stringify(o))
const WAIT = 2000

const LIST =
  "$ErrorActionPreference='Stop'; foreach ($r in (Get-CimInstance Win32_Process)) { '{0}|{1}|{2}|{3}' -f $r.ProcessId, $r.ParentProcessId, $r.Name, " +
  "$(if ($r.CreationDate) { $r.CreationDate.ToUniversalTime().ToString('o') } else { '' }) }"
function snapshot() {
  return new Promise((resolve) =>
    execFile('powershell.exe', ['-NoProfile', '-NonInteractive', '-Command', LIST], { windowsHide: true, timeout: 20000, maxBuffer: 1e8 }, (err, out) => {
      if (err) return resolve(null)
      resolve(String(out).split(/\r?\n/).filter(Boolean).map((l) => { const [pid, ppid, name, created] = l.split('|'); return { pid: +pid, ppid: +ppid, name, created } }))
    })
  )
}
function alive(pid) {
  try { process.kill(pid, 0); return true } catch (e) { return e.code === 'EPERM' }
}
const why = (pid) => { try { process.kill(pid, 0); return 'open' } catch (e) { return e.code } }
function taskkill(pid) {
  const t = Date.now()
  return new Promise((resolve) =>
    execFile('taskkill', ['/pid', String(pid), '/t', '/f'], { windowsHide: true, timeout: 5000 }, (err, so, se) =>
      resolve({ ms: Date.now() - t, code: err ? err.code ?? null : 0, killed: !!err?.killed, out: String(so).trim(), err: String(se).trim() })))
}
/** By the parent id alone, as the code does now. `stale`: older than the program that holds its parent's id. */
function below(all, pid) {
  const by = new Map(all.map((p) => [p.pid, p])), found = [], seen = new Set([pid])
  for (let todo = [pid]; todo.length; ) {
    const next = []
    for (const p of todo) for (const c of all) if (c.ppid === p && !seen.has(c.pid)) {
      seen.add(c.pid); next.push(c.pid)
      found.push({ ...c, stale: !!(by.get(p)?.created && c.created && c.created < by.get(p).created) })
    }
    todo = next
  }
  return found
}
/** One run of killTreeAndWait with the reason for its answer. */
async function run(pid, tag) {
  const t0 = Date.now()
  const all = await snapshot()
  const tList = Date.now() - t0
  const kids = all && below(all, pid)
  const tk = await taskkill(pid)
  const reported = /ERROR/i.test(tk.out + tk.err)
  const failed = (tk.code !== 0 && tk.code !== 128) || (reported && tk.code !== 128)
  const t1 = Date.now(), gone = {}
  const watch = [{ pid, name: 'ROOT' }, ...(kids ?? [])]
  while (Date.now() - t1 < WAIT) {
    for (const w of watch) if (!(w.pid in gone) && !alive(w.pid)) gone[w.pid] = Date.now() - t1
    if (watch.every((w) => w.pid in gone)) break
    await sleep(50)
  }
  const left = watch.filter((w) => !(w.pid in gone))
  const reason = !kids ? 'list-failed' : failed ? (tk.killed ? 'taskkill-timeout' : 'taskkill-error') : left.length ? 'survivor' : 'ended'
  const rec = { tag, reason, pid, tList, tk: tk.ms, code: tk.code, said: tag === 'reuse' ? tk.out + tk.err : undefined, wait: Date.now() - t1, kids: kids?.map((k) => `${k.name}:${k.pid}${k.stale ? ':STALE:' + k.created : ''}`) }
  if (reason !== 'ended') {
    rec.root = all?.find((p) => p.pid === pid)
    rec.taskkill = tk
    rec.left = left.map((w) => ({ ...w, probe: why(w.pid) }))
    const again = await snapshot()
    rec.after = left.map((w) => ({ was: w, now: again?.find((p) => p.pid === w.pid) ?? 'not listed' }))
    const t2 = Date.now()
    while (Date.now() - t2 < 8000 && left.some((w) => alive(w.pid))) await sleep(100)
    rec.leftLater = left.map((w) => ({ pid: w.pid, alive: alive(w.pid), msAfterKill: Date.now() - t1 }))
  }
  return { rec, all }
}
const ping = (n) => spawn(SYS + 'PING.EXE', ['-n', String(n), '127.0.0.1'], { stdio: 'ignore', windowsHide: true })
/** The ids a new process must not get: dead parents of running programs, and ids already held by a later program. */
function hazard(all) {
  const by = new Map(all.map((p) => [p.pid, p])), dead = new Map(), held = []
  for (const c of all) {
    if (!c.ppid || c.ppid === c.pid) continue
    const p = by.get(c.ppid)
    if (!p) dead.set(c.ppid, [...(dead.get(c.ppid) ?? []), `${c.name}:${c.pid}`])
    else if (c.created && p.created && c.created < p.created) held.push(`${c.name}:${c.pid} older than its "parent" ${p.name}:${p.pid}`)
  }
  return { processes: all.length, maxPid: Math.max(...all.map((p) => p.pid)), dead: Object.fromEntries(dead), held }
}

async function orphans() {
  const starter = `const{spawn}=require('child_process');const c=spawn(${JSON.stringify(SYS + 'PING.EXE')},['-n','900','127.0.0.1'],{detached:true,stdio:'ignore',windowsHide:true});c.unref();console.log(c.pid)`
  const dead = new Map()
  await Promise.all(Array.from({ length: 10 }, async () => {
    for (let i = 0; i < 8; i++) await new Promise((r) => { const p = spawn(process.execPath, ['-e', starter], { windowsHide: true }); let o = ''; p.stdout.on('data', (d) => (o += d)); p.on('close', () => { dead.set(p.pid, Number(o)); r() }) })
  }))
  return dead
}

if (mode === 'fixed') {
  // The repaired killTreeAndWait itself (bundled from src/main/process.ts), on the same two setups.
  const { killTreeAndWait, listTreeRows, pidsBelow } = await import(process.env.FIXED)
  const n = { runs: 0, true: 0, false: 0, withStrangers: 0, strangersStillAlive: 0, rootAlive: 0 }
  const one = async (c) => {
    let rows = null
    const ok = await killTreeAndWait(c.pid, 2000, async () => (rows = await listTreeRows()))
    const byId = rows ? below(rows, c.pid).map((k) => k.pid) : [], mine = rows ? pidsBelow(rows, c.pid) : []
    const strangers = byId.filter((p) => !mine.includes(p))
    n.runs++; n[ok]++
    if (alive(c.pid) && c.exitCode === null && c.signalCode === null) n.rootAlive++
    if (strangers.length) { n.withStrangers++; if (strangers.every(alive)) n.strangersStillAlive++ }
    if (!ok || strangers.length) say({ pid: c.pid, ok, listed: !!rows, mine, strangers, mineLeft: mine.filter(alive) })
  }
  if (load === 'reuse') {
    const dead = await orphans()
    const end = Date.now() + Number(secs) * 1000
    while (Date.now() < end && n.withStrangers < 12) {
      const batch = Array.from({ length: 24 }, () => ping(60))
      await sleep(60)
      const hit = batch.filter((b) => dead.has(b.pid) && alive(dead.get(b.pid)))
      for (const b of batch) if (!hit.includes(b)) b.kill()
      for (const b of hit) { await one(b); dead.delete(b.pid) }
    }
    for (const o of dead.values()) try { process.kill(o) } catch {}
  } else {
    const end = Date.now() + Number(secs) * 1000
    const burners = load === 'none' ? [] : Array.from({ length: cpus().length }, () => spawn(process.execPath, ['-e', 'for(;;);'], { stdio: 'ignore' }))
    await Promise.all(Array.from({ length: load === 'none' ? 2 : 4 }, async () => {
      while (Date.now() < end) { const c = ping(60); await sleep(200); await one(c) }
    }))
    burners.forEach((b) => b.kill())
  }
  say({ FIXED: n })
} else if (mode === 'loop') {
  const end = Date.now() + Number(secs) * 1000
  const burners = load === 'none' ? [] : Array.from({ length: cpus().length }, () => spawn(process.execPath, ['-e', 'for(;;);'], { stdio: 'ignore' }))
  const count = {}, times = []
  say({ start: hazard(await snapshot()) })
  const worker = async (w) => {
    while (Date.now() < end) {
      const c = ping(60)
      await sleep(200)
      const { rec, all } = await run(c.pid, w)
      count[rec.reason] = (count[rec.reason] ?? 0) + 1
      times.push([rec.tList, rec.tk, rec.wait])
      const stale = rec.kids?.some((k) => k.includes('STALE'))
      if (rec.reason !== 'ended' || stale) say({ HIT: rec, held: all && hazard(all).held })
      c.kill()
    }
  }
  await Promise.all(Array.from({ length: load === 'none' ? 2 : 4 }, (_, i) => worker(i)))
  burners.forEach((b) => b.kill())
  const col = (i) => { const s = times.map((t) => t[i]).sort((a, b) => a - b); return { med: s[s.length >> 1], p95: s[Math.floor(s.length * 0.95)], max: s.at(-1) } }
  say({ SUMMARY: count, runs: times.length, listMs: col(0), taskkillMs: col(1), waitMs: col(2) })
  say({ finish: hazard(await snapshot()) })
} else {
  // Forced id reuse: many orphans (their parent has ended), then new PINGs until one gets the id of a dead parent.
  const dead = await orphans()
  say({ orphans: dead.size })
  const end = Date.now() + Number(secs) * 1000
  let tried = 0, hits = 0
  while (Date.now() < end && hits < 4) {
    const batch = Array.from({ length: 24 }, () => ping(60))
    tried += batch.length
    await sleep(60)
    for (const b of batch) {
      if (!dead.has(b.pid) || !alive(dead.get(b.pid)) || hits >= 4) { b.kill(); continue }
      hits++
      const orphan = dead.get(b.pid)
      await sleep(200)
      const { rec } = await run(b.pid, 'reuse')
      say({ REUSE: rec, orphan, orphanAliveAfter: alive(orphan) })
      dead.delete(b.pid)
    }
  }
  say({ tried, hits })
  for (const o of dead.values()) try { process.kill(o) } catch {}
}
process.exit(0)
