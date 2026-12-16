import { EventEmitter } from 'node:events'
import { mkdirSync, mkdtempSync, rmSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { afterEach, describe, expect, it } from 'vitest'
import { MIN_TRAINER_VERSION } from '../src/shared/likeness'
import { buildRequest, mapResult } from '../src/main/likeness/map'
import { CANCEL_GRACE_MS, CHECK_MS, FORCE_MS, IDLE_MS, runCli, type ChildLike, type SpawnLike } from '../src/main/likeness/runner'
import { findTrainer, versionAtLeast, NOT_INSTALLED, VENV_MISSING } from '../src/main/likeness/trainer'
import type { TestRun } from '../src/shared/types'

// ---- fakes ----------------------------------------------------------------------------------------------------------------
class FakeChild extends EventEmitter {
  pid: number | undefined = undefined
  /** true: kill() does nothing (a process that does not die). */
  stubborn = false
  stdout = new EventEmitter()
  stderr = new EventEmitter()
  stdinEnded = false
  killed = false
  stdin = {
    end: () => {
      this.stdinEnded = true
    },
    on: () => undefined
  }
  kill(): boolean {
    this.killed = true
    if (!this.stubborn) this.emit('close', null)
    return true
  }
  line(obj: object): void {
    this.stdout.emit('data', Buffer.from(`@rulz-score ${JSON.stringify(obj)}\n`))
  }
}

class Timers {
  now = 0
  next = 1
  items = new Map<number, { at: number; fn: () => void }>()
  set = (fn: () => void, ms: number): unknown => {
    const id = this.next++
    this.items.set(id, { at: this.now + ms, fn })
    return id
  }
  clear = (h: unknown): void => {
    this.items.delete(h as number)
  }
  advance(ms: number): void {
    this.now += ms
    for (const [id, t] of [...this.items]) {
      if (t.at <= this.now && this.items.has(id)) {
        this.items.delete(id)
        t.fn()
      }
    }
  }
}

const trainer = { dir: 'C:\\Trainer', python: 'C:\\Trainer\\venv\\Scripts\\python.exe', version: '4.117.0' }

function start(args: string[], over: { idleMs?: number; modelsDir?: string } = {}) {
  const child = new FakeChild()
  const calls: { cmd: string; args: string[]; opts: Parameters<SpawnLike>[2] }[] = []
  const spawn: SpawnLike = (cmd, a, opts) => {
    calls.push({ cmd, args: a, opts })
    return child as unknown as ChildLike
  }
  const timers = new Timers()
  const events: string[] = []
  const run = runCli(
    { spawn, timers, env: { PATH: 'x', ELECTRON_RUN_AS_NODE: '1', CUDA_VISIBLE_DEVICES: '0' } },
    { trainer: { ...trainer, ...(over.modelsDir ? { modelsDir: over.modelsDir } : {}) }, args, idleMs: over.idleMs ?? IDLE_MS, timeoutMessage: 'too slow', onEvent: (e) => events.push(e.event) }
  )
  return { child, calls, timers, run, events }
}

// ---- runner ---------------------------------------------------------------------------------------------------------------
describe('runner', () => {
  it('starts the Trainer python in its folder, on the CPU, hidden, without Electron\'s node mode', () => {
    const { calls } = start(['score', '--request', 'r.json', '--out', 'o.json'], { modelsDir: 'D:\\m' })
    const c = calls[0]
    expect(c.cmd).toBe(trainer.python)
    expect(c.args).toEqual(['-m', 'rulztrainer.scorecli', 'score', '--request', 'r.json', '--out', 'o.json', '--watch-stdin', '--models-dir', 'D:\\m'])
    expect(c.opts.cwd).toBe(trainer.dir)
    expect(c.opts.windowsHide).toBe(true)
    expect(c.opts.stdio).toEqual(['pipe', 'pipe', 'pipe'])
    expect(c.opts.env.CUDA_VISIBLE_DEVICES).toBe('-1')
    expect(c.opts.env.PYTHONUTF8).toBe('1')
    expect(c.opts.env.PATH).toBe('x')
    expect('ELECTRON_RUN_AS_NODE' in c.opts.env).toBe(false)
  })

  it('gives `check` --watch-stdin too, and keeps stdin open', () => {
    const { calls, child } = start(['check'])
    expect(calls[0].args).toEqual(['-m', 'rulztrainer.scorecli', 'check', '--watch-stdin'])
    expect(child.stdinEnded).toBe(false)
  })

  it('reads only @rulz-score lines, across split chunks and a UTF-8 character cut in two', async () => {
    const { child, run, events } = start(['download'])
    const raw = Buffer.from('@rulz-score {"event":"check","note":"caf\u00e9"}\n')
    const cut = raw.indexOf(0xc3) + 1 // between the two bytes of the e-acute
    child.stdout.emit('data', Buffer.from('library noise\n@rulz-sco'))
    child.stdout.emit('data', Buffer.from('re {"event":"progress","step":"a"}\r\n'))
    child.stdout.emit('data', raw.subarray(0, cut))
    child.stdout.emit('data', raw.subarray(cut))
    child.stdout.emit('data', Buffer.from('@rulz-score not json\n@rulz-score [1]\n@rulz-score {"event":"done"}'))
    child.emit('close', 0)
    const out = await run.done
    expect(events).toEqual(['progress', 'check', 'done']) // the last line had no newline
    expect(out.kind).toBe('ok')
    expect(out.events.map((e) => e.event)).toEqual(['check', 'done']) // progress is not kept
    expect(out.events[0].note).toBe('caf\u00e9')
  })

  it('drains stderr', () => {
    const { child } = start(['check'])
    for (let i = 0; i < 100; i++) child.stderr.emit('data', Buffer.from('x'.repeat(1000)))
    expect(child.listenerCount('close')).toBe(1)
    expect(child.stderr.listenerCount('data')).toBe(1)
  })

  it('an error event is the answer, with its code; exit 2 and a silent exit are errors too', async () => {
    const a = start(['score'])
    a.child.line({ event: 'error', code: 'missing-models', message: 'The face model is missing.' })
    a.child.emit('close', 2)
    expect(await a.run.done).toMatchObject({ kind: 'error', code: 'missing-models', message: 'The face model is missing.' })
    const b = start(['score'])
    b.child.emit('close', 1)
    expect(await b.run.done).toMatchObject({ kind: 'error', message: 'The scoring command stopped without a result.' })
  })

  it('a child that cannot start is one plain sentence', async () => {
    const a = start(['check'])
    a.child.emit('error', new Error('spawn ENOENT'))
    expect(await a.run.done).toMatchObject({ kind: 'error', message: 'RulZ AI Trainer could not be started.' })
    const spawn: SpawnLike = () => {
      throw new Error('nope')
    }
    const r = runCli({ spawn, timers: new Timers(), env: {} }, { trainer, args: ['check'], idleMs: 1, timeoutMessage: 'x' })
    expect(await r.done).toMatchObject({ kind: 'error', message: 'RulZ AI Trainer could not be started.' })
  })

  it('kills the child after 10 minutes without an event; every event starts the time again', async () => {
    const { child, timers, run } = start(['score'])
    timers.advance(IDLE_MS - 1)
    child.line({ event: 'progress', step: 'a' })
    timers.advance(IDLE_MS - 1)
    expect(child.killed).toBe(false)
    timers.advance(1)
    // like a cancel: stdin is closed first, the kill comes when the child is still there after the grace time
    expect(child.stdinEnded).toBe(true)
    expect(child.killed).toBe(false)
    timers.advance(CANCEL_GRACE_MS)
    expect(child.killed).toBe(true)
    expect(await run.done).toMatchObject({ kind: 'error', message: 'too slow' })
  })

  it('`check` is given 60 seconds', async () => {
    const { child, timers, run } = start(['check'], { idleMs: CHECK_MS })
    timers.advance(CHECK_MS)
    expect(child.stdinEnded).toBe(true)
    timers.advance(CANCEL_GRACE_MS)
    expect(child.killed).toBe(true)
    expect((await run.done).kind).toBe('error')
  })

  it('repeating the same step does not keep a hung command alive for ever', async () => {
    const { child, timers, run } = start(['score'])
    for (let i = 0; i < 89; i++) {
      child.line({ event: 'progress', step: 'Loading' })
      timers.advance(20_000)
    }
    expect(child.stdinEnded).toBe(false)
    child.line({ event: 'progress', step: 'Loading' })
    timers.advance(20_000)
    expect(child.stdinEnded).toBe(true)
    // it goes on talking: that does not save it
    child.line({ event: 'progress', step: 'Loading more' })
    timers.advance(CANCEL_GRACE_MS)
    expect(child.killed).toBe(true)
    expect(await run.done).toMatchObject({ kind: 'error', message: expect.stringContaining('30 minutes') })
  })

  it('ends the whole process tree, and the child alone when that fails', () => {
    for (const works of [true, false]) {
      const child = new FakeChild()
      child.pid = 77
      const timers = new Timers()
      const trees: number[] = []
      const run = runCli(
        { spawn: () => child as unknown as ChildLike, timers, env: {}, killTree: (pid, failed) => (trees.push(pid), works ? undefined : failed()) },
        { trainer, args: ['score'], idleMs: IDLE_MS, timeoutMessage: 'x' }
      )
      run.cancel()
      timers.advance(CANCEL_GRACE_MS)
      expect(trees).toEqual([77])
      expect(child.killed).toBe(!works)
    }
  })

  it('ignores what a command says after it was given up on', async () => {
    const { child, timers, run, events } = start(['score'])
    child.stubborn = true
    run.cancel()
    timers.advance(CANCEL_GRACE_MS)
    timers.advance(FORCE_MS)
    expect((await run.done).kind).toBe('canceled')
    child.line({ event: 'progress', step: 'late' })
    expect(events).toEqual([])
    expect(timers.items.size).toBe(0)
  })

  it('a child that ends itself after stdin closed on the idle time is not killed', async () => {
    const { child, timers, run } = start(['score'])
    timers.advance(IDLE_MS)
    child.emit('close', 3)
    expect(await run.done).toMatchObject({ kind: 'error', message: 'too slow' })
    timers.advance(CANCEL_GRACE_MS * 2)
    expect(child.killed).toBe(false)
  })

  it('an error event of a child that runs (a kill that failed) does not end the run; a failure to start does', async () => {
    const a = start(['score'])
    a.child.pid = 1234
    a.child.emit('error', new Error('kill EPERM'))
    a.child.line({ event: 'done' })
    a.child.emit('close', 0)
    expect((await a.run.done).kind).toBe('ok')
    const b = start(['score']) // no pid: it never started
    b.child.emit('error', new Error('spawn ENOENT'))
    expect(await b.run.done).toMatchObject({ kind: 'error', message: 'RulZ AI Trainer could not be started.' })
  })

  it('gives up on a child whose pipes never close after the kill, so nothing waits for ever', async () => {
    const { child, timers, run } = start(['score'])
    child.stubborn = true
    run.cancel()
    timers.advance(CANCEL_GRACE_MS)
    expect(child.killed).toBe(true)
    timers.advance(FORCE_MS)
    expect((await run.done).kind).toBe('canceled')
    const b = start(['score'])
    b.child.stubborn = true
    b.timers.advance(IDLE_MS)
    b.timers.advance(CANCEL_GRACE_MS)
    b.timers.advance(FORCE_MS)
    expect(await b.run.done).toMatchObject({ kind: 'error', message: 'too slow' })
  })

  it('cancel closes stdin, and kills only when the child is still there 3 seconds later', async () => {
    const a = start(['score'])
    a.run.cancel()
    expect(a.child.stdinEnded).toBe(true)
    expect(a.child.killed).toBe(false)
    a.timers.advance(CANCEL_GRACE_MS - 1)
    expect(a.child.killed).toBe(false)
    a.timers.advance(1)
    expect(a.child.killed).toBe(true)
    expect((await a.run.done).kind).toBe('canceled')

    const b = start(['score'])
    b.run.cancel()
    b.child.emit('close', 3) // it ended itself when stdin closed
    expect((await b.run.done).kind).toBe('canceled')
    b.timers.advance(CANCEL_GRACE_MS * 2)
    expect(b.child.killed).toBe(false)
  })
})

// ---- finding the Trainer --------------------------------------------------------------------------------------------------
describe('findTrainer', () => {
  const dirs: string[] = []
  afterEach(() => {
    for (const d of dirs.splice(0)) rmSync(d, { recursive: true, force: true })
  })
  function layout(opts: { version?: string; venv?: boolean; list?: boolean } = {}): { appData: string; dir: string } {
    const root = mkdtempSync(join(tmpdir(), 'rulz-studio-likeness-find-'))
    dirs.push(root)
    const dir = join(root, 'Trainer')
    mkdirSync(join(dir, 'rulztrainer'), { recursive: true })
    if (opts.version !== undefined) writeFileSync(join(dir, 'rulztrainer', '__init__.py'), `"""x"""\n__version__ = "${opts.version}"\n`)
    if (opts.venv !== false) {
      mkdirSync(join(dir, 'venv', 'Scripts'), { recursive: true })
      writeFileSync(join(dir, 'venv', 'Scripts', 'python.exe'), '')
    }
    const appData = join(root, 'appdata')
    mkdirSync(join(appData, 'RulZ AI Tools Suite'), { recursive: true })
    if (opts.list !== false) {
      writeFileSync(join(appData, 'RulZ AI Tools Suite', 'installed.json'), JSON.stringify({ 'rulz-trainer': { dir, version: 'a1b2c3d' } }))
    }
    return { appData, dir }
  }

  it('compares versions by their numbers', () => {
    expect(versionAtLeast('4.117.0', '4.117.0')).toBe(true)
    expect(versionAtLeast('4.118', '4.117.0')).toBe(true)
    expect(versionAtLeast('5.0.0', '4.999.9')).toBe(true)
    expect(versionAtLeast('4.116.9', '4.117.0')).toBe(false)
    expect(versionAtLeast('4.9.0', '4.117.0')).toBe(false)
    expect(versionAtLeast('a1b2c3d', '4.117.0')).toBe(false)
  })

  it('finds the folder in installed.json, its python in venv\\Scripts, and the real version in __init__.py', () => {
    const { appData, dir } = layout({ version: MIN_TRAINER_VERSION })
    const r = findTrainer({ appData, env: {}, packaged: true })
    expect(r).toEqual({ ok: true, trainer: { dir, python: join(dir, 'venv', 'Scripts', 'python.exe'), version: MIN_TRAINER_VERSION } })
  })

  it('says it in one sentence when it is not installed, too old, or has no python', () => {
    expect(findTrainer({ appData: layout({ list: false, version: '4.117.0' }).appData, env: {}, packaged: true })).toEqual({ ok: false, reason: NOT_INSTALLED })
    const old = findTrainer({ appData: layout({ version: '4.100.2' }).appData, env: {}, packaged: true })
    expect(old).toMatchObject({ ok: false })
    expect((old as { reason: string }).reason).toContain('4.100.2')
    expect((old as { reason: string }).reason).toContain(MIN_TRAINER_VERSION)
    expect(findTrainer({ appData: layout({ version: '4.117.0', venv: false }).appData, env: {}, packaged: true })).toEqual({ ok: false, reason: VENV_MISSING })
    const noVersion = findTrainer({ appData: layout({}).appData, env: {}, packaged: true })
    expect(noVersion).toMatchObject({ ok: false })
  })

  it('takes the development overrides only when the app is not packaged', () => {
    const { appData, dir } = layout({ version: '4.117.0' })
    const other = layout({ version: '4.200.0', venv: false })
    writeFileSync(join(other.dir, 'py.exe'), '')
    const env = { STUDIO_TRAINER_DIR: other.dir, STUDIO_TRAINER_PYTHON: join(other.dir, 'py.exe'), STUDIO_TRAINER_MODELS: 'D:\\models' }
    expect(findTrainer({ appData, env, packaged: false })).toEqual({ ok: true, trainer: { dir: other.dir, python: join(other.dir, 'py.exe'), version: '4.200.0', modelsDir: 'D:\\models' } })
    const packaged = findTrainer({ appData, env, packaged: true })
    expect(packaged).toMatchObject({ ok: true, trainer: { dir } })
  })
})

// ---- request and result ---------------------------------------------------------------------------------------------------
function makeRun(): TestRun {
  // two columns (no LoRA, LoRA) x two seeds
  return {
    id: 't1',
    createdAt: 0,
    spec: { name: 'n', x: { kind: 'loraStrength', loraIndex: 0, values: [0, 1] }, seeds: [1, 2], gpu: 'both', base: {} },
    cols: ['0.0', '1.0'],
    rows: ['seed 1', 'seed 2'],
    cells: [
      { col: 0, row: 0, jobId: 'a' },
      { col: 1, row: 0, jobId: 'b' },
      { col: 0, row: 1, jobId: 'c' },
      { col: 1, row: 1, jobId: 'd' }
    ]
  } as unknown as TestRun
}
const person = { id: 'p', name: 'P', photos: ['C:\\p\\a.png'], bodyPhotos: [] as string[] }
const pic = (o: number): object => ({ face: o, secondFace: null, body: null, overall: o, overallSecond: null, faces: 1, faceNote: '' })
function good(): Record<string, unknown> {
  return {
    contract: 1,
    version: '4.117.0',
    secondFace: false,
    zeroPoint: 'baseline',
    references: { faceFound: 1, faceGiven: 1, faceUsed: 1, bodyFound: 1, bodyGiven: 1, bodyUsed: 1 },
    scale: { face: [10, 90], secondFace: null, body: null },
    signature: 'abc',
    notes: ['n'],
    images: [{ id: '0', ...pic(10) }, { id: '1', ...pic(70) }, { id: '3', ...pic(null as unknown as number), face: null, overall: null, faceNote: 'no face' }],
    groups: [
      { group: '0', pictures: 1, face: 10, secondFace: null, body: null, overall: 10, overallSecond: null, min: 10, max: 10, withFace: 1 },
      { group: '1', pictures: 2, face: 70, secondFace: null, body: null, overall: 70, overallSecond: null, min: 70, max: 70, withFace: 1 }
    ]
  }
}

describe('request', () => {
  it('sends the cells that have a picture, group = column, id = cell index, baseline from the axis', () => {
    const run = makeRun()
    const paths = new Map([[0, 'C:\\i\\0.png'], [1, 'C:\\i\\1.png'], [3, 'C:\\i\\3.png']])
    const r = buildRequest(run, person, paths)
    expect(r.images).toEqual([
      { id: '0', path: 'C:\\i\\0.png', group: '0', baseline: true },
      { id: '1', path: 'C:\\i\\1.png', group: '1', baseline: false },
      { id: '3', path: 'C:\\i\\3.png', group: '1', baseline: false }
    ])
    expect(r).toMatchObject({ contract: 1, faceReferences: person.photos, bodyReferences: person.photos, maxReferences: 24, secondFace: true })
    expect(buildRequest(run, { ...person, bodyPhotos: ['C:\\b'] }, paths).bodyReferences).toEqual(['C:\\b'])
  })
})

describe('result', () => {
  const sent = [0, 1, 3]
  it('is aligned with the cells and the columns', () => {
    const r = mapResult(good(), makeRun(), sent, 123)
    expect(r.at).toBe(123)
    expect(r.trainerVersion).toBe('4.117.0')
    expect(r.cells.map((c) => c?.overall ?? null)).toEqual([10, 70, null, null])
    expect(r.cells[2]).toBeNull() // no picture
    expect(r.cells[3]).toMatchObject({ face: null, faceNote: 'no face' })
    expect(r.columns.map((c) => [c.overall, c.pictures, c.baseline])).toEqual([[10, 1, true], [70, 2, false]])
    expect(r.references).toEqual({ faceUsed: 1, faceFound: 1, bodyUsed: 1, bodyFound: 1 })
    expect(r.scale.face).toEqual([10, 90])
    expect(r.scale.body).toBeNull()
  })
  it('gives a column with no pictures nulls and zero pictures', () => {
    const g = good()
    g.images = [{ id: '0', ...pic(10) }]
    g.groups = [(g.groups as object[])[0]]
    const r = mapResult(g, makeRun(), [0], 1)
    expect(r.columns[1]).toMatchObject({ face: null, overall: null, pictures: 0, withFace: 0, min: null, max: null, baseline: false })
  })
  it('refuses a result that does not fit', () => {
    const run = makeRun()
    const tweak = (f: (g: Record<string, unknown>) => void): unknown => {
      const g = good()
      f(g)
      return g
    }
    const bads: unknown[] = [
      null,
      [],
      tweak((g) => (g.contract = 2)),
      tweak((g) => delete g.signature),
      tweak((g) => (g.zeroPoint = 'x')),
      tweak((g) => (g.secondFace = 'yes')),
      tweak((g) => (g.images = (g.images as object[]).slice(1))),
      tweak((g) => ((g.images as { id: string }[])[0].id = '2')), // a picture that was not sent
      tweak((g) => ((g.images as { id: string }[])[1].id = '0')), // twice
      tweak((g) => ((g.images as { overall: unknown }[])[0].overall = Infinity)),
      tweak((g) => ((g.images as { face: unknown }[])[0].face = '5')),
      tweak((g) => ((g.groups as { group: string }[])[1].group = '0')),
      tweak((g) => ((g.groups as { group: string }[])[1].group = '7')),
      tweak((g) => (g.groups = (g.groups as object[]).slice(1))),
      tweak((g) => ((g.groups as { pictures: unknown }[])[0].pictures = -1)),
      tweak((g) => ((g.scale as { face: unknown }).face = [1])),
      tweak((g) => ((g.references as { faceUsed: unknown }).faceUsed = 'a')),
      tweak((g) => (g.notes = [1]))
    ]
    for (const b of bads) expect(() => mapResult(b, run, sent, 1), JSON.stringify(b)?.slice(0, 80)).toThrow()
  })
})

// ---- review fixes: what the Trainer's real result looks like ---------------------------------------------------------------------
describe('result checks', () => {
  /** Six pictures in two columns: column 1 is the baseline (strength 0). */
  function realRun(): TestRun {
    const cell = (col: number, row: number, n: number): object => ({ col, row, jobId: 'j' + n })
    return {
      id: 't2',
      createdAt: 0,
      spec: { name: 'n', x: { kind: 'loraStrength', loraIndex: 0, values: [1, 0] }, seeds: [1, 2, 3], gpu: 'both', base: {} },
      cols: ['1.0', '0.0'],
      rows: ['a', 'b', 'c'],
      cells: [cell(0, 0, 0), cell(0, 1, 1), cell(0, 2, 2), cell(1, 0, 3), cell(1, 1, 4), cell(1, 2, 5)]
    } as unknown as TestRun
  }
  /** The shape of a result the real command wrote (numbers as the Trainer writes them, second face model missing). */
  function real(): Record<string, unknown> {
    const im = (id: string, face: number | null, body: number | null, overall: number | null, note = ''): object => ({ id, face, secondFace: null, body, overall, overallSecond: null, faces: face === null ? 0 : 1, faceNote: note })
    return {
      contract: 1,
      version: '4.117.0',
      secondFace: false,
      zeroPoint: 'default',
      references: { faceFound: 6, faceGiven: 6, faceUsed: 6, bodyFound: 6, bodyGiven: 6, bodyUsed: 1 },
      weights: { face: 0.7, body: 0.3 },
      scale: { face: [20.0, 67.419], secondFace: null, body: [92.445, 103.245] },
      signature: '6755602a3cdd1a956e6b1e0d2cba452a8ed4d807',
      notes: ['The second face model is not downloaded: the pictures are scored on the first face model alone.'],
      images: [im('0', null, 0.0, null, 'no face'), im('1', 75.9, 0.0, 53.13), im('2', 58.06, 17.74, 45.96), im('3', 58.94, 0.0, 41.26), im('4', 95.89, null, 95.89), im('5', 22.88, 0.0, 16.01)],
      groups: [
        { group: '0', pictures: 3, face: 66.78, secondFace: null, body: 2.08, overall: 47.37, overallSecond: null, min: 45.96, max: 53.13, withFace: 2 },
        { group: '1', pictures: 3, face: 56.46, secondFace: null, body: 0.0, overall: 39.52, overallSecond: null, min: 16.01, max: 95.89, withFace: 3 }
      ]
    }
  }
  const all = [0, 1, 2, 3, 4, 5]
  const tweak = (f: (g: Record<string, unknown>) => void): Record<string, unknown> => {
    const g = real()
    f(g)
    return g
  }
  type Rows = { id?: string; face?: unknown; overall?: unknown; secondFace?: unknown; overallSecond?: unknown }[]

  it('accepts what the real command writes', () => {
    const r = mapResult(real(), realRun(), all, 1)
    expect(r.cells.map((c) => c?.overall ?? null)).toEqual([null, 53.13, 45.96, 41.26, 95.89, 16.01])
    // a column is the baseline when every picture sent for it is one
    expect(r.columns.map((c) => [c.pictures, c.withFace, c.baseline])).toEqual([[3, 2, false], [3, 3, true]])
  })

  it('refuses scores outside 0..100, and scores that are not numbers', () => {
    for (const v of [100.5, -0.01, Infinity, NaN, '5']) {
      expect(() => mapResult(tweak((g) => ((g.images as Rows)[1].face = v)), realRun(), all, 1), String(v)).toThrow()
      expect(() => mapResult(tweak((g) => ((g.groups as Rows)[0].overall = v)), realRun(), all, 1), String(v)).toThrow()
    }
    expect(mapResult(tweak((g) => ((g.images as Rows)[1].face = 100)), realRun(), all, 1).cells[1]?.face).toBe(100)
  })

  it('refuses an overall for a picture or group with no face score when face photos were used', () => {
    expect(() => mapResult(tweak((g) => ((g.images as Rows)[0].overall = 30)), realRun(), all, 1)).toThrow(/without a face/)
    expect(() => mapResult(tweak((g) => ((g.groups as Rows)[0].face = null)), realRun(), all, 1)).toThrow(/without a face/)
    // no face photos used: a body-only overall is what it is
    const noFace = tweak((g) => {
      ;(g.references as { faceUsed: number }).faceUsed = 0
      ;(g.images as Rows)[0].overall = 30
    })
    expect(() => mapResult(noFace, realRun(), all, 1)).not.toThrow()
  })

  it('refuses second face scores when there is no second face model', () => {
    expect(() => mapResult(tweak((g) => ((g.images as Rows)[1].secondFace = 40)), realRun(), all, 1)).toThrow(/second face/)
    expect(() => mapResult(tweak((g) => ((g.groups as Rows)[1].overallSecond = 40)), realRun(), all, 1)).toThrow(/second face/)
    const withModel = tweak((g) => {
      ;(g.images as Rows)[1].secondFace = 40
      g.secondFace = true
    })
    expect(() => mapResult(withModel, realRun(), all, 1)).not.toThrow()
  })

  it('refuses a group whose picture or face counts do not fit the pictures sent', () => {
    expect(() => mapResult(tweak((g) => ((g.groups as { pictures: number }[])[0].pictures = 2)), realRun(), all, 1)).toThrow(/number of pictures/)
    expect(() => mapResult(tweak((g) => ((g.groups as { pictures: number }[])[1].pictures = 2)), realRun(), all, 1)).toThrow(/number of pictures/)
    expect(() => mapResult(tweak((g) => ((g.groups as { withFace: number }[])[0].withFace = 4)), realRun(), all, 1)).toThrow(/withFace/)
    expect(() => mapResult(tweak((g) => ((g.groups as { withFace: number }[])[1].withFace = 1)), realRun(), all, 1)).toThrow(/withFace/)
    expect(() => mapResult(tweak((g) => Object.assign((g.groups as object[])[0], { min: 60, max: 50 })), realRun(), all, 1)).toThrow(/range/)
  })

  it('a column is the baseline from the pictures sent for it, not from all its cells', () => {
    const run = {
      ...makeRun(),
      spec: { name: 'n', x: { kind: 'loraStrength', loraIndex: 0, values: [1, 1] }, y: { kind: 'loraStrength', loraIndex: 0, values: [0, 1] }, seeds: [1, 2], gpu: 'both', base: {} }
    } as unknown as TestRun
    // cells 0 and 1 are column 0 rows 0 and 1; row 0 is the baseline row, so cells 0 and 1 (col 0 / col 1, row 0) are baseline
    const res = (ids: number[], groups: object[]): Record<string, unknown> => ({ ...good(), images: ids.map((i) => ({ id: String(i), ...pic(10) })), groups })
    const grp = (group: string, pictures: number): object => ({ group, pictures, face: 10, secondFace: null, body: null, overall: 10, overallSecond: null, min: 10, max: 10, withFace: pictures })
    // only the baseline picture of column 0 was sent: that column is the baseline
    const one = mapResult(res([0], [grp('0', 1)]), run, [0], 1)
    expect(one.columns.map((c) => c.baseline)).toEqual([true, false])
    // a non-baseline picture was sent too: it is not
    const two = mapResult(res([0, 2], [grp('0', 1)]), run, [0, 2], 1)
    expect(two.columns[0].baseline).toBe(false)
    // a column with nothing sent is not competitive and not the baseline
    expect(one.columns[1]).toMatchObject({ pictures: 0, overall: null, baseline: false })
  })
})
