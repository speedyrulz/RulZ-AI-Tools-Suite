import { EventEmitter } from 'node:events'
import { existsSync, mkdirSync, readdirSync, readFileSync, rmSync, writeFileSync } from 'node:fs'
import { join } from 'node:path'
import { afterEach, describe, expect, it, vi } from 'vitest'
import type { LikenessRecord, ScorerState } from '../src/shared/likeness'
import type { JobState, TestRun, TestStatus } from '../src/shared/types'
import { createLikenessService, type LikenessService } from '../src/main/likeness/service'
import type { ChildLike, SpawnLike } from '../src/main/likeness/runner'
import { makeTempDir, removeDir, waitFor } from './helpers/fakeClient'

// removing a folder can be made to fail (a virus scanner holding a file)
const rm = vi.hoisted(() => ({ fail: false }))
vi.mock('node:fs', async (orig) => {
  const actual = await orig<typeof import('node:fs')>()
  return {
    ...actual,
    rmSync: (...a: Parameters<typeof actual.rmSync>) => {
      if (rm.fail) throw new Error('EBUSY: resource busy')
      return actual.rmSync(...a)
    }
  }
})

// ---- fakes ----------------------------------------------------------------------------------------------------------------
class FakeChild extends EventEmitter {
  stdout = new EventEmitter()
  stderr = new EventEmitter()
  stdinEnded = false
  killed = false
  args: string[] = []
  stdin = {
    end: () => {
      this.stdinEnded = true
    },
    on: () => undefined
  }
  kill(): boolean {
    this.killed = true
    this.emit('close', null)
    return true
  }
  line(obj: object): void {
    this.stdout.emit('data', Buffer.from(`@rulz-score ${JSON.stringify(obj)}\n`))
  }
  arg(name: string): string {
    return this.args[this.args.indexOf(name) + 1]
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

const pic = (o: number | null): object => ({ face: o, secondFace: null, body: null, overall: o, overallSecond: null, faces: 1, faceNote: '' })

/** What a working command writes for a request: column 0 scores 10, every other column 70. */
function resultFor(req: { images: { id: string; group: string }[] }): object {
  const groups = [...new Set(req.images.map((i) => i.group))]
  return {
    contract: 1,
    version: '4.117.0',
    secondFace: false,
    zeroPoint: 'baseline',
    references: { faceFound: 1, faceGiven: 1, faceUsed: 1, bodyFound: 1, bodyGiven: 1, bodyUsed: 1 },
    scale: { face: [10, 90], secondFace: null, body: null },
    signature: 'sig',
    notes: [],
    images: req.images.map((i) => ({ id: i.id, ...pic(i.group === '0' ? 10 : 70) })),
    groups: groups.map((g) => {
      const o = g === '0' ? 10 : 70
      return { group: g, pictures: req.images.filter((i) => i.group === g).length, face: o, secondFace: null, body: null, overall: o, overallSecond: null, min: o, max: o, withFace: 1 }
    })
  }
}

type CellState = JobState | 'gone'

interface World {
  root: string
  appDataDir: string
  trainerDir: string
  picsDir: string
  tests: TestStatus[]
  children: FakeChild[]
  /** true: a score command waits until the test calls `finish`. */
  hold: boolean
  checkReply: object
  failScore?: object
  log: string[]
  events: LikenessRecord[][]
  trashed: string[]
  trashFails: boolean
  picks: string[]
  timers: Timers
  clock: { t: number }
  svc: LikenessService
  photo: string
  setTests(list: TestStatus[]): void
  finish(child: FakeChild): void
}

const worlds: World[] = []
afterEach(() => {
  for (const w of worlds.splice(0)) {
    void w.svc.stop()
    removeDir(w.root)
  }
})

/** A test of two columns (column 0 has no LoRA: strength 0) and `states.length / 2` rows. */
function mkTest(id: string, states: CellState[], gridItemId?: string): TestStatus {
  const rows = states.length / 2
  const run = {
    id,
    createdAt: 0,
    spec: { name: id, x: { kind: 'loraStrength', loraIndex: 0, values: [0, 1] }, seeds: Array.from({ length: rows }, (_, i) => i), gpu: 'both', base: {} },
    cols: ['0.0', '1.0'],
    rows: Array.from({ length: rows }, (_, i) => `seed ${i}`),
    cells: states.map((_, i) => ({ col: i % 2, row: Math.floor(i / 2), jobId: `${id}-j${i}` })),
    ...(gridItemId ? { gridItemId } : {})
  } as unknown as TestRun
  return { run, cells: states.map((s, i) => ({ state: s, ...(s === 'done' ? { itemId: `${id}-c${i}` } : {}) })), needsGrid: false }
}

function setup(opts: { existing?: (w: World, appDataDir: string) => void; hold?: boolean; installed?: boolean; version?: string; reuse?: World } = {}): World {
  const root = opts.reuse ? opts.reuse.root : makeTempDir('rulz-studio-likeness-')
  const appDataDir = join(root, 'studio')
  const appData = join(root, 'appdata')
  const trainerDir = join(root, 'Trainer')
  const picsDir = join(root, 'pics')
  if (!opts.reuse) {
    mkdirSync(join(trainerDir, 'rulztrainer'), { recursive: true })
    mkdirSync(join(trainerDir, 'venv', 'Scripts'), { recursive: true })
    mkdirSync(join(appData, 'RulZ AI Tools Suite'), { recursive: true })
    mkdirSync(picsDir, { recursive: true })
    mkdirSync(appDataDir, { recursive: true })
    writeFileSync(join(trainerDir, 'venv', 'Scripts', 'python.exe'), '')
    writeFileSync(join(trainerDir, 'rulztrainer', '__init__.py'), `__version__ = "${opts.version ?? '4.117.0'}"\n`)
    if (opts.installed !== false) writeFileSync(join(appData, 'RulZ AI Tools Suite', 'installed.json'), JSON.stringify({ 'rulz-trainer': { dir: trainerDir, version: 'abc1234' } }))
  }
  const photo = join(picsDir, 'person.png')
  writeFileSync(photo, 'x')
  const w = {
    root,
    appDataDir,
    trainerDir,
    picsDir,
    tests: [] as TestStatus[],
    children: [] as FakeChild[],
    hold: opts.hold ?? false,
    checkReply: { event: 'check', contract: 1, version: '4.117.0', models: { face: { present: true, mb: 300 }, secondFace: { present: false, mb: 460 }, body: { present: true, mb: 800 } } },
    log: [] as string[],
    events: [] as LikenessRecord[][],
    trashed: [] as string[],
    trashFails: false,
    picks: [] as string[],
    timers: new Timers(),
    clock: { t: 1000 },
    photo
  } as unknown as World

  const spawn: SpawnLike = (_cmd, args) => {
    const child = new FakeChild()
    child.args = args
    w.children.push(child)
    const mode = args[2]
    const auto = !w.hold // decided when it starts
    setImmediate(() => {
      if (mode === 'check') {
        child.line(w.checkReply)
        child.emit('close', 0)
      } else if (mode === 'download') {
        child.line({ event: 'progress', step: 'Downloading', done: 1, total: 2 })
        child.line({ event: 'done' })
        child.emit('close', 0)
      } else if (mode === 'score' && auto) w.finish(child)
    })
    return child as unknown as ChildLike
  }
  w.finish = (child: FakeChild): void => {
    if (w.failScore) {
      child.line(w.failScore)
      child.emit('close', 2)
      return
    }
    child.line({ event: 'progress', step: 'Reading the reference photos', done: 1, total: 4 })
    const req = JSON.parse(readFileSync(child.arg('--request'), 'utf8')) as { images: { id: string; group: string }[] }
    writeFileSync(child.arg('--out'), JSON.stringify(resultFor(req)))
    child.line({ event: 'done' })
    child.emit('close', 0)
  }
  w.setTests = (list) => {
    w.tests = list
    w.svc.testsChanged(list)
  }
  const svc = createLikenessService({
    appDataDir,
    appData,
    packaged: false,
    env: {},
    spawn,
    timers: w.timers,
    now: () => ++w.clock.t,
    tempDir: root,
    listTests: () => w.tests,
    filePath: (itemId) => {
      const p = join(picsDir, `${itemId}.png`)
      return existsSync(p) ? p : null
    },
    trash: async (ids) => {
      if (w.trashFails) return { trashed: [], failed: ids.map((id) => ({ id, error: 'in use' })) }
      w.trashed.push(...ids)
      return { trashed: ids, failed: [] }
    },
    pick: async () => w.picks,
    onRecords: (r) => {
      w.log.push('likeness')
      w.events.push(r)
    },
    refresh: () => {
      w.log.push('refresh')
      // the real test service answers a refresh with its list: the service must not loop on it
      w.svc.testsChanged(w.tests)
    },
    stateTtlMs: 5000
  })
  w.svc = svc
  worlds.push(w)
  opts.existing?.(w, appDataDir)
  return w
}

/** Makes the pictures of a test's cells (the files the service looks for). */
function pictures(w: World, t: TestStatus): void {
  t.cells.forEach((c) => {
    if (c.itemId) writeFileSync(join(w.picsDir, `${c.itemId}.png`), 'png')
  })
}

async function person(w: World, name = 'Ann'): Promise<string> {
  w.picks = [w.photo]
  await w.svc.people.pick('files')
  const list = await w.svc.people.save({ name, photos: [w.photo], bodyPhotos: [] })
  return list[list.length - 1].id
}

const phaseOf = async (w: World, id: string): Promise<string | undefined> => (await w.svc.get(id))?.phase
const phaseIs = (w: World, id: string, phase: string): (() => boolean) => {
  return () => w.events.length > 0 && w.events[w.events.length - 1].find((r) => r.testId === id)?.phase === phase
}

// ---- the state of the scorer ----------------------------------------------------------------------------------------------
describe('state', () => {
  it('is unavailable with one plain sentence when the Trainer is not installed, too old, or has no python', async () => {
    const a = setup({ installed: false })
    expect(await a.svc.state()).toEqual({ state: 'unavailable', reason: expect.stringMatching(/not installed/) })
    const b = setup({ version: '4.100.0' })
    const s = (await b.svc.state()) as { reason: string }
    expect(s.reason).toMatch(/4\.100\.0.*4\.117\.0/)
    expect(b.children).toHaveLength(0) // not started: too old
  })

  it('is ready, or needs models, from the check command; models count in MB', async () => {
    const a = setup()
    expect(await a.svc.state()).toEqual({ state: 'ready', trainerVersion: '4.117.0', secondFace: false, missingMB: 460 })
    expect(a.children[0].args).toEqual(['-m', 'rulztrainer.scorecli', 'check', '--watch-stdin'])
    const b = setup()
    ;(b.checkReply as { models: { body: { present: boolean } } }).models.body.present = false
    expect(await b.svc.state()).toEqual({ state: 'needs-models', trainerVersion: '4.117.0', secondFace: false, missingMB: 1260 })
  })

  it('reuses an answer for a few seconds and asks once for calls made together', async () => {
    const w = setup()
    const [a, b] = await Promise.all([w.svc.state(), w.svc.state()])
    expect(a).toBe(b)
    expect(w.children).toHaveLength(1)
    await w.svc.state()
    expect(w.children).toHaveLength(1)
    w.clock.t += 6000
    await w.svc.state()
    expect(w.children).toHaveLength(2)
  })

  it('does not start, another contract, and a command that fails are each one sentence', async () => {
    const a = setup()
    ;(a.checkReply as { contract: number }).contract = 2
    expect(((await a.svc.state()) as { reason: string }).reason).toMatch(/same scoring version/)
    const b = setup()
    b.checkReply = { event: 'error', code: 'failed', message: 'Something broke.' }
    expect(await b.svc.state()).toEqual({ state: 'unavailable', reason: 'Something broke.' })
  })
})

// ---- people ---------------------------------------------------------------------------------------------------------------
describe('people', () => {
  it('saves only paths the dialog returned (or the person already has), that exist', async () => {
    const w = setup()
    await expect(w.svc.people.save({ name: 'Ann', photos: [w.photo], bodyPhotos: [] })).rejects.toThrow(/choose/)
    w.picks = [w.photo]
    expect(await w.svc.people.pick('files')).toEqual([w.photo])
    const list = await w.svc.people.save({ name: ' Ann ', photos: [w.photo], bodyPhotos: [] })
    expect(list).toHaveLength(1)
    expect(list[0]).toMatchObject({ name: 'Ann', photos: [w.photo], bodyPhotos: [] })
    expect(JSON.parse(readFileSync(join(w.appDataDir, 'likeness-people.json'), 'utf8')).people).toHaveLength(1)

    // a new session: the stored path is still allowed for that person, and for nobody else
    const again = setup({ reuse: w })
    const id = (await again.svc.people.list())[0].id
    const renamed = await again.svc.people.save({ id, name: 'Anna', photos: [w.photo], bodyPhotos: [] })
    expect(renamed).toHaveLength(1)
    expect(renamed[0].name).toBe('Anna')
    await expect(again.svc.people.save({ name: 'Bob', photos: [w.photo], bodyPhotos: [] })).rejects.toThrow(/choose/)

    // a picked path that is gone
    const gone = join(w.picsDir, 'gone.png')
    again.picks = [gone]
    await again.svc.people.pick('files')
    await expect(again.svc.people.save({ name: 'Bob', photos: [gone], bodyPhotos: [] })).rejects.toThrow(/not there/)
  })

  it('checks the name and the number and form of the paths', async () => {
    const w = setup()
    w.picks = [w.photo]
    await w.svc.people.pick('files')
    const ok = { name: 'A', photos: [w.photo], bodyPhotos: [] as string[] }
    for (const bad of [
      { ...ok, name: '   ' },
      { ...ok, name: 'x'.repeat(61) },
      { ...ok, photos: [] },
      { ...ok, photos: Array.from({ length: 101 }, (_, i) => `${w.photo}${i}`) },
      { ...ok, bodyPhotos: Array.from({ length: 101 }, (_, i) => `${w.photo}${i}`) },
      { ...ok, photos: ['relative/a.png'] }
    ]) await expect(w.svc.people.save(bad), JSON.stringify(bad).slice(0, 60)).rejects.toThrow()
    expect(await w.svc.people.list()).toEqual([])
  })

  it('removes a person; a record keeps its own copy', async () => {
    const w = setup()
    const id = await person(w)
    const t = mkTest('t1', ['running', 'running'])
    w.setTests([t])
    w.svc.start()
    w.svc.attach('t1', id)
    await w.svc.people.remove(id)
    expect(await w.svc.people.list()).toEqual([])
    expect((await w.svc.get('t1'))?.person).toMatchObject({ id, name: 'Ann', photos: [w.photo] })
  })

  it('keeps an unreadable people file as .bad and never writes over it', async () => {
    const w = setup()
    writeFileSync(join(w.appDataDir, 'likeness-people.json'), '{ not json')
    const again = setup({ reuse: w })
    expect(await again.svc.people.list()).toEqual([])
    const bad = readdirSync(w.appDataDir).filter((f) => f.endsWith('.bad'))
    expect(bad).toHaveLength(1)
    expect(readFileSync(join(w.appDataDir, bad[0]), 'utf8')).toBe('{ not json')
  })
})

// ---- the flow -------------------------------------------------------------------------------------------------------------
describe('flow', () => {
  it('waits for the pictures, then scores them, and holds the grid until it is done', async () => {
    const w = setup()
    const pid = await person(w)
    w.setTests([mkTest('t1', ['running', 'queued'])])
    w.svc.start()
    w.svc.attach('t1', pid)
    expect(await phaseOf(w, 't1')).toBe('waiting')
    expect(w.svc.holdGrid('t1')).toBe(true)
    expect(w.children).toHaveLength(0)

    const done = mkTest('t1', ['done', 'done'])
    pictures(w, done)
    w.setTests([done])
    await waitFor(phaseIs(w, 't1', 'done'), 4000, 'scoring done')
    expect(w.svc.holdGrid('t1')).toBe(false)

    const score = w.children[0]
    expect(score.args.slice(0, 3)).toEqual(['-m', 'rulztrainer.scorecli', 'score'])
    expect(score.args).toContain('--watch-stdin')
    const rec = (await w.svc.get('t1')) as LikenessRecord
    expect(rec.result?.cells.map((c) => c?.overall)).toEqual([10, 70])
    expect(rec.result?.columns.map((c) => [c.pictures, c.baseline])).toEqual([[1, true], [1, false]])
    expect(rec.step).toBeUndefined()
    expect(rec.error).toBeUndefined()
    // the request had both pictures, group = column, the baseline cell marked
    // (the temp folder is gone by now: read it from what the service wrote to disk)
    expect(JSON.parse(readFileSync(join(w.appDataDir, 'likeness', 't1.json'), 'utf8')).phase).toBe('done')
    expect(readdirSync(w.root).filter((f) => f.startsWith('rulz-studio-likeness-'))).toHaveLength(0)
  })

  it('sends the likeness event first and then refreshes, on every change', async () => {
    const w = setup()
    const pid = await person(w)
    w.setTests([mkTest('t1', ['running', 'queued'])])
    w.svc.start()
    w.log.length = 0
    w.svc.attach('t1', pid)
    expect(w.log.slice(0, 2)).toEqual(['likeness', 'refresh'])
    const d = mkTest('t1', ['done', 'done'])
    pictures(w, d)
    w.log.length = 0
    w.setTests([d])
    await waitFor(phaseIs(w, 't1', 'done'), 4000)
    // every refresh follows a likeness event, never the other way round
    w.log.forEach((entry, i) => {
      if (entry === 'refresh') expect(w.log.slice(0, i)).toContain('likeness')
    })
    expect(w.log[0]).toBe('likeness')
    expect(w.log.filter((e) => e === 'likeness').length).toBe(w.log.filter((e) => e === 'refresh').length)
  })

  it('removes a waiting record when no picture came out', async () => {
    const w = setup()
    const pid = await person(w)
    w.setTests([mkTest('t1', ['running', 'running'])])
    w.svc.start()
    w.svc.attach('t1', pid)
    expect(existsSync(join(w.appDataDir, 'likeness', 't1.json'))).toBe(true)
    w.setTests([mkTest('t1', ['failed', 'cancelled'])])
    expect(await w.svc.get('t1')).toBeNull()
    expect(existsSync(join(w.appDataDir, 'likeness', 't1.json'))).toBe(false)
    expect(w.svc.holdGrid('t1')).toBe(false)
  })

  it('scores one test at a time, in the order they became ready', async () => {
    const w = setup({ hold: true })
    const pid = await person(w)
    const a = mkTest('a', ['done', 'done'])
    const b = mkTest('b', ['done', 'done'])
    pictures(w, a)
    pictures(w, b)
    w.setTests([a, b])
    w.svc.start()
    w.svc.attach('a', pid)
    w.svc.attach('b', pid)
    await waitFor(() => w.children.some((c) => c.args[2] === 'score'), 4000)
    const scores = (): FakeChild[] => w.children.filter((c) => c.args[2] === 'score')
    expect(scores()).toHaveLength(1)
    expect(await phaseOf(w, 'a')).toBe('scoring')
    expect(await phaseOf(w, 'b')).toBe('queued')
    w.finish(scores()[0])
    await waitFor(() => scores().length === 2, 4000, 'the second scoring')
    expect(await phaseOf(w, 'a')).toBe('done')
    expect(await phaseOf(w, 'b')).toBe('scoring')
    w.finish(scores()[1])
    await waitFor(phaseIs(w, 'b', 'done'), 4000)
  })

  it('shows progress while scoring', async () => {
    const w = setup({ hold: true })
    const pid = await person(w)
    const a = mkTest('a', ['done', 'done'])
    pictures(w, a)
    w.setTests([a])
    w.svc.start()
    w.svc.attach('a', pid)
    await waitFor(() => w.children.length === 1, 4000)
    w.children[0].line({ event: 'progress', step: 'Scoring the pictures', done: 1, total: 4 })
    const rec = (await w.svc.get('a')) as LikenessRecord
    expect(rec).toMatchObject({ phase: 'scoring', step: 'Scoring the pictures', progress: 0.25 })
  })

  it('fails with one plain sentence: an error event, a bad result, no pictures on disk, a missing photo', async () => {
    const w = setup()
    w.failScore = { event: 'error', code: 'missing-models', message: 'The face model is not downloaded.' }
    const pid = await person(w)
    const a = mkTest('a', ['done', 'done'])
    pictures(w, a)
    w.setTests([a])
    w.svc.start()
    w.svc.attach('a', pid)
    await waitFor(phaseIs(w, 'a', 'failed'), 4000)
    expect(((await w.svc.get('a')) as LikenessRecord).error).toBe('The face model is not downloaded.')
    expect(w.svc.holdGrid('a')).toBe(false)

    // a result that does not fit (garbage in the file)
    const w2 = setup({ hold: true })
    const pid2 = await person(w2)
    const b = mkTest('b', ['done', 'done'])
    pictures(w2, b)
    w2.setTests([b])
    w2.svc.start()
    w2.svc.attach('b', pid2)
    await waitFor(() => w2.children.length === 1, 4000)
    writeFileSync(w2.children[0].arg('--out'), JSON.stringify({ contract: 1 }))
    w2.children[0].line({ event: 'done' })
    w2.children[0].emit('close', 0)
    await waitFor(phaseIs(w2, 'b', 'failed'), 4000)
    expect(((await w2.svc.get('b')) as LikenessRecord).error).toMatch(/could not be used/)

    // no picture file is left
    const w3 = setup()
    const pid3 = await person(w3)
    w3.setTests([mkTest('c', ['done', 'done'])]) // the files were never made
    w3.svc.start()
    w3.svc.attach('c', pid3)
    await waitFor(phaseIs(w3, 'c', 'failed'), 4000)
    expect(((await w3.svc.get('c')) as LikenessRecord).error).toMatch(/nothing to score/)
    expect(w3.children).toHaveLength(0)
  })

  it('cancel while scoring: cancelled at once, stdin closed, killed 3 s later; the late outcome changes nothing', async () => {
    const w = setup({ hold: true })
    const pid = await person(w)
    const a = mkTest('a', ['done', 'done'])
    pictures(w, a)
    w.setTests([a])
    w.svc.start()
    w.svc.attach('a', pid)
    await waitFor(() => w.children.length === 1, 4000)
    await w.svc.cancel('a')
    expect(await phaseOf(w, 'a')).toBe('cancelled')
    expect(w.children[0].stdinEnded).toBe(true)
    expect(w.children[0].killed).toBe(false)
    w.timers.advance(3000)
    expect(w.children[0].killed).toBe(true)
    await new Promise((r) => setTimeout(r, 20))
    expect(await phaseOf(w, 'a')).toBe('cancelled')
    expect(w.svc.holdGrid('a')).toBe(false)
  })

  it('cancel of a queued or waiting record is cancelled too; a finished one is left alone', async () => {
    const w = setup({ hold: true })
    const pid = await person(w)
    w.setTests([mkTest('a', ['running', 'running'])])
    w.svc.start()
    w.svc.attach('a', pid)
    await w.svc.cancel('a')
    expect(await phaseOf(w, 'a')).toBe('cancelled')
    await w.svc.cancel('a')
    await w.svc.cancel('nope')
    expect(await phaseOf(w, 'a')).toBe('cancelled')
  })

  it('a test that is removed: its scoring is ended and its record file deleted', async () => {
    const w = setup({ hold: true })
    const pid = await person(w)
    const a = mkTest('a', ['done', 'done'])
    pictures(w, a)
    w.setTests([a])
    w.svc.start()
    w.svc.attach('a', pid)
    await waitFor(() => w.children.length === 1, 4000)
    expect(existsSync(join(w.appDataDir, 'likeness', 'a.json'))).toBe(true)
    w.setTests([])
    expect(await w.svc.get('a')).toBeNull()
    expect(existsSync(join(w.appDataDir, 'likeness', 'a.json'))).toBe(false)
    expect(w.children[0].stdinEnded).toBe(true)
    w.children[0].emit('close', 3)
    await new Promise((r) => setTimeout(r, 20))
    expect(await w.svc.list()).toEqual([])
  })

  it('the person is copied into the record', async () => {
    const w = setup({ hold: true })
    const pid = await person(w)
    const a = mkTest('a', ['done', 'done'])
    pictures(w, a)
    w.setTests([a])
    w.svc.start()
    w.svc.attach('a', pid)
    await w.svc.people.save({ id: pid, name: 'Changed', photos: [w.photo], bodyPhotos: [] })
    await w.svc.people.remove(pid)
    expect((await w.svc.get('a'))?.person.name).toBe('Ann')
    await waitFor(() => w.children.length === 1, 4000)
    w.finish(w.children[0])
    await waitFor(phaseIs(w, 'a', 'done'), 4000)
    expect((await w.svc.get('a'))?.person.name).toBe('Ann')
  })
})

// ---- scoring an old test again ----------------------------------------------------------------------------------------------
describe('score()', () => {
  it('queues at once when the pictures are done, waits otherwise, refuses when none is left or it is under way', async () => {
    const w = setup()
    const pid = await person(w)
    const a = mkTest('a', ['done', 'done'])
    pictures(w, a)
    w.setTests([a, mkTest('b', ['running', 'queued']), mkTest('c', ['failed', 'gone'])])
    w.svc.start()
    await w.svc.score('a', pid)
    await waitFor(phaseIs(w, 'a', 'done'), 4000)
    await w.svc.score('b', pid)
    expect(await phaseOf(w, 'b')).toBe('waiting')
    await expect(w.svc.score('b', pid)).rejects.toThrow(/already being scored/)
    await expect(w.svc.score('c', pid)).rejects.toThrow(/left to score/)
    await expect(w.svc.score('zzz', pid)).rejects.toThrow(/not in the list/)
    await expect(w.svc.score('a', 'nobody')).rejects.toThrow(/person/)
    expect(await w.svc.get('c')).toBeNull()
  })

  it('keeps the older result until the new one is in, and goes back to it when cancelled', async () => {
    const w = setup()
    const first = await person(w, 'Ann')
    const a = mkTest('a', ['done', 'done'])
    pictures(w, a)
    w.setTests([a])
    w.svc.start()
    await w.svc.score('a', first)
    await waitFor(phaseIs(w, 'a', 'done'), 4000)
    const old = (await w.svc.get('a')) as LikenessRecord
    expect(old.result).toBeDefined()

    // a second person, scored while the scoring is held
    w.hold = true
    w.picks = [w.photo]
    const list = await w.svc.people.save({ name: 'Bea', photos: [w.photo], bodyPhotos: [] })
    const second = list[list.length - 1].id
    await w.svc.score('a', second)
    await waitFor(() => w.children.filter((c) => c.args[2] === 'score').length === 2, 4000)
    const mid = (await w.svc.get('a')) as LikenessRecord
    expect(mid.phase).toBe('scoring')
    expect(mid.person.name).toBe('Bea')
    expect(mid.result).toEqual(old.result)

    await w.svc.cancel('a')
    const back = (await w.svc.get('a')) as LikenessRecord
    expect(back.phase).toBe('done')
    expect(back.person.name).toBe('Ann') // the result belongs to the first person
    expect(back.result).toEqual(old.result)
  })

  it('a failed new scoring keeps the older result', async () => {
    const w = setup()
    const pid = await person(w)
    const a = mkTest('a', ['done', 'done'])
    pictures(w, a)
    w.setTests([a])
    w.svc.start()
    await w.svc.score('a', pid)
    await waitFor(phaseIs(w, 'a', 'done'), 4000)
    w.failScore = { event: 'error', code: 'failed', message: 'It broke.' }
    await w.svc.score('a', pid)
    await waitFor(phaseIs(w, 'a', 'failed'), 4000)
    const rec = (await w.svc.get('a')) as LikenessRecord
    expect(rec.error).toBe('It broke.')
    expect(rec.result).toBeDefined()
  })
})

// ---- restart ----------------------------------------------------------------------------------------------------------------
describe('restart', () => {
  it('starts queued and scoring records again, lets waiting ones go on, and deletes records of tests that are gone', async () => {
    const first = setup({ hold: true })
    const pid = await person(first)
    const a = mkTest('a', ['done', 'done'])
    const b = mkTest('b', ['done', 'done'])
    pictures(first, a)
    pictures(first, b)
    first.setTests([a, b, mkTest('w', ['running', 'running']), mkTest('gone', ['running', 'running'])])
    first.svc.start()
    for (const id of ['a', 'b', 'w', 'gone']) first.svc.attach(id, pid)
    await waitFor(() => first.children.length === 1, 4000)
    expect(await phaseOf(first, 'a')).toBe('scoring')
    expect(await phaseOf(first, 'b')).toBe('queued')
    const quit = first.svc.stop() // quit: the child is ended, the record stays as it was
    expect(first.children[0].stdinEnded).toBe(true)
    first.timers.advance(1500)
    await quit
    const onDisk = JSON.parse(readFileSync(join(first.appDataDir, 'likeness', 'a.json'), 'utf8')) as LikenessRecord
    expect(onDisk.phase).toBe('scoring')

    const second = setup({ reuse: first, hold: true })
    second.setTests([a, b, mkTest('w', ['running', 'running'])]) // 'gone' no longer exists
    // before start() nothing happens, and the grid already waits
    expect(second.svc.holdGrid('a')).toBe(true)
    expect(second.children).toHaveLength(0)
    second.svc.start()
    await waitFor(() => second.children.length === 1, 4000)
    expect(await phaseOf(second, 'a')).toBe('scoring') // in its old place, before b
    expect(await phaseOf(second, 'b')).toBe('queued')
    expect(await phaseOf(second, 'w')).toBe('waiting')
    expect(await phaseOf(second, 'gone')).toBeUndefined()
    // a record whose test is not in the list at start is left out, but its file stays (the list may be unreadable)
    expect(existsSync(join(second.appDataDir, 'likeness', 'gone.json'))).toBe(true)
    second.hold = false
    second.finish(second.children[0])
    await waitFor(phaseIs(second, 'b', 'done'), 4000, 'both scored')
    expect(await phaseOf(second, 'a')).toBe('done')
  })

  it('keeps an unreadable record as .bad', async () => {
    const first = setup()
    mkdirSync(join(first.appDataDir, 'likeness'), { recursive: true })
    writeFileSync(join(first.appDataDir, 'likeness', 'x.json'), '{ broken')
    const second = setup({ reuse: first })
    expect(await second.svc.list()).toEqual([])
    const names = readdirSync(join(first.appDataDir, 'likeness'))
    expect(names.filter((n) => n.endsWith('.bad'))).toHaveLength(1)
    expect(names).not.toContain('x.json')
  })

  it('on stop the record is not turned into failed or cancelled, and nothing starts afterwards', async () => {
    const w = setup({ hold: true })
    const pid = await person(w)
    const a = mkTest('a', ['done', 'done'])
    const b = mkTest('b', ['done', 'done'])
    pictures(w, a)
    pictures(w, b)
    w.setTests([a, b])
    w.svc.start()
    w.svc.attach('a', pid)
    w.svc.attach('b', pid)
    await waitFor(() => w.children.length === 1, 4000)
    const stopped = w.svc.stop()
    w.timers.advance(1500)
    await stopped
    expect(await phaseOf(w, 'a')).toBe('scoring')
    expect(await phaseOf(w, 'b')).toBe('queued')
    expect(w.children).toHaveLength(1)
  })
})

// ---- the grid -------------------------------------------------------------------------------------------------------------------
describe('grid', () => {
  async function scored(): Promise<{ w: World; at: number }> {
    const w = setup()
    const pid = await person(w)
    const a = mkTest('a', ['done', 'done'], 'a-1')
    pictures(w, a)
    w.setTests([a])
    w.svc.start()
    await w.svc.score('a', pid)
    await waitFor(phaseIs(w, 'a', 'done'), 4000)
    return { w, at: ((await w.svc.get('a')) as LikenessRecord).result!.at }
  }

  it('holdGrid is true only for waiting, queued and scoring records of a test with no grid yet', async () => {
    const w = setup({ hold: true })
    const pid = await person(w)
    const a = mkTest('a', ['done', 'done'])
    pictures(w, a)
    w.setTests([a])
    w.svc.start()
    expect(w.svc.holdGrid('a')).toBe(false) // no record
    w.svc.attach('a', pid)
    await waitFor(() => w.children.length === 1, 4000)
    expect(w.svc.holdGrid('a')).toBe(true) // scoring
    w.setTests([mkTest('a', ['done', 'done'], 'a-1')]) // the test has a grid
    expect(w.svc.holdGrid('a')).toBe(false)
    expect(w.svc.holdGrid('other')).toBe(false)
  })

  it('records which scores the saved grid shows, only when they are the current ones', async () => {
    const { w, at } = await scored()
    w.svc.gridSaved('a', at - 1)
    expect((await w.svc.get('a'))?.gridScoresAt).toBeUndefined()
    w.svc.gridSaved('a', undefined)
    expect((await w.svc.get('a'))?.gridScoresAt).toBeUndefined()
    w.svc.gridSaved('a', at)
    expect((await w.svc.get('a'))?.gridScoresAt).toBe(at)
    expect(JSON.parse(readFileSync(join(w.appDataDir, 'likeness', 'a.json'), 'utf8')).gridScoresAt).toBe(at)
    w.svc.gridSaved('nope', at)
  })

  it('redrawGrid moves the grid to the Recycle Bin and forgets which scores it showed', async () => {
    const { w, at } = await scored()
    w.svc.gridSaved('a', at)
    await w.svc.redrawGrid('a')
    expect(w.trashed).toEqual(['a-1'])
    expect((await w.svc.get('a'))?.gridScoresAt).toBeUndefined()
    expect((await w.svc.get('a'))?.result?.at).toBe(at)
  })

  it('refuses without a grid or without scores, and a failed trash changes nothing', async () => {
    const { w, at } = await scored()
    w.svc.gridSaved('a', at)
    w.trashFails = true
    await expect(w.svc.redrawGrid('a')).rejects.toThrow(/Recycle Bin: in use/)
    expect((await w.svc.get('a'))?.gridScoresAt).toBe(at)
    w.setTests([mkTest('a', ['done', 'done'])]) // no grid
    w.trashFails = false
    await expect(w.svc.redrawGrid('a')).rejects.toThrow(/no grid/)
    await expect(w.svc.redrawGrid('zzz')).rejects.toThrow(/no scores/)
    expect(w.trashed).toEqual([])
  })
})

// ---- downloading models ----------------------------------------------------------------------------------------------------
describe('downloadModels', () => {
  it('runs the download command once for calls made together, then answers with the new state', async () => {
    const w = setup()
    const [a, b] = await Promise.all([w.svc.downloadModels(), w.svc.downloadModels()])
    expect(a).toBe(b)
    expect(w.children.filter((c) => c.args[2] === 'download')).toHaveLength(1)
    expect((a as ScorerState).state).toBe('ready')
  })

  it('is refused while a scoring runs, and no scoring starts while it downloads', async () => {
    const w = setup({ hold: true })
    const pid = await person(w)
    const a = mkTest('a', ['done', 'done'])
    pictures(w, a)
    w.setTests([a])
    w.svc.start()
    w.svc.attach('a', pid)
    await waitFor(() => w.children.length === 1, 4000)
    await expect(w.svc.downloadModels()).rejects.toThrow(/running/)
    w.finish(w.children[0])
    await waitFor(phaseIs(w, 'a', 'done'), 4000)

    const b = mkTest('b', ['done', 'done'])
    pictures(w, b)
    w.setTests([a, b])
    const d = w.svc.downloadModels()
    w.svc.attach('b', pid)
    expect(w.children.filter((c) => c.args[2] === 'score')).toHaveLength(1) // b is queued, not started
    await d
    await waitFor(() => w.children.filter((c) => c.args[2] === 'score').length === 2, 4000, 'b started after the download')
  })

  it('says why in one sentence when the Trainer is missing', async () => {
    const w = setup({ installed: false })
    await expect(w.svc.downloadModels()).rejects.toThrow(/not installed/)
  })
})

// ---- review fixes ---------------------------------------------------------------------------------------------------------------
describe('review fixes', () => {
  it('an empty test list at start (an unreadable tests.json) keeps every record file; a removed test that was seen deletes it', async () => {
    const first = setup({ hold: true })
    const pid = await person(first)
    const a = mkTest('a', ['running', 'running'])
    first.setTests([a])
    first.svc.start()
    first.svc.attach('a', pid)
    const file = join(first.appDataDir, 'likeness', 'a.json')
    expect(existsSync(file)).toBe(true)

    const second = setup({ reuse: first, hold: true })
    second.tests = [] // tests.json could not be read
    second.svc.start()
    expect(await second.svc.list()).toEqual([])
    expect(second.svc.holdGrid('a')).toBe(false) // left out of memory: not shown, not scored
    expect(existsSync(file)).toBe(true)
    second.setTests([]) // later lists do not delete what was never in a list
    expect(existsSync(file)).toBe(true)

    const third = setup({ reuse: first, hold: true })
    third.tests = [a]
    third.svc.start()
    expect(await phaseOf(third, 'a')).toBe('waiting')
    third.setTests([]) // the test was in the list and is removed now
    expect(existsSync(file)).toBe(false)
  })

  it('a failed new scoring keeps the older result and the person it belongs to', async () => {
    const w = setup()
    const ann = await person(w, 'Ann')
    const a = mkTest('a', ['done', 'done'])
    pictures(w, a)
    w.setTests([a])
    w.svc.start()
    await w.svc.score('a', ann)
    await waitFor(phaseIs(w, 'a', 'done'), 4000)
    const old = (await w.svc.get('a')) as LikenessRecord
    const bea = (await w.svc.people.save({ name: 'Bea', photos: [w.photo], bodyPhotos: [] })).find((p) => p.name === 'Bea')!.id
    w.failScore = { event: 'error', code: 'failed', message: 'It broke.' }
    await w.svc.score('a', bea)
    await waitFor(phaseIs(w, 'a', 'failed'), 4000)
    const rec = (await w.svc.get('a')) as LikenessRecord
    expect(rec.person.name).toBe('Ann')
    expect(rec.result).toEqual(old.result)
    expect(JSON.parse(readFileSync(join(w.appDataDir, 'likeness', 'a.json'), 'utf8')).previousPerson).toBeUndefined()
  })

  it('stop() ends a check that is running', async () => {
    const w = setup()
    const s = w.svc.state()
    expect(w.children).toHaveLength(1)
    const quit = w.svc.stop()
    expect(w.children[0].stdinEnded).toBe(true)
    w.timers.advance(1500)
    await quit
    expect(await s).toMatchObject({ state: 'unavailable' })
  })

  it('a record that could not be written is written again at the next change and at stop, and the grid is released meanwhile', async () => {
    const w = setup({ hold: true })
    const pid = await person(w)
    const a = mkTest('a', ['running', 'running'])
    w.setTests([a])
    w.svc.start()
    const dir = join(w.appDataDir, 'likeness')
    writeFileSync(dir, 'in the way') // a file where the folder should be
    const quiet = vi.spyOn(console, 'error').mockImplementation(() => undefined)
    try {
      w.svc.attach('a', pid)
      expect(w.svc.holdGrid('a')).toBe(true)
      await w.svc.cancel('a') // phase changes in memory although nothing can be written
      expect(await phaseOf(w, 'a')).toBe('cancelled')
      expect(w.svc.holdGrid('a')).toBe(false)
      rmSync(dir)
      const b = mkTest('b', ['running', 'running'])
      w.setTests([a, b])
      w.svc.attach('b', pid) // the next change
      expect(JSON.parse(readFileSync(join(dir, 'a.json'), 'utf8')).phase).toBe('cancelled')
      expect(existsSync(join(dir, 'b.json'))).toBe(true)

      // and at stop
      writeFileSync(join(w.appDataDir, 'likeness', 'a.json.tmp'), '') // harmless litter
      rmSync(join(dir, 'a.json'))
      mkdirSync(join(dir, 'a.json')) // a folder where the file goes: the write fails
      await w.svc.cancel('b')
      rmSync(join(dir, 'a.json'), { recursive: true })
      await w.svc.stop()
      expect(existsSync(join(dir, 'b.json'))).toBe(true)
      expect(JSON.parse(readFileSync(join(dir, 'b.json'), 'utf8')).phase).toBe('cancelled')
    } finally {
      quiet.mockRestore()
    }
  })

  it('a folder that cannot be removed does not turn a finished scoring into a failure', async () => {
    const w = setup()
    const pid = await person(w)
    const a = mkTest('a', ['done', 'done'])
    pictures(w, a)
    w.setTests([a])
    w.svc.start()
    const quiet = vi.spyOn(console, 'warn').mockImplementation(() => undefined)
    rm.fail = true
    try {
      await w.svc.score('a', pid)
      await waitFor(phaseIs(w, 'a', 'done'), 4000)
      expect(((await w.svc.get('a')) as LikenessRecord).result).toBeDefined()
    } finally {
      rm.fail = false
      quiet.mockRestore()
    }
  })
})
