// Speed audit of 2026-12-28: how often jobs.json is written, how often ended jobs are looked at, which index a library
// query takes, and what the window is sent.
import { existsSync, mkdirSync, readFileSync, readdirSync, rmSync, writeFileSync } from 'node:fs'
import { dirname, join, resolve } from 'node:path'
import { DatabaseSync } from 'node:sqlite'
import { afterEach, describe, expect, it, vi } from 'vitest'
import type { GalleryQuery } from '@shared/gallery'
import type { Job, LibraryItem } from '@shared/types'
import { writeAtomicSync } from '../src/main/atomicFile'
import type { Library } from '../src/main/contracts'
import { createLoraCatalog } from '../src/main/integrations/loras'
import { createHandlers, type IpcDeps } from '../src/main/ipc'
import { LibraryIndex } from '../src/main/library/db'
import { loadState, saveState } from '../src/main/scheduler/jobs'
import { loadSettings } from '../src/main/settings'
import { createTestService } from '../src/main/tests'
import { makeTempDir, removeDir, waitFor } from './helpers/fakeClient'
import { createHarness, makeSettings, seededRandom, type Harness, type HarnessOptions } from './helpers/fakeRecipes'

const disk = vi.hoisted(() => ({
  /** Every write of jobs.json. */
  jobs: 0,
  /** The next this many renames are refused, as Windows does while a virus scanner holds the file. */
  refuse: 0,
  /** The next this many deletes of a temp file are refused too: the scanner looks at that one. */
  held: 0,
  /** Counts the reads of `state` of the ended jobs that loadState gives. */
  spy: false,
  reads: 0
}))
vi.mock('node:fs', async (original) => {
  const real = await original<typeof import('node:fs')>()
  const writeFileSync = ((...a: Parameters<typeof real.writeFileSync>) => {
    if (String(a[0]).endsWith('jobs.json.tmp')) disk.jobs++
    return real.writeFileSync(...a)
  }) as typeof real.writeFileSync
  const renameSync = ((...a: Parameters<typeof real.renameSync>) => {
    if (disk.refuse > 0) {
      disk.refuse--
      throw Object.assign(new Error('EPERM: operation not permitted, rename'), { code: 'EPERM' })
    }
    return real.renameSync(...a)
  }) as typeof real.renameSync
  const rmSync = ((...a: Parameters<typeof real.rmSync>) => {
    if (disk.held > 0 && String(a[0]).endsWith('.tmp')) {
      disk.held--
      throw Object.assign(new Error('EBUSY: resource busy or locked, rm'), { code: 'EBUSY' })
    }
    return real.rmSync(...a)
  }) as typeof real.rmSync
  return { ...real, writeFileSync, renameSync, rmSync, default: { ...real, writeFileSync, renameSync, rmSync } }
})
vi.mock('../src/main/scheduler/jobs', async (original) => {
  const real = await original<typeof import('../src/main/scheduler/jobs')>()
  return {
    ...real,
    loadState: (file: string) => {
      const saved = real.loadState(file)
      if (disk.spy)
        for (const j of saved.jobs) {
          let state = j.state
          Object.defineProperty(j, 'state', {
            enumerable: true,
            configurable: true,
            get: () => (disk.reads++, state),
            set: (v: Job['state']) => (state = v)
          })
        }
      return saved
    }
  }
})

const open: Harness[] = []
const dirs: string[] = []
const wait = (ms: number): Promise<void> => new Promise((r) => setTimeout(r, ms))

afterEach(() => {
  vi.restoreAllMocks()
  disk.refuse = 0
  disk.held = 0
  disk.spy = false
  for (const h of open.splice(0)) h.close(true)
  for (const d of dirs.splice(0)) removeDir(d)
})

function temp(): string {
  const d = makeTempDir()
  dirs.push(d)
  return d
}

function harness(o: HarnessOptions = {}): Harness {
  const h = createHarness({ servers: [{ name: 'only' }], ...o })
  open.push(h)
  dirs.push(h.root)
  return h
}

describe('jobs.json is written only for what a restart needs', () => {
  it('not for the steps between the start and the end of sampling, which the window still gets', async () => {
    const h = harness()
    await h.scheduler.start()
    const id = h.submit({}).jobIds[0]
    await waitFor(() => h.job(id).state === 'queued', 4000, 'queued')
    h.fakes[0].startNext()
    await waitFor(() => h.job(id).state === 'running', 4000, 'running')
    const pid = h.job(id).promptId as string
    const saved = (): Job | undefined => loadState(join(h.appData, 'jobs.json')).jobs.find((j) => j.id === id)

    h.fakes[0].progress(pid, 1, 20)
    await waitFor(() => saved()?.sampling?.startedAt !== undefined, 4000, 'the start of sampling on disk')
    await wait(300) // the writes of the changes so far have settled
    const before = disk.jobs
    for (let n = 2; n < 20; n++) h.fakes[0].progress(pid, n, 20)
    await waitFor(() => h.jobsSeen.at(-1)?.[0].progress?.value === 19, 4000, 'the last step in the window')
    await wait(2300) // a write for progress would come after 2 s
    expect(disk.jobs).toBe(before)

    h.fakes[0].progress(pid, 20, 20)
    await waitFor(() => saved()?.sampling?.doneAt !== undefined, 4000, 'the end of sampling on disk')
  })

  it('not for a wait reason that names another amount of free RAM, which the window still gets', async () => {
    const h = harness({ servers: [{ name: 'only', ramFreeGiB: 20 }], pollMs: 20 })
    await h.scheduler.start()
    const id = h.submit({}).jobIds[0]
    await waitFor(() => !!h.job(id).waitReason, 4000, 'a wait reason')
    await wait(400) // the write of the new job has settled
    const before = disk.jobs
    for (const gib of [20.5, 21, 21.5]) {
      const reason = h.job(id).waitReason
      h.fakes[0].stats.ramFreeGiB = gib
      await waitFor(() => h.jobsSeen.at(-1)?.[0].waitReason !== reason, 4000, 'the new reason in the window')
    }
    await wait(400) // a write for a change of the queue would come after 250 ms
    expect(h.job(id).state).toBe('waiting')
    expect(disk.jobs).toBe(before)
  })

  it('not when the file already holds the same text', () => {
    const file = join(temp(), 'jobs.json')
    const state = { version: 1 as const, jobs: [], speeds: {}, built: {} }
    const text = saveState(file, state)
    expect(readFileSync(file, 'utf8')).toBe(text)
    rmSync(file)
    expect(saveState(file, state, text)).toBe(text)
    expect(existsSync(file)).toBe(false)
    saveState(file, { ...state, speeds: { a: { s: 1, n: 1 } } }, text)
    expect(existsSync(file)).toBe(true)
  })

  it('again after a write that failed', async () => {
    vi.spyOn(console, 'warn').mockImplementation(() => undefined)
    const h = harness()
    await h.scheduler.start()
    const id = h.submit({}).jobIds[0]
    await waitFor(() => h.job(id).state === 'queued', 4000, 'queued')
    disk.refuse = 3 // all three attempts of the next write
    h.fakes[0].startNext()
    await waitFor(() => disk.refuse === 0, 4000, 'the write that fails')
    h.scheduler.stop()
    expect(loadState(join(h.appData, 'jobs.json')).jobs.find((j) => j.id === id)?.state).toBe('running')
  })
})

describe('ended jobs in the queue', () => {
  it('are not gone through again for every job that waits', async () => {
    const ENDED = 50
    const WAITING = 60
    const root = temp()
    const appData = join(root, 'appdata')
    mkdirSync(appData)
    const ended = Array.from({ length: ENDED }, (_, i) => ({
      id: `20261201-000000-${String(i).padStart(4, '0')}`,
      batchId: 'old',
      index: i,
      settings: makeSettings(),
      sentPrompt: 'a cat on a roof',
      state: 'done',
      serverId: i % 2 ? 'test:fast' : 'test:slow',
      createdAt: 1,
      finishedAt: 2,
      resultIds: []
    }))
    writeFileSync(join(appData, 'jobs.json'), JSON.stringify({ version: 1, jobs: ended, speeds: {}, built: {} }))
    disk.spy = true
    const h = harness({ servers: [{ name: 'fast' }, { name: 'slow' }], dirs: { root, appData } })
    await h.scheduler.start()
    const waits = (id: string): boolean => h.jobsSeen.at(-1)?.find((j) => j.id === id)?.waitReason !== undefined
    const first = h.submit({ count: WAITING }).jobIds.at(-1) as string
    await waitFor(() => waits(first), 8000, 'the first pass')
    expect(h.fakes.map((f) => f.maxPending)).toEqual([1, 1]) // one job per server, and no second one behind it

    disk.reads = 0
    const last = h.submit({ count: 1 }).jobIds[0] // one more pass over all of them
    await waitFor(() => waits(last), 8000, 'the second pass')
    expect(disk.reads / ENDED).toBeLessThan(WAITING)
  })
})

function item(n: number, over: Partial<LibraryItem> = {}): LibraryItem {
  const id = `20261201-000000-${String(n).padStart(4, '0')}`
  return {
    id: `${id}-1`,
    jobId: id,
    batchId: `b${n % 7}`,
    kind: 'image',
    file: `C:/lib/${id}.png`,
    sidecar: `C:/lib/${id}.json`,
    width: 64,
    height: 48,
    createdAt: 1000 + n,
    settings: makeSettings(),
    recipeLabel: 'Test Recipe',
    family: 'testfam',
    server: { id: 'test:only', name: 'only', url: 'http://127.0.0.1:8188' },
    sentPrompt: 'a cat on a roof',
    apiPrompt: { '3': { class_type: 'KSampler', inputs: { seed: n } } },
    rating: n % 6,
    tags: [],
    ...over
  } as LibraryItem
}

describe('library index', () => {
  /** How SQLite finds the rows of a gallery query: the plans of the count and of the page. */
  function plansOf(index: LibraryIndex, file: string, q: GalleryQuery): string[] {
    const plans = plansFor(file, () => index.query(q))
    expect(plans).toHaveLength(2)
    return plans
  }

  /** The plans of the statements `ask` makes ready. */
  function plansFor(file: string, ask: () => unknown): string[] {
    const prepare = vi.spyOn(DatabaseSync.prototype, 'prepare')
    ask()
    const sql = prepare.mock.calls.map((c) => c[0])
    prepare.mockRestore()
    const db = new DatabaseSync(file, { readOnly: true })
    try {
      return sql.map((s) =>
        db
          .prepare(`EXPLAIN QUERY PLAN ${s}`)
          .all()
          .map((r) => String(r.detail))
          .join(' / ')
      )
    } finally {
      db.close()
    }
  }

  function filled(): { index: LibraryIndex; file: string } {
    const file = join(temp(), 'library.sqlite')
    const index = LibraryIndex.open(file)
    index.upsertAll(Array.from({ length: 30 }, (_, i) => item(i, i % 10 === 0 ? { kind: 'video', family: 'other', testId: 't1', tags: ['keeper'] } : {})))
    return { index, file }
  }

  it('takes an index for kind, model, rating and batch, and needs no sorting of its own', () => {
    const { index, file } = filled()
    try {
      const cases: [GalleryQuery, string][] = [
        [{ kind: 'video' }, 'idx_items_kind'],
        [{ kind: 'grid', sort: 'oldest' }, 'idx_items_kind'],
        [{ family: 'other' }, 'idx_items_family'],
        [{ sort: 'rating' }, 'idx_items_rating'],
        [{ batchId: 'b3' }, 'idx_items_batch']
      ]
      for (const [q, name] of cases) {
        const page = plansOf(index, file, q)[1]
        expect(page, JSON.stringify(q)).toContain(name)
        if (name !== 'idx_items_batch') expect(page, JSON.stringify(q)).not.toContain('TEMP B-TREE')
      }
      expect(plansOf(index, file, { kind: 'video' })[0]).toContain('idx_items_kind')
      expect(plansOf(index, file, { minRating: 5 })[0]).toContain('idx_items_rating')
    } finally {
      index.close()
    }
  })

  it('looks a test, a tag and a batch up first, whatever else is asked', () => {
    const { index, file } = filled()
    try {
      const wide = { kind: 'image', family: 'testfam', minRating: 1 } as const
      for (const narrow of [{ testId: 't1' }, { tag: 'keeper' }, { batchId: 'b3' }])
        for (const plan of plansOf(index, file, { ...wide, ...narrow })) expect(plan, JSON.stringify(narrow)).not.toMatch(/idx_items_(kind|family|rating)/)
    } finally {
      index.close()
    }
  })

  it('looks up the pictures of a LoRA test by the test and its jobs, not through all pictures', () => {
    const { index, file } = filled()
    try {
      for (const jobs of [[], ['j1'], Array.from({ length: 400 }, (_, i) => `j${i}`)]) {
        const plans = plansFor(file, () => index.testPictures('t1', jobs))
        expect(plans).toHaveLength(1)
        expect(plans[0], `${jobs.length} jobs`).toContain('idx_items_test')
        expect(plans[0], `${jobs.length} jobs`).not.toContain('idx_items_kind')
      }
    } finally {
      index.close()
    }
  })

  it('gives an index file of an earlier version the new indexes without reading the library again', () => {
    const { index, file } = filled()
    index.markScanned()
    index.close()
    const old = new DatabaseSync(file)
    for (const name of ['kind', 'family', 'rating', 'batch']) old.exec(`DROP INDEX idx_items_${name}`)
    old.close()
    const again = LibraryIndex.open(file)
    try {
      expect(again.fresh).toBe(false)
      expect(again.count()).toBe(30)
      expect(plansOf(again, file, { kind: 'video' })[1]).toContain('idx_items_kind')
    } finally {
      again.close()
    }
  })

  it('opens without the new indexes when they cannot be made', () => {
    const { index, file } = filled()
    index.markScanned()
    index.close()
    const warn = vi.spyOn(console, 'warn').mockImplementation(() => undefined)
    const exec = DatabaseSync.prototype.exec
    vi.spyOn(DatabaseSync.prototype, 'exec').mockImplementation(function (this: DatabaseSync, sql: string) {
      if (sql.includes('idx_items_kind')) throw new Error('database or disk is full')
      return exec.call(this, sql)
    })
    const again = LibraryIndex.open(file)
    try {
      expect(again.fresh).toBe(false)
      expect(again.query({ kind: 'video' }).total).toBe(3)
      expect(warn).toHaveBeenCalledTimes(1)
    } finally {
      again.close()
    }
  })

  it('keeps the statements that look one picture up', () => {
    const { index } = filled()
    try {
      const prepare = vi.spyOn(DatabaseSync.prototype, 'prepare')
      for (let i = 0; i < 30; i++) {
        expect(index.has(item(i).id)).toBe(true)
        expect(index.get(item(i).id)?.jobId).toBe(item(i).jobId)
      }
      expect(index.has('nope')).toBe(false)
      expect(index.get('nope')).toBeNull()
      expect(prepare).not.toHaveBeenCalled()
    } finally {
      index.close()
    }
  })
})

describe('a LoRA test that runs', () => {
  it('does not read the finished pictures at every notice, and still sees that one was deleted', async () => {
    const h = harness({ servers: [{ name: 'only', autoMs: 5 }] })
    const svc = createTestService({
      appDataDir: h.appData,
      recipes: h.recipes,
      scheduler: h.scheduler,
      library: h.library,
      loras: async () => [{ file: 'krea2/a.safetensors', familySource: 'unknown', adapter: 'lora', triggers: [], triggerSource: 'none' }],
      onTests: () => undefined,
      random: seededRandom(5)
    })
    await h.scheduler.start()
    const run = await svc.run({
      name: 'strength',
      base: makeSettings({ loras: [{ file: 'krea2/a.safetensors', strength: 1, triggers: [] }] }),
      x: { kind: 'loraStrength', loraIndex: 0, values: [0.5, 1] },
      seeds: [11],
      gpu: 'both'
    })
    const cells = (): string[] => svc.list().find((t) => t.run.id === run.run.id)?.cells.map((c) => c.state) ?? []
    await waitFor(() => cells().every((s) => s === 'done'), 8000, 'the test')
    const pictures = run.run.cells.map((c) => h.job(c.jobId).resultIds[0])
    const get = vi.spyOn(h.library, 'get')
    expect(cells()).toEqual(['done', 'done'])
    expect(get.mock.calls.filter(([id]) => pictures.includes(id))).toEqual([]) // it may ask whether the grid is there
    await h.library.trash([pictures[0]])
    expect(cells()).toEqual(['gone', 'done'])
  })
})

describe('what the window is sent', () => {
  it('has no graph, which main keeps for Open in ComfyUI', async () => {
    const lib = { get: (id: string) => (id === item(1).id ? item(1) : null), query: () => ({ items: [item(1), item(2)], total: 9 }), setRating: async () => item(1, { rating: 5 }), setTags: async () => item(1, { tags: ['a'] }) }
    const h = createHandlers({ library: lib as unknown as Library } as unknown as IpcDeps)
    const { apiPrompt, ...plain } = item(1)
    expect(apiPrompt).toBeDefined()
    expect(await h['library.get'](plain.id)).toStrictEqual(plain)
    expect(await h['library.get']('20261201-000000-9999-1')).toBeNull()
    const page = (await h['library.query']({})) as { items: LibraryItem[]; total: number }
    expect(page.total).toBe(9)
    expect(page.items[0]).toStrictEqual(plain)
    expect(page.items.some((i) => 'apiPrompt' in i)).toBe(false)
    expect(await h['library.setRating'](plain.id, 5)).toStrictEqual({ ...plain, rating: 5 })
    expect(await h['library.setTags'](plain.id, ['a'])).toStrictEqual({ ...plain, tags: ['a'] })
  })

  it('nor with a new picture', () => {
    const index = readFileSync(resolve(__dirname, '../src/main/index.ts'), 'utf8')
    const sends = index.match(/send\('libraryAdded'.*/g) ?? []
    expect(sends).toHaveLength(2)
    for (const s of sends) expect(s).toContain('items.map(forWindow)')
  })
})

describe('small files of the app', () => {
  it('settings and trigger words try again when Windows refuses the rename for a moment', async () => {
    const root = temp()
    const file = join(root, 'settings.json')
    const store = loadSettings(file, { defaultLibraryDir: join(root, 'lib') })
    disk.refuse = 1
    store.set({ theme: 'light' })
    expect(disk.refuse).toBe(0)
    expect(JSON.parse(readFileSync(file, 'utf8')).theme).toBe('light')

    const loras = createLoraCatalog({ appDataDir: root, modelLibraryIndexPath: join(root, 'none.sqlite') })
    disk.refuse = 1
    await loras.setTriggers('krea2/a.safetensors', ['cat'])
    expect(disk.refuse).toBe(0)
    expect(readFileSync(join(root, 'triggers.json'), 'utf8')).toContain('"cat"')
    expect(readdirSync(root).filter((f) => f.endsWith('.tmp'))).toEqual([])
  })

  it('try again as well when it is the temp file that is held, and say why the write failed when it stays held', () => {
    const file = join(temp(), 'settings.json')
    disk.refuse = disk.held = 1
    writeAtomicSync(file, 'one')
    expect([disk.refuse, disk.held]).toEqual([0, 0])
    expect(readFileSync(file, 'utf8')).toBe('one')

    disk.refuse = disk.held = 3
    expect(() => writeAtomicSync(file, 'two')).toThrow('EPERM')
    expect(readFileSync(file, 'utf8')).toBe('one')
    writeAtomicSync(file, 'three') // over the temp file that was left
    expect(readdirSync(dirname(file))).toEqual(['settings.json'])
    expect(readFileSync(file, 'utf8')).toBe('three')
  })
})
