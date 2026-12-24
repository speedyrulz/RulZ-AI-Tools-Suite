import { existsSync, mkdirSync, readFileSync, readdirSync, renameSync, writeFileSync } from 'node:fs'
import { DatabaseSync } from 'node:sqlite'
import { join } from 'node:path'
import { afterEach, beforeEach, describe, expect, it } from 'vitest'
import type { Job, StudioSettings, TestRun } from '@shared/types'
import type { Library, NewResult } from '../src/main/contracts'
import { createLibrary } from '../src/main/library'
import { SCHEMA_VERSION } from '../src/main/library/db'
import { parseLibraryQuery } from '../src/main/validate'
import { makePng, makeTempDir, removeDir } from './helpers/fakeClient'
import { makeSettings } from './helpers/fakeRecipes'

let root: string
let appData: string
let settings: StudioSettings
let libs: Library[]
let trashLog: string[]

const NOW = new Date(2026, 11, 10, 9, 8, 7).getTime()

function open(): Library {
  const lib = createLibrary({
    appDataDir: appData,
    getSettings: () => settings,
    trash: async (p) => {
      trashLog.push(p)
    },
    makeThumbnail: async (_src, dest) => {
      mkdirSync(join(dest, '..'), { recursive: true })
      writeFileSync(dest, 'thumb')
    },
    recipeInfo: (id) => (id === 'test-recipe' ? { family: 'testfam', label: 'Test Recipe' } : undefined),
    now: () => NOW
  })
  libs.push(lib)
  return lib
}

const jid = (name: string): string => `20261210-090807-${name.padStart(4, '0')}`

function job(name: string, over: Partial<Job> = {}): Job {
  return {
    id: jid(name),
    batchId: 'b1',
    index: 0,
    settings: makeSettings(),
    sentPrompt: 'a cat on a roof',
    state: 'collecting',
    promptId: `p-${name}`,
    createdAt: 1,
    finishedAt: NOW,
    resultIds: [],
    ...over
  }
}

function result(j: Job, over: Partial<NewResult> = {}): NewResult {
  return {
    job: j,
    outputIndex: 1,
    bytes: makePng(64, 48, 1),
    ext: 'png',
    apiPrompt: {},
    server: { id: 'test:fast', name: 'fast', url: 'http://127.0.0.1:8188' },
    recipeLabel: 'Test Recipe',
    family: 'testfam',
    ...over
  }
}

function run(name = 'LoRA strength', id = jid('t1')): TestRun {
  return {
    id,
    createdAt: NOW,
    spec: {
      name,
      base: makeSettings(),
      x: { kind: 'loraStrength', loraIndex: 0, values: [0.5, 1] },
      seeds: [1],
      gpu: 'both'
    },
    cols: ['0.5', '1.0'],
    rows: [''],
    cells: [
      { col: 0, row: 0, jobId: jid('c1') },
      { col: 1, row: 0, jobId: jid('c2') }
    ]
  }
}

const server = { id: 'test:fast', name: 'fast', url: 'http://127.0.0.1:8188', gpuName: 'RTX 5060 Ti' }
const grid = (r: TestRun, over: Partial<{ png: Uint8Array; width: number; height: number }> = {}) => ({
  run: r,
  png: makePng(800, 400, 9),
  width: 800,
  height: 400,
  server,
  ...over
})

beforeEach(() => {
  root = makeTempDir()
  appData = join(root, 'appdata')
  mkdirSync(appData, { recursive: true })
  settings = {
    theme: 'dark',
    libraryDir: join(root, 'studio'),
    clientId: 'c',
    manualServers: [],
    disabledServerIds: [],
    ramMarginGiB: 12,
    defaultGpu: 'both',
    promptHelper: { url: 'http://127.0.0.1:1234', model: '' }
  }
  libs = []
  trashLog = []
})

afterEach(() => {
  for (const l of libs) l.close()
  removeDir(root)
})

describe('cells of a test', () => {
  it('gets the test id and the job tags (trimmed, deduped), also in the settings file', async () => {
    const lib = open()
    const item = await lib.add(result(job('c1', { testId: jid('t1'), tags: [' test ', 'test: a', 'TEST', ''] })))
    expect(item.testId).toBe(jid('t1'))
    expect(item.kind).toBe('image')
    expect(item.tags).toEqual(['test', 'test: a'])
    const side = JSON.parse(readFileSync(item.sidecar, 'utf8'))
    expect(side.testId).toBe(jid('t1'))
    expect(side.tags).toEqual(['test', 'test: a'])
    expect(lib.has(jid('c1'))).toBe(true)
  })

  it('keeps old jobs without a test id as plain pictures', async () => {
    const lib = open()
    const item = await lib.add(result(job('p1')))
    expect(item.testId).toBeUndefined()
    expect(item.tags).toEqual([])
    expect(JSON.parse(readFileSync(item.sidecar, 'utf8')).testId).toBeUndefined()
  })

  it('loads an old settings file (no kind, no test id) as an image', async () => {
    const lib = open()
    const item = await lib.add(result(job('old')))
    const side = JSON.parse(readFileSync(item.sidecar, 'utf8'))
    delete side.kind
    delete side.testId
    writeFileSync(item.sidecar, JSON.stringify(side))
    const r = await lib.rebuild()
    expect(r.items).toBe(1)
    const back = lib.get(item.id)
    expect(back?.kind).toBe('image')
    expect(back?.testId).toBeUndefined()
    expect(lib.query({ kind: 'image' }).total).toBe(1)
  })
})

describe('addGrid', () => {
  it('files the PNG and a settings file with the test, kind grid and the fixed tags', async () => {
    const lib = open()
    const r = run('LoRA strength!')
    const item = await lib.addGrid(grid(r))
    expect(item.id).toBe(`${r.id}-1`)
    expect(item.kind).toBe('grid')
    expect(item.testId).toBe(r.id)
    expect(item.jobId).toBe(r.id)
    expect(item.batchId).toBe(r.id)
    expect(item.promptId).toBe('')
    expect(item.tags).toEqual(['test', 'grid'])
    expect(item.apiPrompt).toEqual({})
    expect(item.width).toBe(800)
    expect(item.height).toBe(400)
    expect(item.family).toBe('testfam')
    expect(item.recipeLabel).toBe('Test Recipe')
    expect(item.server).toEqual(server)
    expect(item.sentPrompt).toBe('a cat on a roof')
    expect(item.settings).toEqual(r.spec.base)
    expect(item.file).toBe(join(root, 'studio', 'Library', '2026-12-10', '090807_test_LoRA-strength.png'))
    expect(existsSync(item.file)).toBe(true)
    const side = JSON.parse(readFileSync(item.sidecar, 'utf8'))
    expect(side.test.id).toBe(r.id)
    expect(side.test.cols).toEqual(['0.5', '1.0'])
    expect(lib.get(item.id)?.kind).toBe('grid')
  })

  it('makes a safe name from letters, digits, - and _ only', async () => {
    const lib = open()
    const a = await lib.addGrid(grid(run('a/b\\c:d*e? ñ', jid('n1'))))
    expect(a.file.split(/[\\/]/).pop()).toBe('090807_test_a-b-c-d-e.png')
  })

  it('names with at most 40 characters and falls back to grid', async () => {
    const lib = open()
    const long = await lib.addGrid(grid(run('x'.repeat(100), jid('n2'))))
    expect(long.file.split(/[\\/]/).pop()).toBe(`090807_test_${'x'.repeat(40)}.png`)
    const none = await lib.addGrid(grid(run('???', jid('n3'))))
    expect(none.file.split(/[\\/]/).pop()).toBe('090807_test_grid.png')
    expect(existsSync(none.file)).toBe(true)
  })

  it('handles name clashes with the next free name, never replacing a file', async () => {
    const lib = open()
    const a = await lib.addGrid(grid(run('same', jid('s1'))))
    const b = await lib.addGrid(grid(run('same', jid('s2'))))
    expect(a.file).not.toBe(b.file)
    expect(b.file.split(/[\\/]/).pop()).toBe('090807_test_same_2.png')
    expect(readFileSync(a.file).length).toBeGreaterThan(0)
  })

  it('refuses bytes that are not a PNG and a second grid for the same test, writing nothing', async () => {
    const lib = open()
    const r = run()
    await expect(lib.addGrid(grid(r, { png: new Uint8Array([1, 2, 3, 4, 5, 6, 7, 8, 9]) }))).rejects.toThrow(/PNG/)
    await expect(lib.addGrid(grid(r, { png: new Uint8Array(0) }))).rejects.toThrow(/PNG/)
    const dir = join(root, 'studio', 'Library', '2026-12-10')
    expect(existsSync(dir) ? readdirSync(dir) : []).toEqual([])
    await lib.addGrid(grid(r))
    await expect(lib.addGrid(grid(r))).rejects.toThrow(/already/)
    expect(readdirSync(dir).filter((f) => f.endsWith('.png')).length).toBe(1)
  })

  it('refuses after close', async () => {
    const lib = open()
    lib.close()
    await expect(lib.addGrid(grid(run()))).rejects.toThrow(/closed/)
  })
})

describe('queries', () => {
  it('filters by batch, and refuses a batch id that cannot be one', async () => {
    const lib = open()
    await lib.add(result(job('c1')))
    await lib.add(result(job('c2')))
    await lib.add(result(job('c3', { batchId: 'b2' })))
    expect(lib.query(parseLibraryQuery({ batchId: 'b1' })).total).toBe(2)
    expect(lib.query(parseLibraryQuery({ batchId: 'b2' })).items.map((i) => i.jobId)).toEqual([jid('c3')])
    expect(lib.query(parseLibraryQuery({ batchId: '' })).total).toBe(3)
    expect(() => parseLibraryQuery({ batchId: 'x y' })).toThrow('batch id')
  })

  it('filters by kind and test id; no kind filter includes grids', async () => {
    const lib = open()
    const r = run()
    await lib.add(result(job('c1', { testId: r.id, tags: ['test'] })))
    await lib.add(result(job('c2', { testId: r.id, tags: ['test'] })))
    await lib.add(result(job('p1')))
    await lib.addGrid(grid(r))
    expect(lib.query({}).total).toBe(4)
    expect(lib.query({ kind: 'grid' }).items.map((i) => i.id)).toEqual([`${r.id}-1`])
    expect(lib.query({ kind: 'image' }).total).toBe(3)
    expect(lib.query({ testId: r.id }).total).toBe(3)
    expect(lib.query({ testId: r.id, kind: 'image' }).total).toBe(2)
    expect(lib.query({ testId: r.id, kind: 'grid' }).total).toBe(1)
    expect(lib.query({ testId: 'nope' }).total).toBe(0)
    expect(lib.query({ tag: 'grid' }).total).toBe(1)
    expect(lib.has(jid('c1'))).toBe(true)
    expect(lib.has(jid('c1'), 1)).toBe(true)
    expect(lib.has(jid('c1'), 2)).toBe(false)
  })

  it('rates, tags, makes thumbnails for and trashes a grid like a picture', async () => {
    const lib = open()
    const item = await lib.addGrid(grid(run()))
    expect((await lib.setRating(item.id, 4)).rating).toBe(4)
    expect((await lib.setTags(item.id, ['test', 'grid', 'keep'])).tags).toEqual(['test', 'grid', 'keep'])
    const side = JSON.parse(readFileSync(item.sidecar, 'utf8'))
    expect(side.kind).toBe('grid')
    expect(side.test.id).toBe(item.testId) // the test record stays in the settings file
    expect(await lib.thumbnailPath(item.id)).not.toBeNull()
    const r = await lib.trash([item.id])
    expect(r.trashed).toEqual([item.id])
    expect(trashLog.length).toBe(2)
    expect(lib.get(item.id)).toBeNull()
    expect(lib.query({ kind: 'grid' }).total).toBe(0)
  })
})

describe('index schema version', () => {
  it('rebuilds an M1-style index (version 1, no kind or test columns) from the settings files', async () => {
    const lib = open()
    const r = run()
    await lib.add(result(job('c1', { testId: r.id, tags: ['test'] })))
    await lib.addGrid(grid(r))
    lib.close()
    // replace the index by one as the first version made it
    const dbPath = join(appData, 'library.sqlite')
    for (const suffix of ['', '-wal', '-shm', '-journal']) removeDir(dbPath + suffix)
    const old = new DatabaseSync(dbPath)
    old.exec(`CREATE TABLE schema_version (version INTEGER NOT NULL);
      CREATE TABLE items (id TEXT PRIMARY KEY, job_id TEXT NOT NULL, batch_id TEXT NOT NULL, created_at INTEGER NOT NULL,
        family TEXT NOT NULL, recipe_id TEXT NOT NULL, prompt_lc TEXT NOT NULL, loras_lc TEXT NOT NULL, models_lc TEXT NOT NULL,
        rating INTEGER NOT NULL, sidecar TEXT NOT NULL, json TEXT NOT NULL);
      CREATE TABLE tags (id TEXT NOT NULL, tag TEXT NOT NULL, tag_lc TEXT NOT NULL, PRIMARY KEY (id, tag_lc));
      INSERT INTO schema_version (version) VALUES (1);`)
    old.close()
    expect(SCHEMA_VERSION).toBeGreaterThan(1)
    const lib2 = open()
    expect(lib2.query({}).total).toBe(2)
    expect(lib2.query({ kind: 'grid' }).items[0].id).toBe(`${r.id}-1`)
    expect(lib2.query({ testId: r.id, kind: 'image' }).items[0].id).toBe(`${jid('c1')}-1`)
    expect(lib2.get(`${jid('c1')}-1`)?.tags).toEqual(['test'])
    expect(lib2.tags()).toEqual(['grid', 'test'])
  })

  it('keeps the migration pending while the library folder is missing, and fills the index when it is back', async () => {
    const lib = open()
    const r = run()
    await lib.add(result(job('c1', { testId: r.id, tags: ['test'] })))
    await lib.addGrid(grid(r))
    lib.close()
    const dbPath = join(appData, 'library.sqlite')
    for (const suffix of ['', '-wal', '-shm', '-journal']) removeDir(dbPath + suffix)
    const old = new DatabaseSync(dbPath)
    old.exec(`CREATE TABLE schema_version (version INTEGER NOT NULL);
      CREATE TABLE items (id TEXT PRIMARY KEY, job_id TEXT NOT NULL, batch_id TEXT NOT NULL, created_at INTEGER NOT NULL,
        family TEXT NOT NULL, recipe_id TEXT NOT NULL, prompt_lc TEXT NOT NULL, loras_lc TEXT NOT NULL, models_lc TEXT NOT NULL,
        rating INTEGER NOT NULL, sidecar TEXT NOT NULL, json TEXT NOT NULL);
      CREATE TABLE tags (id TEXT NOT NULL, tag TEXT NOT NULL, tag_lc TEXT NOT NULL, PRIMARY KEY (id, tag_lc));
      INSERT INTO schema_version (version) VALUES (1);`)
    old.close()
    // the drive is away at this start
    const away = join(root, 'studio-away')
    renameSync(settings.libraryDir, away)
    const empty = open()
    expect(empty.query({}).total).toBe(0)
    empty.close()
    // a second start with the folder still away: still pending, still empty
    const again = open()
    expect(again.query({}).total).toBe(0)
    again.close()
    renameSync(away, settings.libraryDir)
    const back = open()
    expect(back.query({}).total).toBe(2)
    expect(back.get(`${r.id}-1`)?.kind).toBe('grid')
    back.close()
    // now the index is current: an empty folder later is not rescanned over the items (rename away and reopen)
    renameSync(settings.libraryDir, away)
    const kept = open()
    expect(kept.query({}).total).toBe(2)
  })

  it('rebuild restores grid items and cell test ids from the settings files', async () => {
    const lib = open()
    const r = run()
    const cell = await lib.add(result(job('c1', { testId: r.id, tags: ['test', 'x'] })))
    const g = await lib.addGrid(grid(r))
    const res = await lib.rebuild()
    expect(res.items).toBe(2)
    expect(res.skipped).toEqual([])
    expect(lib.get(g.id)?.kind).toBe('grid')
    expect(lib.get(g.id)?.testId).toBe(r.id)
    expect(lib.get(cell.id)?.testId).toBe(r.id)
    expect(lib.query({ testId: r.id }).total).toBe(2)
    expect(lib.query({ tag: 'x' }).total).toBe(1)
  })
})

describe('a grid whose index write failed', () => {
  /** Breaks the index for a moment: the tags table is dropped through a second connection, so every upsert fails. */
  function breakIndex(): () => void {
    const db = new DatabaseSync(join(appData, 'library.sqlite'))
    db.exec('DROP TABLE tags')
    db.close()
    return () => {
      const fix = new DatabaseSync(join(appData, 'library.sqlite'))
      fix.exec('CREATE TABLE tags (id TEXT NOT NULL, tag TEXT NOT NULL, tag_lc TEXT NOT NULL, PRIMARY KEY (id, tag_lc))')
      fix.close()
    }
  }
  const pngsOf = (): string[] => {
    const out: string[] = []
    const walk = (dir: string): void => {
      for (const e of readdirSync(dir, { withFileTypes: true })) {
        if (e.isDirectory()) walk(join(dir, e.name))
        else if (e.name.endsWith('.png')) out.push(join(dir, e.name))
      }
    }
    walk(join(settings.libraryDir, 'Library'))
    return out
  }

  it('is indexed from its files on the next try, not written a second time', async () => {
    const lib = open()
    const r = run()
    await lib.add(result(job('c1', { testId: r.id })))
    const repair = breakIndex()
    await expect(lib.addGrid(grid(r))).rejects.toThrow(/index/)
    expect(pngsOf().filter((p) => p.includes('_test_')).length).toBe(1)
    repair()
    const item = await lib.addGrid(grid(r))
    expect(item.id).toBe(`${r.id}-1`)
    expect(lib.get(item.id)?.kind).toBe('grid')
    expect(pngsOf().filter((p) => p.includes('_test_')).length).toBe(1)
    expect(lib.query({ kind: 'grid' }).total).toBe(1)
  })

  it('is found after a restart too, even when the clock has moved on', async () => {
    const lib = open()
    const r = run()
    await lib.add(result(job('c1', { testId: r.id })))
    await lib.rebuild() // the index counts as current now: a restart does not rescan
    const repair = breakIndex()
    await expect(lib.addGrid(grid(r))).rejects.toThrow(/index/)
    lib.close()
    repair()
    const later = createLibrary({
      appDataDir: appData,
      getSettings: () => settings,
      trash: async () => undefined,
      makeThumbnail: async () => undefined,
      now: () => NOW + 3 * 60 * 60 * 1000
    })
    libs.push(later)
    // the index does not have the grid: the new addGrid must find its files, not write a second copy
    expect(later.get(`${r.id}-1`)).toBeNull()
    const item = await later.addGrid(grid(r))
    expect(item.id).toBe(`${r.id}-1`)
    expect(pngsOf().filter((p) => p.includes('_test_')).length).toBe(1)
  })
})
