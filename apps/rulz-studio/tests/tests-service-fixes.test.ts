// M2 fix round 1: the order of saving and queueing, grids that were saved but not recorded, trashed pictures, the
// stricter PNG check, the announced grid, a lighter refresh, and the store's care for its file.
import { existsSync, readFileSync, readdirSync, writeFileSync } from 'node:fs'
import { join } from 'node:path'
import { afterEach, describe, expect, it, vi } from 'vitest'
import type { LibraryItem, LoraInfo, TestSpec, TestStatus } from '@shared/types'
import { createTestService } from '../src/main/tests'
import type { TestServiceImpl } from '../src/main/tests'
import { makeGridPng, waitFor } from './helpers/fakeClient'
import { createHarness, makeSettings, seededRandom, type Harness } from './helpers/fakeRecipes'

/** Lets a test make the writes of tests.json fail: `allow` is how many more of them succeed. */
const ctl = vi.hoisted(() => ({ allow: Number.POSITIVE_INFINITY }))
vi.mock('node:fs', async (importOriginal) => {
  const real = await importOriginal<typeof import('node:fs')>()
  return {
    ...real,
    renameSync: (from: string, to: string) => {
      if (String(to).endsWith('tests.json')) {
        if (ctl.allow <= 0) throw new Error('disk full')
        ctl.allow--
      }
      return real.renameSync(from, to)
    }
  }
})

let h: Harness | undefined
afterEach(() => {
  ctl.allow = Number.POSITIVE_INFINITY
  vi.restoreAllMocks()
  h?.close()
  h = undefined
})

const lora = (file: string, triggers: string[] = []): LoraInfo => ({ file, familySource: 'unknown', adapter: 'lora', triggers, triggerSource: 'none' })

interface Setup {
  svc: TestServiceImpl
  emitted: TestStatus[][]
  added: LibraryItem[][]
  loras: { list: LoraInfo[]; asked: (string | undefined)[] }
}

function setup(opts: { online?: boolean; autoMs?: number } = {}): Setup {
  h = h ?? createHarness({ servers: [{ name: 'fast', autoMs: opts.autoMs ?? 5 }] })
  if (!opts.online) for (const f of h.fakes) f.online = false
  const emitted: TestStatus[][] = []
  const added: LibraryItem[][] = []
  const loras = {
    list: [lora('krea2/a_000100.safetensors', ['alpha']), lora('krea2/a_000200.safetensors', ['beta']), lora('krea2/b.safetensors')],
    asked: [] as (string | undefined)[]
  }
  const svc = createTestService({
    appDataDir: h.appData,
    recipes: h.recipes,
    scheduler: h.scheduler,
    library: h.library,
    loras: async (serverId) => {
      loras.asked.push(serverId)
      return loras.list
    },
    onTests: (t) => emitted.push(t),
    onLibraryAdded: (items) => added.push(items),
    random: seededRandom(5)
  })
  return { svc, emitted, added, loras }
}

function spec(over: Partial<TestSpec> = {}): TestSpec {
  return {
    name: 'strength',
    base: makeSettings({
      values: { prompt: 'a cat', seed: 11, steps: 4 },
      loras: [{ file: 'krea2/a_000100.safetensors', strength: 1, triggers: ['cat'] }]
    }),
    x: { kind: 'loraStrength', loraIndex: 0, values: [0.5, 1] },
    seeds: [11],
    gpu: 'both',
    ...over
  }
}

const testsFile = (): string => join((h as Harness).appData, 'tests.json')
const saved = (): { id: string; cells: unknown[]; gridItemId?: string }[] => JSON.parse(readFileSync(testsFile(), 'utf8')).tests
const doneAll = (s: TestServiceImpl, id: string): boolean => s.list().find((t) => t.run.id === id)?.cells.every((c) => c.state === 'done') === true

async function finishedTest(name = 'strength'): Promise<{ s: Setup; id: string }> {
  h = createHarness({ servers: [{ name: 'fast', autoMs: 5 }] })
  const s = setup({ online: true })
  await h.scheduler.start()
  const st = await s.svc.run(spec({ name }))
  await waitFor(() => doneAll(s.svc, st.run.id), 8000, 'test done')
  return { s, id: st.run.id }
}

describe('run saves the test before it queues anything', () => {
  it('has the test on disk when the jobs are queued, then fills in the cells', async () => {
    const { svc } = setup()
    const real = (h as Harness).scheduler.submitJobs
    let atSubmit: { id: string; cells: unknown[] }[] = []
    vi.spyOn((h as Harness).scheduler, 'submitJobs').mockImplementation((req) => {
      atSubmit = saved()
      return real(req)
    })
    const st = await svc.run(spec())
    expect(atSubmit.map((t) => [t.id, t.cells.length])).toEqual([[st.run.id, 0]])
    expect(saved()[0].cells.length).toBe(2)
  })

  it('removes the record again when the jobs cannot be queued', async () => {
    const { svc } = setup()
    vi.spyOn((h as Harness).scheduler, 'submitJobs').mockImplementation(() => {
      throw new Error('queue refused')
    })
    await expect(svc.run(spec())).rejects.toThrow(/queue refused/)
    expect(saved()).toEqual([])
    expect(svc.list()).toEqual([])
  })

  it('cancels the jobs and forgets the record when the cells cannot be written down', async () => {
    const { svc } = setup()
    ctl.allow = 1 // the first record is written, the one with the cells is not (nor the removal that follows)
    await expect(svc.run(spec())).rejects.toThrow(/could not be saved/)
    const jobs = (h as Harness).scheduler.list()
    expect(jobs.length).toBe(2)
    expect(jobs.every((j) => j.state === 'cancelled')).toBe(true)
  })

  it('queues nothing when even the first write fails, and keeps the list as it was', async () => {
    const { svc } = setup()
    ctl.allow = 0
    await expect(svc.run(spec())).rejects.toThrow(/disk full/)
    expect((h as Harness).scheduler.list()).toEqual([])
    expect(svc.list()).toEqual([])
  })
})

describe('a grid that was saved but not recorded', () => {
  it('is taken over by the status, so the test does not ask for a grid again', async () => {
    const { s, id } = await finishedTest()
    ctl.allow = 0 // the library takes the grid, the record cannot be written
    await expect(s.svc.saveGrid(id, makeGridPng(400, 200))).rejects.toThrow(/disk full/)
    expect((h as Harness).library.get(`${id}-1`)?.kind).toBe('grid')
    ctl.allow = Number.POSITIVE_INFINITY
    const st = s.svc.list()[0]
    expect(st.run.gridItemId).toBe(`${id}-1`)
    expect(st.needsGrid).toBe(false)
    expect(saved()[0].gridItemId).toBe(`${id}-1`)
  })

  it('is taken over by saveGrid, which returns its id instead of throwing', async () => {
    const { s, id } = await finishedTest()
    ctl.allow = 0
    await expect(s.svc.saveGrid(id, makeGridPng(400, 200))).rejects.toThrow(/disk full/)
    ctl.allow = Number.POSITIVE_INFINITY
    expect(await s.svc.saveGrid(id, makeGridPng(400, 200))).toBe(`${id}-1`)
    expect((h as Harness).library.query({ kind: 'grid' }).total).toBe(1)
    expect(s.svc.list()[0].run.gridItemId).toBe(`${id}-1`)
    await expect(s.svc.saveGrid(id, makeGridPng(400, 200))).rejects.toThrow(/already/)
  })

  it('lets the test get a new grid when the recorded one was trashed', async () => {
    const { s, id } = await finishedTest()
    await s.svc.saveGrid(id, makeGridPng(400, 200))
    expect(s.svc.list()[0].needsGrid).toBe(false)
    await (h as Harness).library.trash([`${id}-1`])
    const st = s.svc.list()[0]
    expect(st.run.gridItemId).toBeUndefined()
    expect(st.needsGrid).toBe(true)
    expect(saved()[0].gridItemId).toBeUndefined()
    expect(await s.svc.saveGrid(id, makeGridPng(500, 250))).toBe(`${id}-1`)
    expect(s.svc.list()[0].needsGrid).toBe(false)
  })
})

describe('saveGrid announces the grid', () => {
  it('tells the Gallery about the new grid, and about one it takes over', async () => {
    const { s, id } = await finishedTest()
    await s.svc.saveGrid(id, makeGridPng(400, 200))
    expect(s.added.length).toBe(1)
    expect(s.added[0].map((i) => [i.id, i.kind])).toEqual([[`${id}-1`, 'grid']])
  })

  it('also announces a grid it takes over', async () => {
    const { s, id } = await finishedTest()
    ctl.allow = 0
    await expect(s.svc.saveGrid(id, makeGridPng(400, 200))).rejects.toThrow()
    ctl.allow = Number.POSITIVE_INFINITY
    s.added.length = 0
    await s.svc.saveGrid(id, makeGridPng(400, 200))
    expect(s.added.map((l) => l.map((i) => i.id))).toEqual([[`${id}-1`]])
  })
})

describe('saveGrid checks the picture and the test', () => {
  it('wants IHDR in its place and an IEND chunk at the end', async () => {
    const { s, id } = await finishedTest()
    const ok = makeGridPng(300, 300)
    const noEnd = ok.slice(0, ok.length - 12)
    const badHeader = ok.slice()
    badHeader[12] = 0x58
    const badEnd = ok.slice()
    badEnd[badEnd.length - 6] = 0x58
    for (const bad of [noEnd, badHeader, badEnd, new Uint8Array([...ok, 1, 2, 3])]) {
      await expect(s.svc.saveGrid(id, bad)).rejects.toThrow(/PNG/)
    }
    expect((h as Harness).library.query({ kind: 'grid' }).total).toBe(0)
    expect(await s.svc.saveGrid(id, ok)).toBe(`${id}-1`)
  })

  it('refuses while a picture is still being made', async () => {
    h = createHarness({ servers: [{ name: 'fast' }] }) // the fake server runs jobs only when told
    const { svc } = setup({ online: true })
    await h.scheduler.start()
    const st = await svc.run(spec())
    await waitFor(() => h?.scheduler.list().some((j) => j.state === 'queued') === true, 4000, 'first job queued')
    h.fakes[0].startNext()
    h.fakes[0].finishRunning()
    await h.scheduler.refresh()
    await waitFor(() => svc.list()[0].cells.some((c) => c.state === 'done'), 4000, 'one picture done')
    const cells = svc.list()[0].cells.map((c) => c.state)
    expect(cells.some((c) => c === 'done')).toBe(true)
    expect(cells.some((c) => c !== 'done')).toBe(true)
    await expect(svc.saveGrid(st.run.id, makeGridPng(400, 200))).rejects.toThrow(/still running/)
    expect(h.library.query({ kind: 'grid' }).total).toBe(0)
  })
})

describe('a deleted picture of a job that is still in the queue', () => {
  it('makes that cell gone, and the grid takes its server from a picture that exists', async () => {
    const { s, id } = await finishedTest()
    const lib = (h as Harness).library
    expect((h as Harness).scheduler.list().length).toBe(2) // both jobs are still listed
    const [first, second] = s.svc.list()[0].cells.map((c) => c.itemId as string)
    await lib.trash([first])
    s.svc.libraryChanged([id])
    const st = s.svc.list()[0]
    expect(st.cells.map((c) => c.state)).toEqual(['gone', 'done'])
    expect(st.cells[0].itemId).toBeUndefined()
    expect(st.needsGrid).toBe(true)
    const spy = vi.spyOn(lib, 'addGrid')
    await s.svc.saveGrid(id, makeGridPng(400, 200))
    expect(spy.mock.calls[0][0].server.id).toBe(lib.get(second)?.server.id)
  })
})

describe('trigger words of a LoRA file that changes', () => {
  it('queues each cell with the trigger words of its own file', async () => {
    const { svc } = setup()
    await svc.run(
      spec({
        x: { kind: 'loraFile', loraIndex: 0, files: ['krea2/a_000100.safetensors', 'krea2/a_000200.safetensors', 'krea2/b.safetensors', 'krea2/not-on-the-server.safetensors'] }
      })
    )
    const jobs = (h as Harness).scheduler.list()
    expect(jobs.map((j) => j.settings.loras[0].file)).toEqual([
      'krea2/a_000100.safetensors',
      'krea2/a_000200.safetensors',
      'krea2/b.safetensors',
      'krea2/not-on-the-server.safetensors'
    ])
    expect(jobs.map((j) => j.settings.loras[0].triggers)).toEqual([['alpha'], ['beta'], [], ['cat']])
  })
})

describe('run reads the LoRA list first', () => {
  it('asks the test server, and checks every cell with that list', async () => {
    const { svc, loras } = setup()
    const build = vi.spyOn((h as Harness).recipes, 'build')
    await svc.run(spec({ gpu: 'test:fast' }))
    expect(loras.asked).toEqual(['test:fast'])
    const lookup = build.mock.calls[0][2] as (file: string) => LoraInfo | undefined
    expect(lookup('krea2/a_000100.safetensors')?.triggers).toEqual(['alpha'])
    await svc.run(spec({ name: 'two' }))
    expect(loras.asked).toEqual(['test:fast', undefined]) // both cards: the first online server
  })

  it('goes on with the list it had when the server cannot be asked', async () => {
    const { svc, loras } = setup()
    loras.list = []
    const failing = createTestService({
      appDataDir: (h as Harness).appData,
      recipes: (h as Harness).recipes,
      scheduler: (h as Harness).scheduler,
      library: (h as Harness).library,
      loras: async () => {
        throw new Error('server down')
      },
      onTests: () => undefined,
      random: seededRandom(9)
    })
    expect((await failing.run(spec())).cells.length).toBe(2)
    expect(failing.list().length).toBe(1)
    expect(svc.list().length).toBe(0) // the first service has its own list in memory
  })
})

describe('remove cancels what is unfinished', () => {
  it('cancels the jobs of a running test before it forgets it', async () => {
    const { svc } = setup()
    const st = await svc.run(spec())
    expect((h as Harness).scheduler.list().every((j) => j.state === 'waiting')).toBe(true)
    await svc.remove(st.run.id)
    expect((h as Harness).scheduler.list().every((j) => j.state === 'cancelled')).toBe(true)
    expect(svc.list()).toEqual([])
    expect(saved()).toEqual([])
  })
})

describe('refresh leaves finished tests alone', () => {
  const queriesFor = (spy: { mock: { calls: unknown[][] } }, testId: string): number =>
    spy.mock.calls.filter((c) => (c[0] as { testId?: string }).testId === testId).length

  it('does not read the library again for a test that has a grid and no live job', async () => {
    const { s, id } = await finishedTest()
    await s.svc.saveGrid(id, makeGridPng(400, 200))
    const spy = vi.spyOn((h as Harness).library, 'query')
    const before = s.svc.list()
    ;(h as Harness).scheduler.clearFinished() // the jobs are gone: the cells are read from the library
    expect(s.svc.list()[0].cells.map((c) => c.state)).toEqual(['done', 'done'])
    spy.mockClear()
    s.svc.refresh()
    s.svc.refresh()
    s.svc.refresh()
    expect(queriesFor(spy, id)).toBe(0)
    // a picture trashed: the library change is announced, and the test is read again
    await (h as Harness).library.trash([before[0].cells[0].itemId as string])
    s.svc.libraryChanged([id])
    expect(queriesFor(spy, id)).toBeGreaterThan(0)
    expect(s.svc.list()[0].cells.map((c) => c.state)).toEqual(['gone', 'done'])
  })

  it('reads a test with live jobs once until the library changes, and the answers stay the same', async () => {
    const { svc } = setup()
    const st = await svc.run(spec())
    const spy = vi.spyOn((h as Harness).library, 'query')
    spy.mockClear()
    const first = svc.list()
    for (let i = 0; i < 3; i++) svc.refresh()
    expect(queriesFor(spy, st.run.id)).toBeLessThanOrEqual(1)
    expect(svc.list()).toEqual(first)
  })
})

describe('the test file is read with care', () => {
  const entry = (id: string, over: Record<string, unknown> = {}): Record<string, unknown> => ({
    id,
    createdAt: 1,
    spec: { name: 'x', base: makeSettings(), x: { kind: 'loraStrength', loraIndex: 0, values: [1] }, seeds: [1], gpu: 'both' },
    cols: ['a'],
    rows: [''],
    cells: [{ col: 0, row: 0, jobId: `${id}-j` }],
    ...over
  })

  it('keeps an entry it cannot use in tests.json.bad, and lists the others', () => {
    h = createHarness()
    const broken = [
      entry('b1', { cols: [1, 2] }),
      entry('b2', { cells: [{ col: '0', row: 0, jobId: 'j' }] }),
      entry('b3', { spec: { name: 'x', base: {}, x: { kind: 'steps', values: [1] }, seeds: [1], gpu: 'both' } }),
      entry('b4', { spec: { name: 'x', base: makeSettings(), seeds: [1], gpu: 'both' } }),
      entry('b5', { cells: [{ col: 0, row: 0 }] }),
      'not even an object'
    ]
    writeFileSync(join(h.appData, 'tests.json'), JSON.stringify({ version: 1, tests: [entry('good1'), ...broken, entry('good2')] }))
    const { svc } = setup()
    expect(svc.list().map((t) => t.run.id)).toEqual(['good2', 'good1'])
    const bad = readFileSync(join(h.appData, 'tests.json.bad'), 'utf8').trim().split('\n').map((l) => JSON.parse(l) as { entry: { id?: string } | string })
    expect(bad.length).toBe(6)
    expect(bad.map((b) => (typeof b.entry === 'string' ? b.entry : b.entry.id))).toEqual(['b1', 'b2', 'b3', 'b4', 'b5', 'not even an object'])
  })

  it('adds to an earlier .bad file instead of replacing it', () => {
    h = createHarness()
    writeFileSync(join(h.appData, 'tests.json.bad'), 'earlier\n')
    writeFileSync(join(h.appData, 'tests.json'), JSON.stringify({ version: 1, tests: [entry('b1', { cols: 5 })] }))
    setup()
    const text = readFileSync(join(h.appData, 'tests.json.bad'), 'utf8')
    expect(text.startsWith('earlier\n')).toBe(true)
    expect(text).toContain('"b1"')
    // an unreadable file next to an earlier .bad is moved whole to its own timestamped copy; the earlier .bad is untouched
    writeFileSync(join(h.appData, 'tests.json'), '{ broken')
    setup()
    expect(readFileSync(join(h.appData, 'tests.json.bad'), 'utf8')).toBe(text)
    const copies = readdirSync(h.appData).filter((f) => /^tests.json..+.bad$/.test(f))
    expect(copies.map((f) => readFileSync(join((h as Harness).appData, f), 'utf8'))).toEqual(['{ broken'])
    expect(existsSync(join(h.appData, 'tests.json'))).toBe(false)
  })

  it('changes the list in memory only when the write worked', async () => {
    const { svc } = setup()
    const st = await svc.run(spec())
    ctl.allow = 0
    expect(() => svc.removePromptSet('none')).not.toThrow() // prompt sets have their own file
    await expect(svc.remove(st.run.id)).rejects.toThrow(/disk full/)
    expect(svc.list().map((t) => t.run.id)).toEqual([st.run.id])
    ctl.allow = Number.POSITIVE_INFINITY
    svc.remove(st.run.id)
    expect(svc.list()).toEqual([])
  })
})
