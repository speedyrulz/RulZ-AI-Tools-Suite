// M2 fix round 2: pictures left behind by a failed run, eviction only for a committed run, a .bad file that cannot be
// written, records the app cannot use, and a submit that fails after it queued.
import { existsSync, readFileSync, readdirSync, writeFileSync } from 'node:fs'
import { join } from 'node:path'
import { afterEach, describe, expect, it, vi } from 'vitest'
import type { LoraInfo, TestSpec } from '@shared/types'
import { createTestService } from '../src/main/tests'
import type { TestServiceImpl } from '../src/main/tests'
import { MAX_TESTS } from '../src/main/tests/store'
import { makeGridPng } from './helpers/fakeClient'
import { createHarness, makeSettings, seededRandom, type Harness } from './helpers/fakeRecipes'

/** Lets a test make writes fail: tests.json writes (`allow` more succeed), anything going to a .bad file, and copies. */
const ctl = vi.hoisted(() => ({ allow: Number.POSITIVE_INFINITY, failBad: false, failCopy: false }))
vi.mock('node:fs', async (importOriginal) => {
  const real = await importOriginal<typeof import('node:fs')>()
  return {
    ...real,
    renameSync: (from: string, to: string) => {
      if (String(to).endsWith('tests.json')) {
        if (ctl.allow <= 0) throw new Error('disk full')
        ctl.allow--
      }
      if (ctl.failBad && String(to).endsWith('.bad')) throw new Error('bad file locked')
      return real.renameSync(from, to)
    },
    appendFileSync: (p: string, data: string) => {
      if (ctl.failBad && String(p).endsWith('.bad')) throw new Error('bad file locked')
      return real.appendFileSync(p, data)
    },
    copyFileSync: (from: string, to: string) => {
      if (ctl.failCopy) throw new Error('no space for a copy')
      return real.copyFileSync(from, to)
    }
  }
})

let h: Harness | undefined
afterEach(() => {
  ctl.allow = Number.POSITIVE_INFINITY
  ctl.failBad = false
  ctl.failCopy = false
  vi.restoreAllMocks()
  h?.close()
  h = undefined
})

const lora = (file: string): LoraInfo => ({ file, familySource: 'unknown', adapter: 'lora', triggers: [], triggerSource: 'none' })

function setup(): TestServiceImpl {
  h = h ?? createHarness({ servers: [{ name: 'fast', autoMs: 5 }] })
  for (const f of h.fakes) f.online = false
  return createTestService({
    appDataDir: h.appData,
    recipes: h.recipes,
    scheduler: h.scheduler,
    library: h.library,
    loras: async () => [lora('krea2/a_000100.safetensors')],
    onTests: () => undefined,
    random: seededRandom(5)
  })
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

const dir = (): string => (h as Harness).appData
const testsFile = (): string => join(dir(), 'tests.json')
const saved = (): { id: string; cells: unknown[] }[] => JSON.parse(readFileSync(testsFile(), 'utf8')).tests
const files = (re: RegExp): string[] => readdirSync(dir()).filter((f) => re.test(f))
const sched = (): Harness['scheduler'] => (h as Harness).scheduler
const allCancelled = (): boolean => sched().list().length > 0 && sched().list().every((j) => j.state === 'cancelled')

/** submitJobs that queues the pictures and then fails, like a scheduler whose later steps threw. */
function submitThenThrow(): void {
  const real = sched().submitJobs
  vi.spyOn(sched(), 'submitJobs').mockImplementation((req) => {
    real(req)
    throw new Error('servers could not be listed')
  })
}

describe('run does not leave pictures behind', () => {
  it('cancels what submitJobs queued before it failed, and removes the record', async () => {
    const svc = setup()
    submitThenThrow()
    await expect(svc.run(spec())).rejects.toThrow(/could not be queued.*servers could not be listed/)
    expect(sched().list().length).toBe(2)
    expect(allCancelled()).toBe(true)
    expect(saved()).toEqual([])
    expect(svc.list()).toEqual([])
  })

  it('keeps the test, with its cells, when those pictures cannot be cancelled, and the page can still cancel it', async () => {
    const svc = setup()
    submitThenThrow()
    let broken = true
    const real = sched().cancel
    vi.spyOn(sched(), 'cancel').mockImplementation(async (id) => {
      if (broken) throw new Error('server not answering')
      return real(id)
    })
    await expect(svc.run(spec())).rejects.toThrow(/could not be cancelled.*kept/)
    const kept = svc.list()
    expect(kept.length).toBe(1)
    expect(kept[0].run.cells.length).toBe(2)
    expect(saved()[0].cells.length).toBe(2)
    expect(sched().list().every((j) => j.state === 'waiting')).toBe(true)
    broken = false
    await svc.cancel(kept[0].run.id)
    expect(allCancelled()).toBe(true)
  })

  it('keeps the test when the cells cannot be saved and the batch cannot be cancelled; remove still stops its pictures', async () => {
    const svc = setup()
    ctl.allow = 1 // the stub is written, the record with the cells is not (nor anything after it)
    let broken = true
    const real = sched().cancel
    vi.spyOn(sched(), 'cancelBatch').mockRejectedValue(new Error('server not answering'))
    vi.spyOn(sched(), 'cancel').mockImplementation(async (id) => {
      if (broken) throw new Error('server not answering')
      return real(id)
    })
    await expect(svc.run(spec())).rejects.toThrow(/could not be cancelled.*kept/)
    expect(svc.list().length).toBe(1) // the stub stays: no cells known to the file, but its pictures carry its id
    expect(sched().list().length).toBe(2)
    expect(sched().list().every((j) => j.state === 'waiting')).toBe(true)
    ctl.allow = Number.POSITIVE_INFINITY
    broken = false
    await svc.remove(svc.list()[0].run.id) // found by the test id although the stub has no cells
    expect(allCancelled()).toBe(true)
    expect(svc.list()).toEqual([])
  })

  it('submitJobs itself returns normally when the servers cannot be listed after it queued', () => {
    h = createHarness({ servers: [{ name: 'fast' }] })
    for (const f of h.fakes) f.online = false
    Object.defineProperty(h.handles, Symbol.iterator, {
      configurable: true,
      value: () => {
        throw new Error('no server list')
      }
    })
    const entries = [{ settings: makeSettings() }, { settings: makeSettings() }]
    let r: { batchId: string; jobIds: string[] } | undefined
    expect(() => (r = h?.scheduler.submitJobs({ jobs: entries, gpu: 'both', testId: 'T9' }))).not.toThrow()
    expect(r?.jobIds.length).toBe(2)
    expect(h.scheduler.list().map((j) => j.id)).toEqual(r?.jobIds)
    delete (h.handles as unknown as Record<symbol, unknown>)[Symbol.iterator]
  })
})

describe('the 200-test limit', () => {
  it('does not cost an older test its place when the run fails', async () => {
    h = createHarness({ servers: [{ name: 'fast', autoMs: 5 }] })
    const base = spec()
    const tests = Array.from({ length: MAX_TESTS }, (_x, i) => ({
      id: `20260101-000000-${String(i).padStart(4, '0')}`,
      createdAt: i,
      spec: base,
      cols: ['a'],
      rows: [''],
      cells: [{ col: 0, row: 0, jobId: `20260101-000001-${String(i).padStart(4, '0')}` }],
      ...(i === 3 ? { gridItemId: '20260101-000000-0003-1' } : {})
    }))
    await h.library.addGrid({
      run: tests[3],
      png: makeGridPng(10, 10),
      width: 10,
      height: 10,
      server: { id: 'test:fast', name: 'fast', url: 'http://127.0.0.1:8188' }
    })
    writeFileSync(testsFile(), JSON.stringify({ version: 1, tests }))
    const svc = setup()
    vi.spyOn(sched(), 'submitJobs').mockImplementation(() => {
      throw new Error('queue refused')
    })
    await expect(svc.run(spec())).rejects.toThrow(/queue refused/)
    expect(saved().map((t) => t.id)).toEqual(tests.map((t) => t.id))
    expect(svc.list().length).toBe(MAX_TESTS)
  })
})

describe('tests.json.bad that cannot be written', () => {
  const good = (id: string): Record<string, unknown> => ({
    id,
    createdAt: 1,
    spec: spec(),
    cols: ['a'],
    rows: [''],
    cells: [{ col: 0, row: 0, jobId: `${id}-j` }]
  })
  const broken = { ...good('broken1'), cols: [1] }

  function writeFile(): string {
    h = createHarness({ servers: [{ name: 'fast', autoMs: 5 }] })
    const text = JSON.stringify({ version: 1, tests: [good('good1'), broken] })
    writeFileSync(testsFile(), text)
    return text
  }

  it('leaves tests.json alone at load, copies it to a .bak before the first save, then keeps going', async () => {
    const text = writeFile()
    ctl.failBad = true
    const svc = setup()
    expect(svc.list().map((t) => t.run.id)).toEqual(['good1'])
    expect(readFileSync(testsFile(), 'utf8')).toBe(text) // nothing replaced it
    expect(existsSync(join(dir(), 'tests.json.bad'))).toBe(false)
    await svc.run(spec())
    const bak = files(/^tests\.json\..+\.bak$/)
    expect(bak.length).toBe(1)
    expect(readFileSync(join(dir(), bak[0]), 'utf8')).toBe(text) // the dropped entry is still in a file
    expect(saved().map((t) => t.id)).toContain('good1')
  })

  it('writes the .bad file at the next save when it works again, and makes no .bak', async () => {
    writeFile()
    ctl.failBad = true
    const svc = setup()
    ctl.failBad = false
    await svc.run(spec())
    expect(files(/\.bak$/)).toEqual([])
    const bad = readFileSync(join(dir(), 'tests.json.bad'), 'utf8')
    expect(bad).toContain('"broken1"')
    expect(bad.trim().split('\n').length).toBe(1)
  })

  it('does not replace the file at all when neither the .bad file nor a copy can be written', async () => {
    const text = writeFile()
    ctl.failBad = true
    ctl.failCopy = true
    const svc = setup()
    await expect(svc.run(spec())).rejects.toThrow(/copy/)
    expect(readFileSync(testsFile(), 'utf8')).toBe(text)
    expect(sched().list()).toEqual([]) // nothing was queued
  })

  it('moves a file it cannot read whole to a timestamped .bad copy, and retries the move when it fails', async () => {
    h = createHarness({ servers: [{ name: 'fast', autoMs: 5 }] })
    writeFileSync(testsFile(), '{ not json')
    ctl.failBad = true
    const svc = setup()
    expect(svc.list()).toEqual([])
    expect(readFileSync(testsFile(), 'utf8')).toBe('{ not json') // still in place
    ctl.failBad = false
    await svc.run(spec())
    const moved = files(/^tests\.json\..+\.bad$/)
    expect(moved.map((f) => readFileSync(join(dir(), f), 'utf8'))).toEqual(['{ not json'])
    expect(saved().length).toBe(1)
  })
})

describe('records the app cannot use', () => {
  it('drops a record whose axis has no values, or that has no name, seeds or card', () => {
    h = createHarness({ servers: [{ name: 'fast', autoMs: 5 }] })
    const entry = (id: string, over: Record<string, unknown>): Record<string, unknown> => ({
      id,
      createdAt: 1,
      spec: { ...spec(), ...over },
      cols: ['a'],
      rows: [''],
      cells: [{ col: 0, row: 0, jobId: `${id}-j` }]
    })
    writeFileSync(
      testsFile(),
      JSON.stringify({
        version: 1,
        tests: [
          entry('ok', {}),
          entry('ok-y', { y: { kind: 'steps', values: [4, 8] } }),
          entry('noValues', { x: { kind: 'steps' } }),
          entry('badY', { y: { kind: 'steps' } }),
          entry('noName', { name: undefined }),
          entry('seedsText', { seeds: ['1'] }),
          entry('noSeeds', { seeds: undefined }),
          entry('noGpu', { gpu: 5 }),
          entry('unknownAxis', { x: { kind: 'nothing' } })
        ]
      })
    )
    const svc = setup()
    expect(svc.list().map((t) => t.run.id)).toEqual(['ok-y', 'ok'])
    const bad = readFileSync(join(dir(), 'tests.json.bad'), 'utf8')
      .trim()
      .split('\n')
      .map((l) => (JSON.parse(l) as { entry: { id: string } }).entry.id)
    expect(bad).toEqual(['noValues', 'badY', 'noName', 'seedsText', 'noSeeds', 'noGpu', 'unknownAxis'])
  })
})
