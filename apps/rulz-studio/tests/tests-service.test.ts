import { readFileSync, readdirSync, writeFileSync } from 'node:fs'
import { join } from 'node:path'
import { afterEach, describe, expect, it } from 'vitest'
import type { LoraInfo, TestSpec, TestStatus } from '@shared/types'
import { createTestService } from '../src/main/tests'
import type { TestService } from '../src/main/contracts'
import { MAX_TESTS } from '../src/main/tests/store'
import { makeGridPng, waitFor } from './helpers/fakeClient'
import { createHarness, makeSettings, seededRandom, type Harness } from './helpers/fakeRecipes'

let h: Harness | undefined
afterEach(async () => {
  h?.close()
  h = undefined
})

const lora = (file: string): LoraInfo => ({ file, familySource: 'unknown', adapter: 'lora', triggers: [], triggerSource: 'none' })

interface Setup {
  svc: TestService
  emitted: TestStatus[][]
  loras: { list: LoraInfo[] }
}

function setup(opts: { online?: boolean; autoMs?: number } = {}, appData?: string): Setup {
  const online = opts.online ?? false
  h = h ?? createHarness({ servers: [{ name: 'fast', autoMs: opts.autoMs ?? 5 }] })
  if (!online) for (const f of h.fakes) f.online = false
  const emitted: TestStatus[][] = []
  const loras = { list: [lora('krea2/a_000100.safetensors'), lora('krea2/a_000200.safetensors'), lora('krea2/b.safetensors')] }
  const svc = createTestService({
    appDataDir: appData ?? h.appData,
    recipes: h.recipes,
    scheduler: h.scheduler,
    library: h.library,
    loras: async () => loras.list,
    onTests: (t) => emitted.push(t),
    random: seededRandom(5)
  })
  return { svc, emitted, loras }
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

const doneAll = (s: TestService, id: string): boolean => s.list().find((t) => t.run.id === id)?.cells.every((c) => c.state === 'done') === true

describe('run', () => {
  it('queues one job per cell with the test id and tags, stores the test and emits it', async () => {
    h = createHarness()
    const { svc, emitted } = setup()
    const st = await svc.run(spec({ name: '  strength  ', y: { kind: 'steps', values: [4, 8] } }))
    expect(st.run.spec.name).toBe('strength')
    expect(st.run.cols).toEqual(['0.5', '1.0'])
    expect(st.run.rows).toEqual(['4 steps', '8 steps'])
    expect(st.run.cells.map((c) => [c.col, c.row])).toEqual([[0, 0], [1, 0], [0, 1], [1, 1]])
    expect(st.run.id).toMatch(/^\d{8}-\d{6}-[0-9a-z]{4}$/)
    const jobs = h.scheduler.list()
    expect(jobs.map((j) => j.id)).toEqual(st.run.cells.map((c) => c.jobId))
    expect(jobs.every((j) => j.testId === st.run.id)).toBe(true)
    expect(jobs.every((j) => JSON.stringify(j.tags) === JSON.stringify(['test', 'test: strength']))).toBe(true)
    expect(jobs.map((j) => j.settings.values.steps)).toEqual([4, 4, 8, 8])
    expect(jobs.map((j) => j.settings.loras[0].strength)).toEqual([0.5, 1, 0.5, 1])
    expect(st.cells.map((c) => c.state)).toEqual(['waiting', 'waiting', 'waiting', 'waiting'])
    expect(st.needsGrid).toBe(false)
    expect(emitted.length).toBe(1)
    expect(emitted[0][0].run.id).toBe(st.run.id)
    const file = JSON.parse(readFileSync(join(h.appData, 'tests.json'), 'utf8'))
    expect(file.version).toBe(1)
    expect(file.tests[0].id).toBe(st.run.id)
  })

  it('pins the single server of the spec', async () => {
    h = createHarness()
    const { svc } = setup()
    await svc.run(spec({ gpu: 'test:fast' }))
    expect(h.scheduler.list().every((j) => j.pinnedServerId === 'test:fast')).toBe(true)
  })

  it('throws a plain message for an invalid spec and queues nothing', async () => {
    h = createHarness()
    const { svc } = setup()
    await expect(svc.run(spec({ x: { kind: 'loraStrength', loraIndex: 3, values: [1] } }))).rejects.toThrow(/LoRA/)
    await expect(svc.run(spec({ name: '' }))).rejects.toThrow(/name/)
    expect(() => svc.preview(spec({ seeds: [] }))).toThrow(/seed/)
    await expect(svc.run(spec({ base: makeSettings({ recipeId: 'nope' }) }))).rejects.toThrow(/nope/)
    expect(h.scheduler.list().length).toBe(0)
    expect(svc.list()).toEqual([])
  })

  it('builds every cell first: one that cannot be built stops the test before anything is queued', async () => {
    h = createHarness()
    h.recipes.failWhen = (s) => (s.loras[0]?.strength === 1 ? 'strength one is refused' : undefined)
    const { svc } = setup()
    await expect(svc.run(spec())).rejects.toThrow(/refused/)
    expect(h.scheduler.list().length).toBe(0)
    expect(svc.list().length).toBe(0)
    expect(h.recipes.buildCalls.every((id) => id === 'probe-id')).toBe(true)
  })

  it('previews without queueing', async () => {
    h = createHarness()
    const { svc, emitted } = setup()
    const p = svc.preview(spec({ seeds: [1, 2] }))
    expect(p).toEqual({ cells: 4, cols: ['0.5', '1.0'], rows: ['seed 1', 'seed 2'] })
    expect(h.scheduler.list().length).toBe(0)
    expect(emitted.length).toBe(0)
  })
})

describe('list and status', () => {
  it('lists newest first with each cell state, and needsGrid once all ended with one done', async () => {
    h = createHarness({ servers: [{ name: 'fast', autoMs: 5 }] })
    const { svc } = setup({ online: true })
    await h.scheduler.start()
    const a = await svc.run(spec({ name: 'first' }))
    const b = await svc.run(spec({ name: 'second' }))
    expect(svc.list().map((t) => t.run.id)).toEqual([b.run.id, a.run.id])
    await waitFor(() => doneAll(svc, a.run.id) && doneAll(svc, b.run.id), 8000, 'both tests done')
    const st = svc.list().find((t) => t.run.id === a.run.id) as TestStatus
    expect(st.cells.every((c) => c.state === 'done' && !!c.itemId)).toBe(true)
    expect(st.cells.every((c) => h?.library.get(c.itemId as string)?.testId === a.run.id)).toBe(true)
    expect(st.needsGrid).toBe(true)
  })

  it('needsGrid is false while a cell is unfinished, and when every cell failed or was cancelled', async () => {
    h = createHarness()
    const { svc } = setup()
    const st = await svc.run(spec())
    expect(svc.list()[0].needsGrid).toBe(false)
    await svc.cancel(st.run.id)
    const after = svc.list()[0]
    expect(after.cells.every((c) => c.state === 'cancelled')).toBe(true)
    expect(after.needsGrid).toBe(false)
  })

  it('looks a cell up in the library when its job left the scheduler, and calls it gone otherwise', async () => {
    h = createHarness({ servers: [{ name: 'fast', autoMs: 5 }] })
    const { svc } = setup({ online: true })
    await h.scheduler.start()
    const st = await svc.run(spec())
    await waitFor(() => doneAll(svc, st.run.id), 8000, 'test done')
    const items = svc.list()[0].cells.map((c) => c.itemId)
    h.scheduler.clearFinished()
    expect(h.scheduler.list().length).toBe(0)
    const again = svc.list()[0]
    expect(again.cells.map((c) => c.state)).toEqual(['done', 'done'])
    expect(again.cells.map((c) => c.itemId)).toEqual(items)
    // one picture trashed from the library: that cell is gone
    await h.library.trash([items[0] as string])
    const gone = svc.list()[0]
    expect(gone.cells.map((c) => c.state)).toEqual(['gone', 'done'])
    expect(gone.needsGrid).toBe(true)
    await h.library.trash([items[1] as string])
    expect(svc.list()[0].cells.every((c) => c.state === 'gone')).toBe(true)
    expect(svc.list()[0].needsGrid).toBe(false)
  })

  it('refresh emits only when something changed', async () => {
    h = createHarness()
    const { svc, emitted } = setup()
    await svc.run(spec())
    expect(emitted.length).toBe(1)
    svc.refresh()
    svc.refresh()
    expect(emitted.length).toBe(1)
    h.scheduler.submitJobs({ jobs: [{ settings: makeSettings() }], gpu: 'both' }) // another job: no change to the test
    svc.refresh()
    expect(emitted.length).toBe(1)
    void h.scheduler.cancelAll().then(() => svc.refresh())
  })
})

describe('saveGrid', () => {
  async function finished(): Promise<{ svc: TestService; id: string; emitted: TestStatus[][] }> {
    h = createHarness({ servers: [{ name: 'fast', autoMs: 5 }] })
    const { svc, emitted } = setup({ online: true })
    await h.scheduler.start()
    const st = await svc.run(spec({ name: 'My / Grid' }))
    await waitFor(() => doneAll(svc, st.run.id), 8000, 'test done')
    return { svc, id: st.run.id, emitted }
  }

  it('files the picture as the test grid, with the server of a done cell, and emits', async () => {
    const { svc, id, emitted } = await finished()
    const before = emitted.length
    const itemId = await svc.saveGrid(id, makeGridPng(1200, 600, 3))
    expect(itemId).toBe(`${id}-1`)
    const item = h?.library.get(itemId)
    expect(item?.kind).toBe('grid')
    expect(item?.width).toBe(1200)
    expect(item?.height).toBe(600)
    expect(item?.server.id).toBe('test:fast')
    expect(item?.file.endsWith('_test_My-Grid.png')).toBe(true)
    const st = svc.list()[0]
    expect(st.run.gridItemId).toBe(itemId)
    expect(st.needsGrid).toBe(false)
    expect(emitted.length).toBeGreaterThan(before)
    expect(emitted[emitted.length - 1][0].run.gridItemId).toBe(itemId)
    expect(JSON.parse(readFileSync(join(h?.appData as string, 'tests.json'), 'utf8')).tests[0].gridItemId).toBe(itemId)
    await expect(svc.saveGrid(id, makeGridPng(10, 10))).rejects.toThrow(/already/)
  })

  it('refuses an unknown test, bytes that are not a PNG, and oversized pictures', async () => {
    const { svc, id } = await finished()
    await expect(svc.saveGrid('20260101-000000-zzzz', makeGridPng())).rejects.toThrow(/not in the list/)
    await expect(svc.saveGrid(id, new Uint8Array([1, 2, 3]))).rejects.toThrow(/PNG/)
    await expect(svc.saveGrid(id, new Uint8Array(100))).rejects.toThrow(/PNG/)
    await expect(svc.saveGrid(id, makeGridPng(32769, 10))).rejects.toThrow(/32768/)
    await expect(svc.saveGrid(id, makeGridPng(10, 32769))).rejects.toThrow(/32768/)
    await expect(svc.saveGrid(id, makeGridPng(0, 10))).rejects.toThrow(/32768/)
    const big = makeGridPng(100, 100)
    const huge = new Uint8Array(256 * 1024 * 1024 + 1)
    huge.set(big)
    await expect(svc.saveGrid(id, huge)).rejects.toThrow(/256 MiB/)
    expect(svc.list()[0].run.gridItemId).toBeUndefined()
    expect(h?.library.query({ kind: 'grid' }).total).toBe(0)
    expect(await svc.saveGrid(id, makeGridPng(32768, 32768))).toBe(`${id}-1`) // the limit itself is allowed
  })

  it('refuses when no picture of the test exists', async () => {
    h = createHarness()
    const { svc } = setup()
    const st = await svc.run(spec())
    await expect(svc.saveGrid(st.run.id, makeGridPng())).rejects.toThrow(/finished picture/)
  })
})

describe('cancel and remove', () => {
  it('cancels the unfinished cells only', async () => {
    h = createHarness()
    const { svc } = setup()
    const a = await svc.run(spec({ name: 'a' }))
    const b = await svc.run(spec({ name: 'b' }))
    await svc.cancel(a.run.id)
    const list = svc.list()
    expect(list.find((t) => t.run.id === a.run.id)?.cells.every((c) => c.state === 'cancelled')).toBe(true)
    expect(list.find((t) => t.run.id === b.run.id)?.cells.every((c) => c.state === 'waiting')).toBe(true)
    await svc.cancel('unknown-id') // no error
  })

  it('removes a test from the list and the file, keeping its pictures', async () => {
    h = createHarness({ servers: [{ name: 'fast', autoMs: 5 }] })
    const { svc, emitted } = setup({ online: true })
    await h.scheduler.start()
    const st = await svc.run(spec())
    await waitFor(() => doneAll(svc, st.run.id), 8000, 'test done')
    svc.remove(st.run.id)
    expect(svc.list()).toEqual([])
    expect(emitted[emitted.length - 1]).toEqual([])
    expect(JSON.parse(readFileSync(join(h.appData, 'tests.json'), 'utf8')).tests).toEqual([])
    expect(h.library.query({ testId: st.run.id }).total).toBe(2)
    svc.remove('nothing') // no error
  })
})

describe('checkpoint groups', () => {
  it('groups the server LoRA files', async () => {
    h = createHarness()
    const { svc, loras } = setup()
    expect(await svc.checkpointGroups()).toEqual([
      {
        stem: 'krea2/a',
        files: [
          { file: 'krea2/a_000100.safetensors', step: 100 },
          { file: 'krea2/a_000200.safetensors', step: 200 }
        ]
      }
    ])
    loras.list = []
    expect(await svc.checkpointGroups('test:fast')).toEqual([])
  })
})

describe('prompt sets', () => {
  it('adds, replaces and removes sets, with new ids, and keeps them across a restart', async () => {
    h = createHarness()
    const { svc } = setup()
    expect(svc.promptSets()).toEqual([])
    const one = svc.savePromptSet({ name: ' Portraits ', prompts: ['a', 'b'] })
    expect(one.length).toBe(1)
    expect(one[0].name).toBe('Portraits')
    expect(one[0].id).toMatch(/^[0-9a-f-]{36}$/)
    const two = svc.savePromptSet({ name: 'Cats', prompts: ['c'] })
    expect(two.map((s) => s.name)).toEqual(['Portraits', 'Cats'])
    const replaced = svc.savePromptSet({ id: one[0].id, name: 'Portraits 2', prompts: ['z'] })
    expect(replaced.map((s) => [s.name, s.prompts])).toEqual([['Portraits 2', ['z']], ['Cats', ['c']]])
    expect(replaced[0].id).toBe(one[0].id)
    const unknown = svc.savePromptSet({ id: 'nope', name: 'New', prompts: ['n'] })
    expect(unknown.length).toBe(3)
    expect(unknown[2].id).not.toBe('nope')
    // a returned list is a copy
    unknown[0].prompts.push('mutated')
    expect(svc.promptSets()[0].prompts).toEqual(['z'])
    const { svc: again } = setup({ online: false })
    expect(again.promptSets().map((s) => s.name)).toEqual(['Portraits 2', 'Cats', 'New'])
    expect(again.removePromptSet(one[0].id).map((s) => s.name)).toEqual(['Cats', 'New'])
    expect(again.removePromptSet('nothing').length).toBe(2)
    expect(JSON.parse(readFileSync(join(h.appData, 'prompt-sets.json'), 'utf8')).sets.length).toBe(2)
  })

  it('validates the name and the prompts', async () => {
    h = createHarness()
    const { svc } = setup()
    const p = (name: string, prompts: string[]): (() => unknown) => () => svc.savePromptSet({ name, prompts })
    expect(p('', ['a'])).toThrow(/name/)
    expect(p('  ', ['a'])).toThrow(/name/)
    expect(p('x'.repeat(81), ['a'])).toThrow(/name/)
    expect(p('x'.repeat(80), ['a'])).not.toThrow()
    expect(p('n', [])).toThrow(/1 to 50/)
    expect(p('n', Array.from({ length: 51 }, () => 'a'))).toThrow(/1 to 50/)
    expect(p('n', Array.from({ length: 50 }, () => 'a'))).not.toThrow()
    expect(p('n', [''])).toThrow(/4000/)
    expect(p('n', ['x'.repeat(4001)])).toThrow(/4000/)
    expect(p('n', ['x'.repeat(4000)])).not.toThrow()
  })
})

describe('store files', () => {
  it('keeps an unreadable tests.json as .bad and starts empty', async () => {
    h = createHarness()
    writeFileSync(join(h.appData, 'tests.json'), '{ not json')
    writeFileSync(join(h.appData, 'prompt-sets.json'), '[1,2')
    const { svc } = setup()
    expect(svc.list()).toEqual([])
    expect(svc.promptSets()).toEqual([])
    // the unreadable files are moved (their bytes kept) to <name>.<time>.bad
    const moved = (name: string): string[] => readdirSync((h as Harness).appData).filter((f) => f.startsWith(`${name}.`) && f.endsWith('.bad'))
    expect(moved('tests.json').map((f) => readFileSync(join((h as Harness).appData, f), 'utf8'))).toEqual(['{ not json'])
    expect(moved('prompt-sets.json').map((f) => readFileSync(join((h as Harness).appData, f), 'utf8'))).toEqual(['[1,2'])
    await svc.run(spec()) // works, writes a fresh file
    expect(JSON.parse(readFileSync(join(h.appData, 'tests.json'), 'utf8')).tests.length).toBe(1)
  })

  it('loads the saved tests of an earlier run of the app', async () => {
    h = createHarness()
    const { svc } = setup()
    const st = await svc.run(spec())
    const { svc: again } = setup()
    expect(again.list().map((t) => t.run.id)).toEqual([st.run.id])
  })

  it('keeps at most 200 tests, dropping the oldest that have a grid', async () => {
    h = createHarness()
    const base = spec()
    const tests = Array.from({ length: MAX_TESTS }, (_x, i) => ({
      id: `20260101-000000-${String(i).padStart(4, '0')}`,
      createdAt: i,
      spec: base,
      cols: ['a'],
      rows: [''],
      cells: [{ col: 0, row: 0, jobId: `20260101-000001-${String(i).padStart(4, '0')}` }],
      ...(i === 3 || i === 5 ? { gridItemId: `20260101-000000-${String(i).padStart(4, '0')}-1` } : {})
    }))
    // the two grids are in the library (a recorded grid that is not there is forgotten)
    for (const i of [3, 5]) {
      await h.library.addGrid({
        run: tests[i],
        png: makeGridPng(10, 10),
        width: 10,
        height: 10,
        server: { id: 'test:fast', name: 'fast', url: 'http://127.0.0.1:8188' }
      })
    }
    writeFileSync(join(h.appData, 'tests.json'), JSON.stringify({ version: 1, tests }))
    const { svc } = setup()
    expect(svc.list().length).toBe(MAX_TESTS)
    const st = await svc.run(spec())
    const ids = svc.list().map((t) => t.run.id)
    expect(ids.length).toBe(MAX_TESTS)
    expect(ids[0]).toBe(st.run.id)
    expect(ids).not.toContain(tests[3].id) // the oldest with a grid went
    expect(ids).toContain(tests[5].id)
    // with no grid anywhere, nothing is dropped
    const more = await svc.run(spec({ name: 'again' }))
    expect(svc.list().map((t) => t.run.id)).not.toContain(tests[5].id)
    const third = await svc.run(spec({ name: 'third' }))
    expect(svc.list().length).toBe(MAX_TESTS + 1)
    expect(svc.list()[0].run.id).toBe(third.run.id)
    expect(more.run.id).not.toBe(third.run.id)
  })
})
