// Extending a LoRA test: which pictures are taken over, the new test's record, and that the old test stays as it was.
import { readFileSync, rmSync } from 'node:fs'
import { join } from 'node:path'
import { afterEach, describe, expect, it, vi } from 'vitest'
import type { LoraEntry } from '@shared/loraFiles'
import { RENDER_REASONS } from '@shared/testExtend'
import type { JobSettings, LibraryItem, Recipe, TestSpec, TestStatus } from '@shared/types'
import type { Library } from '../src/main/contracts'
import { buildJob } from '../src/main/recipes/build'
import { createTestService, type TestServiceImpl } from '../src/main/tests'
import { libraryForTests } from '../src/main/tests/library'
import { planReuse, type OldCell } from '../src/main/tests/reuse'
import { makeGridPng, waitFor } from './helpers/fakeClient'
import { createHarness, makeRecipe, makeSettings, seededRandom, type Harness } from './helpers/fakeRecipes'

/** Lets a test make the writes of tests.json fail: `allow` is how many more of them succeed. */
const ctl = vi.hoisted(() => ({ allow: Number.POSITIVE_INFINITY }))
vi.mock('node:fs', async (importOriginal) => {
  const real = await importOriginal<typeof import('node:fs')>()
  return {
    ...real,
    renameSync: (from: string, to: string) => {
      if (String(to).endsWith('tests.json') && ctl.allow-- <= 0) throw new Error('disk full')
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

const A = 'krea2/a_000100.safetensors'
const B = 'krea2/a_000200.safetensors'
const OLD = 1000
const entry = (file: string, addedAt?: number): LoraEntry => ({ file, familySource: 'unknown', adapter: 'lora', triggers: ['cat'], triggerSource: 'none', ...(addedAt !== undefined ? { addedAt } : {}) })

/** makeRecipe() with settings that reach the graph, so the real build() can be used. */
function realRecipe(): Recipe {
  const r = makeRecipe()
  r.graph['2'] = { class_type: 'CLIPTextEncode', inputs: { text: '' } }
  r.graph['3'].inputs.steps = 1
  r.params = [
    { key: 'prompt', label: 'Prompt', kind: 'text', targets: [{ node: '2', input: 'text' }], default: '' },
    { key: 'seed', label: 'Seed', kind: 'seed', targets: [{ node: '3', input: 'seed' }], default: 0 },
    { key: 'steps', label: 'Steps', kind: 'int', targets: [{ node: '3', input: 'steps' }], default: 4 }
  ]
  r.modelSlots = [
    { slot: 'diffusion', label: 'Model', folder: 'diffusion_models', target: { node: '1', input: 'unet_name' } },
    { slot: 'textEncoder', label: 'Text encoder', folder: 'text_encoders', target: { node: '1', input: 'clip_name' } }
  ] as Recipe['modelSlots']
  r.graph['1'].inputs.clip_name = 'x'
  r.loraChain = { from: ['1', 0], to: [{ node: '3', input: 'model' }] }
  return r
}

const base = (over: Partial<JobSettings> = {}): JobSettings =>
  makeSettings({ values: { prompt: 'a cat', seed: 11, steps: 4 }, loras: [{ file: A, strength: 1, triggers: ['cat'] }], ...over })

function spec(over: Partial<TestSpec> = {}): TestSpec {
  return { name: 'old', base: base(), x: { kind: 'loraStrength', loraIndex: 0, values: [0.5, 1] }, seeds: [11], gpu: 'both', ...over }
}

interface Setup {
  svc: TestServiceImpl
  emitted: TestStatus[][]
  loras: { list: LoraEntry[]; fresh: (boolean | undefined)[]; fail?: boolean }
  lib: Library
  recipe: Recipe
}

async function setup(online = true): Promise<Setup> {
  h = h ?? createHarness({ servers: [{ name: 'fast', autoMs: 5 }] })
  const recipe = realRecipe()
  h.recipes.get = (id) => (id === recipe.id ? recipe : undefined)
  const loras: Setup['loras'] = { list: [entry(A, OLD), entry(B, OLD)], fresh: [] }
  h.recipes.build = (s, jobId, info) => {
    const fail = h!.recipes.failWhen?.(s)
    if (fail) throw new Error(fail)
    return buildJob(s.recipeId === recipe.id ? recipe : undefined, s, jobId, info)
  }
  if (!online) for (const f of h.fakes) f.online = false
  const emitted: TestStatus[][] = []
  const svc = createTestService({
    appDataDir: h.appData,
    recipes: h.recipes,
    scheduler: h.scheduler,
    library: h.library,
    loras: async (_id, fresh) => {
      loras.fresh.push(fresh)
      if (loras.fail) throw new Error('offline')
      return loras.list
    },
    onTests: (t) => emitted.push(t),
    random: seededRandom(5)
  })
  await h.scheduler.start()
  return { svc, emitted, loras, lib: libraryForTests(h.library, svc), recipe }
}

const get = (svc: TestServiceImpl, id: string): TestStatus => svc.list().find((t) => t.run.id === id)!
const ended = (svc: TestServiceImpl, id: string): boolean => get(svc, id).cells.every((c) => ['done', 'failed', 'cancelled', 'gone'].includes(c.state))
async function finished(svc: TestServiceImpl, s: TestSpec): Promise<TestStatus> {
  const st = await svc.run(s)
  await waitFor(() => ended(svc, st.run.id), 8000, 'the test ended')
  return get(svc, st.run.id)
}
const jobIds = (s: TestStatus): string[] => s.run.cells.map((c) => c.jobId)

describe('extend', () => {
  it('reuses the finished pictures by job id, renders only the rest, and leaves the old test alone', async () => {
    const { svc, lib } = await setup()
    const old = await finished(svc, spec())
    const oldGrid = await svc.saveGrid(old.run.id, makeGridPng(20, 20))
    const record = (): unknown => JSON.parse(readFileSync(join(h!.appData, 'tests.json'), 'utf8')).tests.find((t: { id: string }) => t.id === old.run.id)
    const before = record()

    const more = spec({ name: 'new', seeds: [11, 12] })
    const preview = await svc.previewExtend(old.run.id, more)
    expect(preview).toEqual({ cells: 4, cols: ['0.5', '1.0'], rows: ['seed 11', 'seed 12'], reused: 2, render: 2, why: [{ reason: RENDER_REASONS.added, count: 2 }], unknownDates: 0 })
    expect(h!.scheduler.list().length).toBe(2)

    const st = await svc.extend(old.run.id, more, 2)
    expect(jobIds(st).slice(0, 2)).toEqual(jobIds(old))
    const own = h!.scheduler.list().filter((j) => j.testId === st.run.id)
    expect(own.map((j) => j.id)).toEqual(jobIds(st).slice(2))
    expect(own.map((j) => [j.settings.values.seed, j.settings.loras[0].strength])).toEqual([[12, 0.5], [12, 1]])
    expect(st.cells.slice(0, 2).map((c) => c.state)).toEqual(['done', 'done'])
    expect(st.run.cells.map((c) => [c.col, c.row])).toEqual([[0, 0], [1, 0], [0, 1], [1, 1]])
    await waitFor(() => ended(svc, st.run.id), 8000, 'the new test ended')
    expect(get(svc, st.run.id).needsGrid).toBe(true)

    // the gallery shows all four, and never the old test's grid
    const shown = lib.query({ testId: st.run.id, limit: 50 }).items
    expect(shown.map((i) => i.jobId).sort()).toEqual([...jobIds(st)].sort())
    expect(lib.query({ testId: old.run.id, limit: 50 }).items.map((i) => i.id)).toContain(oldGrid)
    expect(record()).toEqual(before)

    // also once the queue was cleared, and after a restart
    h!.scheduler.clearFinished()
    svc.libraryChanged()
    expect(get(svc, st.run.id).cells.map((c) => c.state)).toEqual(['done', 'done', 'done', 'done'])
    const again = (await setup()).svc
    expect(get(again, st.run.id).cells.map((c) => c.itemId)).toEqual(jobIds(st).map((j) => `${j}-1`))
    // and a reused picture can be reused again
    expect(await again.previewExtend(st.run.id, more)).toMatchObject({ reused: 4, render: 0, why: [] })
  })

  it('makes the test of reused pictures alone without queueing, and it still gets its grid', async () => {
    const { svc, lib } = await setup()
    const old = await finished(svc, spec())
    const submit = vi.spyOn(h!.scheduler, 'submitJobs')
    const st = await svc.extend(old.run.id, spec({ name: 'half', x: { kind: 'loraStrength', loraIndex: 0, values: [1] } }), 0)
    expect(submit).not.toHaveBeenCalled()
    expect(jobIds(st)).toEqual([jobIds(old)[1]])
    expect(st.needsGrid).toBe(true)
    await svc.saveGrid(st.run.id, makeGridPng(20, 20))
    expect(lib.query({ testId: st.run.id, limit: 9 }).total).toBe(2)
    // a removed test still shows its reused pictures: its grid names them
    svc.remove(st.run.id)
    expect(lib.query({ testId: st.run.id, limit: 9 }).total).toBe(2)
    expect(get(svc, old.run.id).cells.every((c) => c.state === 'done')).toBe(true)
  })

  it('fills the gaps: a failed, a cancelled and a trashed picture are rendered, each with its reason', async () => {
    const { svc, lib } = await setup()
    const s = spec({ x: { kind: 'loraStrength', loraIndex: 0, values: [0.25, 0.5, 1] } })
    const old = await finished(svc, s)
    const [first, second] = jobIds(old)
    await lib.trash([`${first}-1`])
    const list = h!.scheduler.list.bind(h!.scheduler)
    vi.spyOn(h!.scheduler, 'list').mockImplementation(() => list().map((j) => (j.id === second ? { ...j, state: 'failed', resultIds: [] } : j)))
    expect(await svc.previewExtend(old.run.id, s)).toMatchObject({
      reused: 1,
      render: 2,
      why: [{ reason: RENDER_REASONS.lost, count: 1 }, { reason: RENDER_REASONS.gone, count: 1 }]
    })
  })

  it('refuses to render more than the page said, and saves and queues nothing then', async () => {
    const { svc, loras } = await setup()
    const old = await finished(svc, spec())
    await expect(svc.extend(old.run.id, spec({ seeds: [11, 12] }), 1)).rejects.toThrow('would now render 2 pictures, not 1')
    // a LoRA file replaced after the count was shown: the list is read past its cache
    loras.list = [entry(A, Date.now() + 60_000), entry(B, OLD)]
    await expect(svc.extend(old.run.id, spec(), 0)).rejects.toThrow('would now render 2 pictures, not 0')
    expect(loras.fresh.at(-1)).toBe(true)
    expect(svc.list().length).toBe(1)
    expect(h!.scheduler.list().length).toBe(2)
  })

  it('refuses a test that is not finished or not in the list, and a cell that cannot be built', async () => {
    const { svc } = await setup(false)
    const old = await svc.run(spec())
    await expect(svc.previewExtend(old.run.id, spec())).rejects.toThrow('still being made')
    await expect(svc.extend(old.run.id, spec(), 9)).rejects.toThrow('still being made')
    await svc.cancel(old.run.id)
    h!.recipes.failWhen = () => 'no such node'
    await expect(svc.extend(old.run.id, spec(), 9)).rejects.toThrow('The test cannot be built: no such node')
    svc.remove(old.run.id)
    await expect(svc.previewExtend(old.run.id, spec())).rejects.toThrow('not in the list any more')
  })

  it('keeps the limit of 400 pictures in all', async () => {
    const { svc } = await setup()
    const old = await finished(svc, spec())
    const n = Array.from({ length: 16 }, (_x, i) => i + 1)
    const big = spec({ seeds: n, y: { kind: 'steps', values: n } })
    await expect(svc.previewExtend(old.run.id, big)).rejects.toThrow(/400/)
    await expect(svc.extend(old.run.id, big, 400)).rejects.toThrow(/400/)
  })

  it('cancelling or removing the new test touches only its own jobs', async () => {
    const { svc } = await setup()
    const old = await finished(svc, spec())
    for (const f of h!.fakes) f.online = false
    const st = await svc.extend(old.run.id, spec({ seeds: [11, 12] }), 2)
    const cancel = vi.spyOn(h!.scheduler, 'cancel')
    await svc.cancel(st.run.id)
    const asked = cancel.mock.calls.flat()
    expect(asked).not.toContain(jobIds(old)[0])
    expect(get(svc, st.run.id).cells.map((c) => c.state)).toEqual(['done', 'done', 'cancelled', 'cancelled'])
    svc.remove(st.run.id)
    expect(get(svc, old.run.id).cells.map((c) => c.state)).toEqual(['done', 'done'])
    expect(jobIds(old).every((j) => h!.library.get(`${j}-1`))).toBe(true)
  })

  it('the old test can be removed: the new one keeps the pictures', async () => {
    const { svc } = await setup()
    const old = await finished(svc, spec())
    const st = await svc.extend(old.run.id, spec(), 0)
    svc.remove(old.run.id)
    h!.scheduler.clearFinished()
    svc.libraryChanged()
    expect(get(svc, st.run.id).cells.map((c) => c.itemId)).toEqual(jobIds(old).map((j) => `${j}-1`))
  })

  it('a reused picture that is trashed or put back changes the new test too', async () => {
    const { svc, lib } = await setup()
    const old = await finished(svc, spec())
    const st = await svc.extend(old.run.id, spec(), 0)
    h!.scheduler.clearFinished()
    expect(get(svc, st.run.id).cells[0].state).toBe('done')
    const id = `${jobIds(old)[0]}-1`
    await lib.trash([id])
    expect(get(svc, st.run.id).cells.map((c) => c.state)).toEqual(['gone', 'done'])
    expect(get(svc, old.run.id).cells.map((c) => c.state)).toEqual(['gone', 'done'])
    // an added picture of that job is seen as well: only its job id is known to the new test
    const query = vi.spyOn(h!.library, 'query')
    svc.libraryChanged([], [jobIds(old)[0]])
    svc.list()
    expect(query.mock.calls.map((c) => c[0].testId)).toContain(st.run.id)
  })

  it('a queue that refuses leaves no test, and reused pictures stay where they are', async () => {
    const { svc } = await setup()
    const old = await finished(svc, spec())
    vi.spyOn(h!.scheduler, 'submitJobs').mockImplementation(() => {
      throw new Error('queue is full')
    })
    await expect(svc.extend(old.run.id, spec({ seeds: [11, 12] }), 2)).rejects.toThrow('could not be queued (queue is full)')
    expect(svc.list().map((t) => t.run.id)).toEqual([old.run.id])
  })

  it('jobs left behind by a failed start are put in their own cells, next to the reused ones', async () => {
    const { svc } = await setup()
    const old = await finished(svc, spec())
    for (const f of h!.fakes) f.online = false
    const submit = h!.scheduler.submitJobs.bind(h!.scheduler)
    vi.spyOn(h!.scheduler, 'submitJobs').mockImplementation((r) => {
      submit(r)
      throw new Error('disk full')
    })
    vi.spyOn(h!.scheduler, 'cancel').mockRejectedValue(new Error('no answer'))
    vi.spyOn(h!.scheduler, 'cancelBatch').mockRejectedValue(new Error('no answer'))
    // the reused pictures are the second row now
    await expect(svc.extend(old.run.id, spec({ name: 'kept', seeds: [12, 11] }), 2)).rejects.toThrow('the test was kept')
    const kept = svc.list().find((t) => t.run.spec.name === 'kept')!
    const own = h!.scheduler.list().filter((j) => j.testId === kept.run.id)
    expect(kept.run.cells).toEqual([
      { col: 0, row: 0, jobId: own[0].id },
      { col: 1, row: 0, jobId: own[1].id },
      { col: 0, row: 1, jobId: jobIds(old)[0] },
      { col: 1, row: 1, jobId: jobIds(old)[1] }
    ])
  })

  it('a record that cannot be saved is taken back, with and without pictures to render', async () => {
    const { svc } = await setup()
    const old = await finished(svc, spec())
    for (const f of h!.fakes) f.online = false
    for (const [s, render] of [[spec(), 0], [spec({ seeds: [11, 12] }), 2]] as const) {
      ctl.allow = 1 // the empty record is written, the one with the cells is not
      await expect(svc.extend(old.run.id, s, render)).rejects.toThrow('could not be saved')
      ctl.allow = Number.POSITIVE_INFINITY
      expect(get(svc, old.run.id).cells.map((c) => c.state)).toEqual(['done', 'done'])
    }
    expect(h!.scheduler.list().filter((j) => j.testId !== old.run.id).every((j) => j.state === 'cancelled')).toBe(true)
  })
})

describe('when a picture is not reused', () => {
  it('a changed recipe, other trigger words or a newer LoRA file: rendered again', async () => {
    const { svc, loras, recipe } = await setup()
    const old = await finished(svc, spec())
    const why = async (s = spec()): Promise<unknown> => (await svc.previewExtend(old.run.id, s)).why
    expect(await why()).toEqual([])
    recipe.graph['3'].inputs.cfg = 2
    expect(await why()).toEqual([{ reason: RENDER_REASONS.changed, count: 2 }])
    delete recipe.graph['3'].inputs.cfg
    expect(await why(spec({ base: base({ loras: [{ file: A, strength: 1, triggers: ['dog'] }] }) }))).toEqual([{ reason: RENDER_REASONS.changed, count: 2 }])
    loras.list = [entry(A, Date.now() + 60_000)]
    expect(await why()).toEqual([{ reason: RENDER_REASONS.newerLora, count: 2 }])
  })

  it('no server online: the list seen before is used, so nothing looks changed', async () => {
    const { svc, loras } = await setup()
    const old = await finished(svc, spec())
    loras.list = []
    expect(await svc.previewExtend(old.run.id, spec())).toMatchObject({ reused: 2, render: 0 })
  })

  it('a picture deleted outside the app is rendered again', async () => {
    const { svc } = await setup()
    const old = await finished(svc, spec())
    rmSync(h!.library.get(old.cells[0].itemId!)!.file)
    expect(await svc.previewExtend(old.run.id, spec())).toMatchObject({ reused: 1, render: 1, why: [{ reason: RENDER_REASONS.gone, count: 1 }] })
  })

  it('compares the file date with the time the job was sent, not with the time it was filed', async () => {
    const { svc, loras } = await setup()
    const old = await finished(svc, spec())
    const sent = jobIds(old).map((j) => h!.library.get(`${j}-1`)!.timings.queuedAt as number)
    loras.list = [entry(A, Math.min(...sent))]
    expect((await svc.previewExtend(old.run.id, spec())).reused).toBe(2)
    loras.list = [entry(A, Math.max(...sent) + 1)]
    expect((await svc.previewExtend(old.run.id, spec())).reused).toBe(0)
  })

  it('an unknown file date reuses the picture and is counted, also when the list cannot be read', async () => {
    const { svc, loras } = await setup()
    const old = await finished(svc, spec())
    loras.fail = true
    expect(await svc.previewExtend(old.run.id, spec())).toMatchObject({ reused: 2, unknownDates: 2 })
    loras.fail = false
    loras.list = [entry(A)]
    expect(await svc.previewExtend(old.run.id, spec())).toMatchObject({ reused: 2, unknownDates: 2 })
  })
})

describe('planReuse', () => {
  const recipe = realRecipe()
  const build = (s: JobSettings, id: string) => buildJob(recipe, s, id, () => undefined)
  const picture = (jobId: string, settings: JobSettings, over: Partial<LibraryItem> = {}): OldCell => ({
    jobId,
    state: 'done',
    settings,
    item: { id: `${jobId}-1`, kind: 'image', jobId, settings, apiPrompt: build(settings, jobId).graph, timings: { queuedAt: 5000 }, ...over } as unknown as LibraryItem
  })
  const plan = (wanted: JobSettings[], old: OldCell[], at: number | undefined = OLD) =>
    planReuse({ recipe, wanted, old, build, lora: (f) => entry(f, at), datesCurrent: true })

  it('ignores the order of keys, and nothing else', () => {
    const cell = picture('j1', base())
    const flip = (v: unknown): unknown =>
      v && typeof v === 'object' && !Array.isArray(v) ? Object.fromEntries(Object.entries(v).reverse().map(([k, x]) => [k, flip(x)])) : v
    cell.item!.apiPrompt = flip(cell.item!.apiPrompt) as LibraryItem['apiPrompt']
    expect(plan([base()], [cell]).jobIds).toEqual(['j1'])
    cell.item!.apiPrompt['1'].inputs.unet_name = 'sub\\example_diffusion.safetensors'
    expect(plan([base()], [cell])).toMatchObject({ jobIds: [undefined], reasons: ['changed'] })
  })

  it('a picture whose graph names another job is not taken', () => {
    const cell = picture('j1', base())
    cell.item!.apiPrompt = build(base(), 'j2').graph
    expect(plan([base()], [cell]).jobIds).toEqual([undefined])
  })

  it('identical cells take a picture each while there are enough, then share', () => {
    const old = [picture('j1', base()), picture('j2', base())]
    expect(plan([base(), base(), base()], old).jobIds).toEqual(['j1', 'j2', 'j1'])
    expect(plan([base(), base({ values: { prompt: 'a cat', seed: 12, steps: 4 } })], old).jobIds).toEqual(['j1', undefined])
  })

  it('a missing or random seed never matches', () => {
    const noSeed = base({ values: { prompt: 'a cat', steps: 4 } })
    const zero = base({ values: { prompt: 'a cat', seed: 0, steps: 4 } })
    expect(build(noSeed, 'x').graph).toEqual(build(zero, 'x').graph)
    expect(plan([noSeed], [picture('j1', zero)]).jobIds).toEqual([undefined])
    expect(plan([zero], [picture('j1', zero)]).jobIds).toEqual(['j1'])
  })

  it('a picture that does not say when it was sent is rendered again when the file has a date', () => {
    const old = [picture('j1', base(), { timings: undefined as never })]
    expect(plan([base()], old).reasons).toEqual(['newerLora'])
    const none = base({ loras: [] })
    expect(plan([none], [picture('j1', none, { timings: undefined as never })]).jobIds).toEqual(['j1'])
  })

  it('a grid or a video is never a picture of a cell', () => {
    expect(plan([base()], [picture('j1', base(), { kind: 'grid' })]).jobIds).toEqual([undefined])
  })
})
