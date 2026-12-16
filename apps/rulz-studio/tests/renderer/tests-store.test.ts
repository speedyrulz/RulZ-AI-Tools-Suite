import type { TestStatus } from '@shared/types'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { EMPTY_FILTERS, filtersToQuery } from '@renderer/lib/gallery'
import { buildSpec, type SpecInput } from '@renderer/lib/test-spec'
import { useApp } from '@renderer/stores/app'
import { useCatalog } from '@renderer/stores/catalog'
import { useCreate } from '@renderer/stores/create'
import { startEvents } from '@renderer/stores/events'
import { useGallery } from '@renderer/stores/gallery'
import { resetTestsModule, setGridRenderer, useTests } from '@renderer/stores/tests'
import { boot, teardown, type Harness } from './helpers'

const PNG = new Uint8Array([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a, 0, 0, 0, 13, 0x49, 0x48, 0x44, 0x52, 0, 0, 4, 0, 0, 0, 2, 0])
const tests = () => useTests.getState()

let h: Harness
let stop: () => void
beforeEach(async () => {
  h = await boot()
  stop = startEvents()
})
afterEach(() => {
  stop()
  teardown()
})

/** A strength sweep over a LoRA on the Create page. */
async function strengthSpec(values = [0, 0.5, 1]) {
  useCreate.getState().addLora(useCatalog.getState().loras.find((l) => l.file.includes('example_person'))!)
  expect(tests().takeFromCreate()).toBe(true)
  tests().setStrengthValues(values)
  const s = useTests.getState()
  const input: SpecInput = {
    mode: 'strength',
    base: s.base,
    strength: { slot: s.strengthSlot, values: s.strengthValues },
    checkpoints: { slot: 0, files: [], includeNone: false },
    xy: { x: null, y: null },
    prompts: [],
    seeds: s.seeds,
    gpu: 'launcher:test-5060',
    name: 'Sweep',
    loras: useCatalog.getState().loras,
    recipes: useCatalog.getState().recipes
  }
  const r = buildSpec(input)
  if (!('spec' in r)) throw new Error(r.error)
  return r.spec
}

async function finishAll(): Promise<void> {
  while (h.fake.fake.advanceTests()) await Promise.resolve()
  await new Promise((r) => setTimeout(r, 0))
}

describe('base settings', () => {
  it('takes the Create page settings, with its LoRAs and the seed', () => {
    useCreate.getState().addLora(useCatalog.getState().loras.find((l) => l.file.includes('example_person'))!)
    expect(tests().takeFromCreate()).toBe(true)
    const b = tests().base!
    expect(b).toEqual(useCreate.getState().buildSettings())
    expect(b.loras).toHaveLength(1)
    expect(tests().seeds).toEqual([Number(b.values.seed)])
    expect(tests().x?.kind).toBe('loraStrength')
    // A copy, not the Create page's own object.
    expect(b).not.toBe(useCreate.getState().buildSettings())
  })

  it('starts the X axis on a kind the base allows when it has no LoRA', () => {
    tests().takeFromCreate()
    expect(tests().x?.kind).toBe('variant')
  })

  it('opens from a Gallery picture and goes to the Test page', async () => {
    await useGallery.getState().load()
    const item = useGallery.getState().items.find((i) => i.settings.loras.length > 0)!
    await useGallery.getState().openDetail(item.id)
    tests().openWithItem(item)
    expect(useApp.getState().page).toBe('test')
    expect(useGallery.getState().detailId).toBeNull()
    expect(tests().base?.loras[0].file).toBe(item.settings.loras[0].file)
    expect(tests().base?.values.seed).toBe(item.settings.values.seed)
    expect(tests().seeds).toEqual([Number(item.settings.values.seed)])
  })
})

describe('running a test', () => {
  it('previews the count and runs, then follows the cells through the events', async () => {
    const spec = await strengthSpec()
    const preview = await h.fake.tests.preview(spec)
    expect(preview).toMatchObject({ cells: 3, cols: ['0', '0.5', '1'] })
    expect(await tests().run(spec)).toBe(true)
    expect(tests().tests).toHaveLength(1)
    expect(tests().focusTestId).toBe(tests().tests[0].run.id)
    expect(h.infos[0]).toContain('Sweep')
    h.fake.fake.advanceTests()
    h.fake.fake.advanceTests()
    expect(tests().tests[0].cells.map((c) => c.state)).toEqual(['done', 'queued', 'queued'])
    expect(tests().tests[0].cells[0].itemId).toBeTruthy()
  })

  it('tells the user in plain words when the spec is refused', async () => {
    const spec = await strengthSpec()
    spec.x = { kind: 'loraStrength', loraIndex: 5, values: [1] }
    expect(await tests().run(spec)).toBe(false)
    expect(h.errors[0]).toMatch(/no LoRA number 6/)
    expect(tests().running).toBe(false)
  })

  it('cancels and removes', async () => {
    await tests().run(await strengthSpec())
    const id = tests().tests[0].run.id
    await tests().cancel(id)
    expect(tests().tests[0].cells.every((c) => c.state === 'cancelled')).toBe(true)
    await tests().remove(id)
    expect(tests().tests).toHaveLength(0)
    expect(h.fake.fake.state.tests).toHaveLength(0)
  })
})

describe('grid pictures', () => {
  it('draws the grid once when the last cell finishes and saves it', async () => {
    const render = vi.fn(async (_status: TestStatus) => PNG)
    setGridRenderer(render)
    await tests().run(await strengthSpec())
    const id = tests().tests[0].run.id
    await finishAll()
    expect(render).toHaveBeenCalledTimes(1)
    expect(h.fake.fake.state.savedGrids[id]).toEqual(PNG)
    expect(tests().tests[0].run.gridItemId).toBe(`${id}-1`)
    expect(tests().tests[0].needsGrid).toBe(false)
    const grid = h.fake.fake.state.items.find((i) => i.id === `${id}-1`)!
    expect(grid).toMatchObject({ kind: 'grid', testId: id, width: 1024, height: 512 })
    expect(h.errors).toEqual([])
  })

  it('does not draw the same test twice while the first drawing is still going', async () => {
    let release: (png: Uint8Array) => void = () => undefined
    const render = vi.fn(() => new Promise<Uint8Array>((resolve) => (release = resolve)))
    setGridRenderer(render)
    await tests().run(await strengthSpec([1]))
    h.fake.fake.advanceTests()
    h.fake.fake.advanceTests()
    // The list arrives again (any other change emits it) before the drawing is done.
    h.fake.fake.emitTests()
    h.fake.fake.emitTests()
    tests().setTests(structuredClone(h.fake.fake.state.tests))
    await vi.waitFor(() => expect(render).toHaveBeenCalledTimes(1))
    release(PNG)
    await new Promise((r) => setTimeout(r, 0))
    // A stale list that still says needsGrid does not start a second drawing either.
    const stale = structuredClone(h.fake.fake.state.tests)
    stale[0].needsGrid = true
    tests().setTests(stale)
    expect(render).toHaveBeenCalledTimes(1)
    expect(Object.keys(h.fake.fake.state.savedGrids)).toHaveLength(1)
  })

  it('draws tests that finished while Studio was closed, when the list loads', async () => {
    const spec = await strengthSpec([0, 1])
    // Studio is "closed": no events reach the store while the test runs and finishes.
    stop()
    await h.fake.tests.run(spec)
    await finishAll()
    expect(tests().tests).toHaveLength(0)
    expect(h.fake.fake.state.tests[0].needsGrid).toBe(true)
    const render = vi.fn(async (_status: TestStatus) => PNG)
    setGridRenderer(render)
    await tests().load()
    expect(render).toHaveBeenCalledTimes(1)
    await new Promise((r) => setTimeout(r, 0))
    expect(Object.keys(h.fake.fake.state.savedGrids)).toEqual([h.fake.fake.state.tests[0].run.id])
    stop = startEvents()
  })

  it('reports a failed drawing once and does not loop', async () => {
    const render = vi.fn(async (_status: TestStatus) => {
      throw new Error('no canvas')
    })
    setGridRenderer(render)
    await tests().run(await strengthSpec([1]))
    await finishAll()
    expect(render).toHaveBeenCalledTimes(1)
    expect(h.errors).toHaveLength(1)
    expect(h.errors[0]).toContain('no canvas')
    tests().setTests(structuredClone(h.fake.fake.state.tests))
    expect(render).toHaveBeenCalledTimes(1)
  })
})

describe('gallery side', () => {
  it('Show pictures filters by test id and opens the Gallery', async () => {
    await tests().run(await strengthSpec())
    const id = tests().tests[0].run.id
    await finishAll()
    useGallery.getState().showTest(id)
    expect(useApp.getState().page).toBe('gallery')
    expect(useGallery.getState().filters.testId).toBe(id)
    await vi.waitFor(() => expect(useGallery.getState().items.length).toBeGreaterThan(0))
    expect(useGallery.getState().items.every((i) => i.testId === id)).toBe(true)
    expect(filtersToQuery(useGallery.getState().filters).testId).toBe(id)
  })

  it('Grids only asks for kind grid and the fake honours it', async () => {
    setGridRenderer(async () => PNG)
    await tests().run(await strengthSpec([1]))
    await finishAll()
    useGallery.getState().setFilters({ gridsOnly: true })
    expect(filtersToQuery(useGallery.getState().filters)).toMatchObject({ kind: 'grid' })
    expect(filtersToQuery({ ...EMPTY_FILTERS })).not.toHaveProperty('kind')
    await useGallery.getState().load()
    expect(useGallery.getState().items.map((i) => i.kind)).toEqual(['grid'])
  })
})

describe('prompt sets', () => {
  it('saves, renames and removes, and forgets a removed choice', async () => {
    await tests().load()
    expect(tests().promptSets).toHaveLength(1)
    expect(await tests().savePromptSet({ name: 'Cats', prompts: ['a cat', 'two cats'] })).toBe(true)
    expect(tests().promptSets.map((p) => p.name)).toEqual(['Portraits', 'Cats'])
    const cats = tests().promptSets[1]
    await tests().savePromptSet({ id: cats.id, name: 'Dogs', prompts: ['a dog'] })
    expect(tests().promptSets[1]).toMatchObject({ id: cats.id, name: 'Dogs', prompts: ['a dog'] })
    tests().setPromptSetId(cats.id)
    await tests().removePromptSet(cats.id)
    expect(tests().promptSets).toHaveLength(1)
    expect(tests().promptSetId).toBe('')
  })

  it('shows a refusal as an error', async () => {
    expect(await tests().savePromptSet({ name: '  ', prompts: ['x'] })).toBe(false)
    expect(h.errors[0]).toMatch(/name/)
  })
})

describe('checkpoint groups', () => {
  it('lists runs from the server and ticks all files of the chosen one', async () => {
    await tests().loadGroups()
    expect(tests().groups.map((g) => g.stem).sort()).toEqual(['krea2/example-run-a', 'misc/example-run-c', 'qwen21/example-run-b'])
    tests().pickGroup('krea2/example-run-a')
    expect(tests().ckptFiles).toHaveLength(4)
    tests().toggleCkptFile(tests().ckptFiles[1])
    expect(tests().ckptFiles).toHaveLength(3)
    tests().toggleCkptFile('krea2/example-run-a_001000.safetensors')
    expect(tests().ckptFiles).toEqual([500, 1000, 1500, 2000].map((n) => `krea2/example-run-a_${String(n).padStart(6, '0')}.safetensors`))
  })
})

describe('a grid that could not be drawn or saved', () => {
  it('records the reason, saves nothing, and Draw grid again tries once more', async () => {
    let fail = true
    const render = vi.fn(async (_status: TestStatus) => {
      if (fail) throw new Error('3 pictures of the test could not be loaded')
      return PNG
    })
    setGridRenderer(render)
    await tests().run(await strengthSpec([1]))
    await finishAll()
    const id = tests().tests[0].run.id
    expect(render).toHaveBeenCalledTimes(1)
    expect(tests().gridErrors[id]).toMatch(/could not be loaded/)
    expect(tests().tests[0].needsGrid).toBe(true)
    expect(h.fake.fake.state.savedGrids[id]).toBeUndefined()
    // a later list does not start it again by itself
    tests().setTests(structuredClone(h.fake.fake.state.tests))
    expect(render).toHaveBeenCalledTimes(1)
    expect(tests().gridErrors[id]).toBeDefined()
    fail = false
    await tests().redrawGrid(id)
    expect(render).toHaveBeenCalledTimes(2)
    expect(tests().gridErrors[id]).toBeUndefined()
    expect(h.fake.fake.state.savedGrids[id]).toEqual(PNG)
    expect(tests().tests[0].run.gridItemId).toBe(`${id}-1`)
  })

  it('treats a failed save the same way, and starts again at the next app start', async () => {
    const render = vi.fn(async (_status: TestStatus) => PNG)
    setGridRenderer(render)
    const real = h.fake.tests.saveGrid
    let broken = true
    h.fake.tests.saveGrid = async (testId, png) => {
      if (broken) throw new Error('disk full')
      return real(testId, png)
    }
    await tests().run(await strengthSpec([1]))
    await finishAll()
    const id = tests().tests[0].run.id
    expect(tests().gridErrors[id]).toMatch(/disk full/)
    expect(h.errors.some((m) => m.includes('disk full'))).toBe(true)
    // "the next app start": the handled flags are gone and the list comes again
    resetTestsModule()
    setGridRenderer(render)
    broken = false
    tests().setTests(structuredClone(h.fake.fake.state.tests))
    await vi.waitFor(() => expect(h.fake.fake.state.savedGrids[id]).toEqual(PNG))
    expect(tests().gridErrors[id]).toBeUndefined()
  })

  it('draws a new grid once when the saved one was trashed later in the same session', async () => {
    const render = vi.fn(async (_status: TestStatus) => PNG)
    setGridRenderer(render)
    await tests().run(await strengthSpec([1]))
    await finishAll()
    const id = tests().tests[0].run.id
    await vi.waitFor(() => expect(tests().tests[0].run.gridItemId).toBe(`${id}-1`))
    expect(render).toHaveBeenCalledTimes(1)
    // the grid picture is trashed: the status says the test needs a grid again
    const t = h.fake.fake.state.tests[0]
    delete t.run.gridItemId
    t.needsGrid = true
    delete h.fake.fake.state.savedGrids[id]
    h.fake.fake.emitTests()
    await vi.waitFor(() => expect(render).toHaveBeenCalledTimes(2))
    await vi.waitFor(() => expect(h.fake.fake.state.savedGrids[id]).toEqual(PNG))
    expect(tests().tests[0].run.gridItemId).toBe(`${id}-1`)
    // and only once: the lists that follow do not start another drawing
    h.fake.fake.emitTests()
    tests().setTests(structuredClone(h.fake.fake.state.tests))
    expect(render).toHaveBeenCalledTimes(2)
    expect(h.errors).toEqual([])
  })

  it('starts only one drawing for two quick Draw grid again presses, and shows it is drawing', async () => {
    let fail = true
    let release: (png: Uint8Array) => void = () => undefined
    const render = vi.fn((_status: TestStatus) =>
      fail ? Promise.reject(new Error('no canvas')) : new Promise<Uint8Array>((resolve) => (release = resolve))
    )
    setGridRenderer(render)
    await tests().run(await strengthSpec([1]))
    await finishAll()
    const id = tests().tests[0].run.id
    expect(render).toHaveBeenCalledTimes(1)
    expect(tests().gridDrawing[id]).toBeUndefined()
    fail = false
    const first = tests().redrawGrid(id)
    const second = tests().redrawGrid(id)
    await Promise.resolve()
    expect(tests().gridDrawing[id]).toBe(true)
    await second
    expect(render).toHaveBeenCalledTimes(2)
    release(PNG)
    await first
    expect(render).toHaveBeenCalledTimes(2)
    expect(tests().gridDrawing[id]).toBeUndefined()
    expect(Object.keys(h.fake.fake.state.savedGrids)).toEqual([id])
  })

  it('does nothing for a test that needs no grid', async () => {
    const render = vi.fn(async (_status: TestStatus) => PNG)
    setGridRenderer(render)
    await tests().run(await strengthSpec([1]))
    const id = tests().tests[0].run.id
    await tests().redrawGrid(id) // still running: needsGrid is false
    expect(render).not.toHaveBeenCalled()
  })
})
