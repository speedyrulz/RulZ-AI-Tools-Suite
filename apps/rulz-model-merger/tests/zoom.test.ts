// "Zoom in": the values around a picked cell, what goes into the new request, and what the window says and sends. The store
// is loaded by path at run time (this file is typechecked without DOM types) with a mocked window.rulz.
import { resolve } from 'node:path'
import { beforeEach, describe, expect, it, vi } from 'vitest'
import { isFileAxis, type GridAxis, type GridCell, type GridJob, type GridRequest } from '../src/shared/grid'
import { DEFAULT_RECIPE } from '../src/shared/merge'
import { ZOOM_FILES, ZOOM_FINE, applyZoom, zoomRequest, type Zoom, type ZoomOptions } from '../src/shared/zoom'
import { ZOOM_NO_IMAGE, ZOOM_PICK, ZOOM_RUNNING, zoomOffReason, zoomPickedText, zoomRowText, zoomRowsLabel, zoomStartReason, zoomValueLines } from '../src/renderer/src/lib/zoom'

vi.mock('sonner', () => ({ toast: { error: vi.fn(), info: vi.fn(), success: vi.fn() } }))

const RENDERER = resolve(__dirname, '../src/renderer/src')

const ratio = (values: number[]): GridAxis => ({ kind: 'ratio', loraIndex: null, values })
const strength = (values: number[]): GridAxis => ({ kind: 'loraStrength', loraIndex: 0, values })
const request = (over: Partial<GridRequest> = {}): GridRequest => ({
  recipe: { ...DEFAULT_RECIPE, a: 'a.safetensors', b: 'b.safetensors', loras: [{ name: 'l.safetensors', strength: 1, clipStrength: 1 }] },
  axis: ratio([0, 0.5, 1]),
  prompts: ['one', 'two'],
  seed: 7,
  templatePath: 'C:\\flows\\t.json',
  ...over
})
const zoom = (req: GridRequest, col: number, row = 0, options?: ZoomOptions): Extract<Zoom, { problem: null }> => {
  const z = zoomRequest(req, { col, row }, options)
  if (z.problem !== null) throw new Error(z.problem)
  return z
}
const values = (tested: number[], col: number): number[] => zoom(request({ axis: ratio(tested) }), col).request.axis.values
const problem = (req: GridRequest, col = 0, row = 0, options?: ZoomOptions): string | null => zoomRequest(req, { col, row }, options).problem

describe('the values', () => {
  it('halves the way to both neighbours', () => {
    expect(values([0, 0.5, 1], 1)).toEqual([0, 0.25, 0.5, 0.75, 1])
    expect(values([0.2, 0.3, 0.7, 0.9], 1)).toEqual([0.2, 0.25, 0.3, 0.5, 0.7])
  })

  it('takes five even steps to the only neighbour at an end, never beyond what was tested', () => {
    expect(values([0, 0.5, 1], 0)).toEqual([0, 0.125, 0.25, 0.375, 0.5])
    expect(values([0, 0.5, 1], 2)).toEqual([0.5, 0.625, 0.75, 0.875, 1])
    expect(values([0.2, 0.8], 0)).toEqual([0.2, 0.35, 0.5, 0.65, 0.8])
  })

  it('goes by the sorted distinct values, whatever their order, also below zero', () => {
    expect(values([1, 0, 0.5, 0.5], 2)).toEqual([0, 0.25, 0.5, 0.75, 1])
    const req = request({ axis: strength([1, -1, 0]) })
    expect(zoom(req, 2).request.axis.values).toEqual([-1, -0.5, 0, 0.5, 1])
    expect(zoom(req, 1).request.axis.values).toEqual([-1, -0.75, -0.5, -0.25, 0])
    // No -0, which would show as another value in a saved sweep.
    const tiny = zoom(request({ axis: strength([-0.0001, 0.0002]) }), 0).request.axis.values
    expect(tiny).toEqual([-0.0001, 0, 0.0001, 0.0002])
    expect(Object.is(tiny[1], 0)).toBe(true)
  })

  it('rounds to 4 decimals and drops doubles', () => {
    expect(values([0, 0.0003], 0)).toEqual([0, 0.0001, 0.0002, 0.0003])
    expect(values([0.1, 0.1001, 0.2], 1)).toEqual([0.1, 0.1001, 0.1501, 0.2])
  })

  it('says when there is nothing finer to try', () => {
    expect(problem(request({ axis: ratio([0, 0.0001]) }))).toBe(ZOOM_FINE)
    expect(problem(request({ axis: ratio([0.1, 0.1001, 0.1002]) }), 1)).toBe(ZOOM_FINE)
    expect(problem(request({ axis: ratio([0.5, 0.5]) }))).toBe(ZOOM_FINE)
    expect(ZOOM_FINE).toBe('This is already as fine as it goes')
  })

  it('has nothing for model files, and says so for a damaged record instead of throwing', () => {
    expect(isFileAxis('modelFile')).toBe(true)
    expect(['ratio', 'multiplier', 'loraStrength', 'blockRatio'].some((k) => isFileAxis(k as GridAxis['kind']))).toBe(false)
    expect(problem(request({ axis: { kind: 'modelFile', loraIndex: null, values: [0, 1], models: ['a', 'b'] } }))).toBe(ZOOM_FILES)
    expect(problem(request({ axis: ratio(['x', 1] as unknown as number[]) }), 1)).toMatch(/not valid/)
    expect(problem(request({ rowKind: 'seeds' }))).toMatch(/not valid/)
  })
})

describe('the new request', () => {
  it('takes only the picked prompt, or all of them', () => {
    const one = zoom(request(), 1, 1)
    expect(one.changes).toEqual({ values: [0, 0.25, 0.5, 0.75, 1], pages: [1] })
    expect(one.request).toEqual({ ...request(), axis: ratio([0, 0.25, 0.5, 0.75, 1]), prompts: ['two'] })
    expect(one.cells).toBe(5)
    const all = zoom(request(), 1, 1, { allRows: true })
    expect(all.changes.pages).toBeUndefined()
    expect(all.request.prompts).toEqual(['one', 'two'])
    expect(all.cells).toBe(10)
  })

  it('takes only the picked seed, and keeps the rows as seeds', () => {
    const req = request({ rowKind: 'seeds', prompts: ['p'], seeds: [3, 4, 5] })
    const z = zoom(req, 1, 2)
    expect(z.request).toMatchObject({ rowKind: 'seeds', prompts: ['p'], seeds: [5], seed: 7 })
    expect(zoom(req, 1, 2, { allRows: true }).request.seeds).toEqual([3, 4, 5])
  })

  it('zooms both settings, or keeps the second one', () => {
    const req = request({ axisY: strength([0, 1, 2]) })
    // Rows: prompt "one" holds 0, 1, 2 of the second setting, then prompt "two".
    const both = zoom(req, 0, 4)
    expect(both.changes).toEqual({ values: [0, 0.125, 0.25, 0.375, 0.5], valuesY: [0, 0.5, 1, 1.5, 2], pages: [1] })
    expect(both.request.prompts).toEqual(['two'])
    expect(both.cells).toBe(25)
    const kept = zoom(req, 0, 4, { keepY: true })
    expect(kept.changes.valuesY).toBeUndefined()
    expect(kept.request.axisY).toEqual(req.axisY)
    expect(kept.cells).toBe(15)
  })

  it('one setting with something new is enough', () => {
    const req = request({ axis: ratio([0, 0.0001]), axisY: strength([0, 1]) })
    expect(zoom(req, 0).request.axisY?.values).toEqual([0, 0.25, 0.5, 0.75, 1])
    expect(problem(req, 0, 0, { keepY: true })).toBe(ZOOM_FINE)
  })

  it('keeps the blocks, the LoRA and everything else, and drops the two cards', () => {
    const two = { first: { index: 0, name: 'x' }, second: { index: 1, name: 'y' }, confirmed: [], references: true }
    const axis: GridAxis = { kind: 'blockRatio', loraIndex: null, values: [0, 1], blockKeys: ['double_blocks.1.'] }
    const req = request({ recipe: { ...request().recipe, mode: 'blocks' }, axis, axisY: strength([0, 1]), twoGpus: two })
    const next = zoom(req, 0).request
    expect(next.twoGpus).toBeUndefined()
    expect(next.axis.blockKeys).toEqual(['double_blocks.1.'])
    expect(next.axisY?.loraIndex).toBe(0)
    expect(next.recipe).toEqual(req.recipe)
    expect(next.templatePath).toBe(req.templatePath)
    expect(req.twoGpus).toEqual(two)
    expect(req.axis.values).toEqual([0, 1])
  })

  it('the main process takes no change that is not a zoom into the saved sweep', () => {
    const req = request()
    for (const bad of [
      null,
      {},
      { values: [0, 2] },
      { values: [-0.1, 0.5] },
      { values: [0.5] },
      { values: [0.5, 0.5] },
      { values: [0, '1'] },
      { values: [0, Number.NaN] },
      { values: [0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8] },
      { values: [0, 1], valuesY: [0, 1] },
      { values: [0, 1], pages: [] },
      { values: [0, 1], pages: [2] },
      { values: [0, 1], pages: [0, 0] },
      { values: [0, 1], pages: '0' }
    ]) {
      expect(() => applyZoom(req, bad), JSON.stringify(bad)).toThrow(/not valid/)
    }
    // Only the named changes count: nothing else of the request can be sent in.
    expect(applyZoom(req, { values: [0, 1], seed: 99, templatePath: 'other' })).toEqual({ ...req, axis: ratio([0, 1]) })
  })
})

const cells = (cols: number, rows: number): GridCell[] =>
  Array.from({ length: cols * rows }, (_, i) => ({ col: i % cols, row: Math.floor(i / cols), status: 'done', file: `c${i % cols}-r${Math.floor(i / cols)}.png`, error: null, seconds: 10 }))
const job = (over: Partial<GridJob> = {}): GridJob => ({
  id: 'g1',
  request: request(),
  templateName: 't.json',
  status: 'done',
  serverUrl: 'http://127.0.0.1:8188',
  own: true,
  createdAt: 1000,
  finishedAt: 2000,
  cells: cells(3, 2),
  progress: null,
  error: null,
  ...over
})

describe('what the window says', () => {
  it('the button has a reason whenever it is off', () => {
    const cell = { col: 1, row: 0 }
    expect(zoomOffReason([job()], job(), [cell])).toBeNull()
    expect(zoomOffReason([job()], job(), [])).toBe(ZOOM_PICK)
    expect(zoomOffReason([job()], job(), [cell, { col: 0, row: 0 }])).toBe(ZOOM_PICK)
    expect(zoomOffReason([job(), job({ id: 'g2', status: 'running' })], job(), [cell])).toBe(ZOOM_RUNNING)
    expect(zoomOffReason([], job(), [cell], true)).toBe(ZOOM_NO_IMAGE)
    expect(zoomOffReason([], job({ request: request({ axis: ratio([0, 0.0001]) }) }), [{ col: 0, row: 0 }])).toBe(ZOOM_FINE)
    const files = job({ request: request({ axis: { kind: 'modelFile', loraIndex: null, values: [0, 1], models: ['a', 'b'] } }) })
    expect(zoomOffReason([job({ status: 'running' })], files, [])).toBe(ZOOM_FILES)
  })

  it('Start has a reason whenever it is off', () => {
    const s = { grids: [job()], zoom: zoomRequest(request(), { col: 1, row: 0 }), starting: false, busy: false }
    expect(zoomStartReason(s)).toBeNull()
    expect(zoomStartReason({ ...s, starting: true })).toBe('Starting.')
    expect(zoomStartReason({ ...s, busy: true })).toBe('Starting.')
    expect(zoomStartReason({ ...s, grids: [job({ status: 'running' })] })).toBe(ZOOM_RUNNING)
    expect(zoomStartReason({ ...s, zoom: { problem: ZOOM_FINE } })).toBe(ZOOM_FINE)
  })

  it('names the picked values, the new ones and the rows', () => {
    const two = job({ request: request({ axisY: strength([0, 1, 2]) }) })
    expect(zoomPickedText(job(), { col: 1, row: 0 })).toBe('Ratio 0.5')
    expect(zoomPickedText(two, { col: 1, row: 4 })).toBe('Ratio 0.5 and l strength 1')
    expect(zoomValueLines(two, zoomRequest(two.request, { col: 1, row: 4 }, { keepY: true }))).toEqual([
      { name: 'Ratio', text: '0, 0.25, 0.5, 0.75, 1', kept: false },
      { name: 'l strength', text: '0, 1, 2', kept: true }
    ])
    expect(zoomValueLines(job(), { problem: ZOOM_FINE })).toEqual([])
    expect(zoomRowsLabel(job())).toBe('All 2 prompts, not only the picked one')
    expect(zoomRowsLabel(job({ request: request({ prompts: ['one'] }) }))).toBeNull()
    expect(zoomRowText(two, { col: 0, row: 4 })).toBe('Prompt: two')
    const seeds = job({ request: request({ rowKind: 'seeds', prompts: ['p'], seeds: [3, 4] }) })
    expect(zoomRowsLabel(seeds)).toBe('All 2 seeds, not only the picked one')
    expect(zoomRowText(seeds, { col: 0, row: 1 })).toBe('Seed: 4')
  })
})

describe('the store', () => {
  const invoke = vi.fn()

  // eslint-disable-next-line @typescript-eslint/no-explicit-any
  let s: Record<string, any>
  beforeEach(async () => {
    vi.resetModules()
    invoke.mockReset()
    const g = globalThis as unknown as Record<string, unknown>
    g.localStorage = { getItem: () => null, setItem: () => undefined, removeItem: () => undefined }
    g.window = { rulz: { invoke, on: () => () => undefined }, setTimeout: globalThis.setTimeout, clearTimeout: globalThis.clearTimeout, addEventListener: vi.fn(), removeEventListener: vi.fn() }
    // eslint-disable-next-line @typescript-eslint/no-explicit-any
    const load = (p: string): Promise<Record<string, any>> => import(/* @vite-ignore */ resolve(RENDERER, p))
    const [app, grid, merge, z] = [await load('stores/app.ts'), await load('stores/grid.ts'), await load('stores/merge.ts'), await load('stores/zoom.ts')]
    s = { app: app.useApp, grid: grid.useGrid, merge: merge.useMerge, zoom: z.useZoom }
    s.grid.setState({ grids: [job()] })
  })
  const state = (): Record<string, unknown> => s.zoom.getState()
  const made = job({ id: 'g2', createdAt: 5000, status: 'running', finishedAt: null, sourceId: 'g1' })

  it('sends only the source and the changes, shows the new sweep and leaves the form alone', async () => {
    invoke.mockImplementation(async (ch: string) => (ch === 'grid:filesChanged' ? true : made))
    const form = (): unknown => {
      const g = s.grid.getState()
      return [g.axisKey, g.valuesText, g.prompts, g.seed, g.template, s.merge.getState().recipe]
    }
    const before = structuredClone(form())
    s.zoom.getState().open(job(), { col: 1, row: 1 })
    await vi.waitFor(() => expect(state().filesChanged).toBe(true))
    await s.zoom.getState().start()
    expect(invoke).toHaveBeenCalledWith('grid:zoom', 'g1', { values: [0, 0.25, 0.5, 0.75, 1], pages: [1] })
    expect(state()).toMatchObject({ job: null, starting: false })
    expect(s.grid.getState().selectedId).toBe('g2')
    expect(s.grid.getState().starting).toBe(false)
    expect(s.grid.getState().grids.map((g: GridJob) => g.id)).toEqual(['g2', 'g1'])
    expect(s.app.getState().page).toBe('sweep')
    expect(form()).toEqual(before)
  })

  it('sends the ticks, and keeps the dialog open with the reason of a refusal', async () => {
    invoke.mockImplementation(async (ch: string) => {
      if (ch === 'grid:filesChanged') return false
      throw new Error("Error invoking remote method 'grid:zoom': Error: No ComfyUI server is reachable.")
    })
    s.zoom.getState().open(job({ request: request({ axisY: strength([0, 1]) }) }), { col: 1, row: 0 })
    s.zoom.getState().setKeepY(true)
    s.zoom.getState().setAllRows(true)
    await s.zoom.getState().start()
    expect(invoke).toHaveBeenCalledWith('grid:zoom', 'g1', { values: [0, 0.25, 0.5, 0.75, 1] })
    expect(state()).toMatchObject({ job: { id: 'g1' }, starting: false, error: 'No ComfyUI server is reachable.' })
    expect(s.grid.getState().starting).toBe(false)
  })

  it('does not start beside another start, and an answer about files after closing changes nothing', async () => {
    let answer!: (v: boolean) => void
    invoke.mockReturnValueOnce(new Promise((ok) => (answer = ok)))
    s.zoom.getState().open(job(), { col: 1, row: 0 })
    s.grid.setState({ starting: true })
    await s.zoom.getState().start()
    expect(invoke).toHaveBeenCalledTimes(1)
    s.zoom.getState().close()
    answer(true)
    await new Promise((ok) => setTimeout(ok, 0))
    expect(state()).toMatchObject({ job: null, filesChanged: false })
  })
})
