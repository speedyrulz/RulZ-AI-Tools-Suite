// "Add to this sweep" in the window: what the dialog holds, sends and says, and the store (loaded by path at run time, since
// this file is typechecked without DOM types) with a mocked window.rulz.
import { resolve } from 'node:path'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { GRID_START_CANCELLED, type GridAxis, type GridCell, type GridJob, type GridRequest } from '../src/shared/grid'
import { ADD_TWO_CARDS, type GridAddPlan } from '../src/shared/gridAdd'
import { DEFAULT_RECIPE } from '../src/shared/merge'
import {
  ADD_CHANGE,
  ADD_NO_IMAGE,
  ADD_ONE_PROMPT,
  ADD_ONE_SEED,
  NOTHING_TYPED,
  addOffReason,
  addStartReason,
  addTypedPrompt,
  addTypedSeed,
  addTypedValues,
  addedText,
  bigText,
  changesOf,
  columnLabels,
  draftCells,
  draftOf,
  draftProblem,
  fieldsOff,
  planText,
  putValue
} from '../src/renderer/src/lib/addTo'
import { estimateSweep, medianCellSeconds } from '../src/renderer/src/lib/grid'
import { entrySummary } from '../src/renderer/src/lib/history'
import { ZOOM_RUNNING } from '../src/renderer/src/lib/zoom'

vi.mock('sonner', () => ({ toast: { error: vi.fn(), info: vi.fn(), success: vi.fn() } }))

const RENDERER = resolve(__dirname, '../src/renderer/src')

const ratio = (values: number[]): GridAxis => ({ kind: 'ratio', loraIndex: null, values })
const request = (over: Partial<GridRequest> = {}): GridRequest => ({
  recipe: { ...DEFAULT_RECIPE, a: 'a.safetensors', b: 'b.safetensors', loras: [{ name: 'l.safetensors', strength: 1, clipStrength: 1 }] },
  axis: ratio([0, 0.5, 1]),
  prompts: ['one', 'two'],
  seed: 7,
  templatePath: 'C:\\flows\\t.json',
  ...over
})
const cell = (col: number, row: number, over: Partial<GridCell> = {}): GridCell => ({ col, row, status: 'done', file: `c${col}-r${row}.png`, error: null, seconds: 10, ...over })
const job = (over: Partial<GridJob> = {}): GridJob =>
  ({
    id: 'g1',
    request: request(),
    status: 'done',
    createdAt: new Date(2026, 11, 14, 10, 31).getTime(),
    finishedAt: 2000,
    cells: [0, 1].flatMap((row) => [0, 1, 2].map((col) => cell(col, row))),
    error: null,
    templateName: 't.json',
    ...over
  }) as GridJob
const files = (kind: 'modelFile' | 'loraFile', names: string[]): GridJob =>
  job({ request: request({ axis: { kind, loraIndex: kind === 'loraFile' ? 0 : null, values: names.map((_, i) => i), [kind === 'loraFile' ? 'loraFiles' : 'models']: names } }) })
const plan = (over: Partial<GridAddPlan> = {}): GridAddPlan => ({ cells: 8, reused: 6, blocks: [], confirms: [], ...over })

describe('the lists', () => {
  it('sends only what differs', () => {
    const j = job({ request: request({ axisY: { kind: 'loraStrength', loraIndex: 0, values: [0, 1] } }) })
    const d = draftOf(j)
    expect(d).toEqual({ values: [0, 0.5, 1], files: [], valuesY: [0, 1], prompts: ['one', 'two'], seeds: [7] })
    expect(changesOf(j, d)).toEqual({})
    expect(changesOf(j, { ...d, values: [0, 1], seeds: [8] })).toEqual({ values: [0, 1], seeds: [8] })
    expect(draftCells(j, { ...d, valuesY: [0, 0.5, 1] })).toBe(18)
    const f = files('modelFile', ['a', 'b'])
    expect(changesOf(f, { ...draftOf(f), files: ['a', 'b', 'c'] })).toEqual({ files: ['a', 'b', 'c'] })
    expect(draftOf(job({ request: request({ rowKind: 'seeds', prompts: ['one'], seeds: [3, 4] }) })).seeds).toEqual([3, 4])
  })

  it('puts a value where it belongs, and refuses what is no number or is there', () => {
    expect(putValue([0, 0.5, 1], 0.7)).toEqual([0, 0.5, 0.7, 1])
    expect(putValue([0, 1], 2)).toEqual([0, 1, 2])
    expect(putValue([1, 0.5, 0], 0.7)).toEqual([1, 0.7, 0.5, 0])
    expect(putValue([0.5, 0, 1], 0.7)).toEqual([0.5, 0, 1, 0.7])
    expect(addTypedValues([0, 1], '0.75, 0.25')).toEqual({ values: [0, 0.25, 0.75, 1], error: null })
    expect(addTypedValues([0, 1], '0.25 1.0')).toEqual({ values: [0, 1], error: '1 is in the list already.' })
    expect(addTypedValues([0, 1], 'x').error).toBe('"x" is not a number.')
    expect(addTypedValues([0, 1], ' ').error).toMatch(/^Type a value/)
    expect(addTypedPrompt(['one'], ' two ')).toEqual({ prompts: ['one', 'two'], error: null })
    expect(addTypedPrompt(['one'], 'one ').error).toMatch(/already/)
    expect(addTypedSeed([1], '2')).toEqual({ seeds: [1, 2], error: null })
    for (const bad of ['', '-1', '1.5', 'x', '1']) expect(addTypedSeed([1], bad).error, bad).not.toBeNull()
  })

  it('says what is wrong with them', () => {
    const j = job()
    const d = draftOf(j)
    expect(draftProblem(j, d)).toBeNull()
    expect(draftProblem(j, { ...d, values: [0] })).toBe('Give 2 to 8 values. You have 1.')
    expect(draftProblem(j, { ...d, values: [0, 2] })).toBe('2 is outside 0 to 1.')
    expect(draftProblem(j, { ...d, prompts: [] })).toBe('Write at least one prompt.')
    expect(draftProblem(j, { ...d, seeds: [] })).toBe('Give at least one seed.')
    expect(draftProblem(j, { ...d, seeds: [1, 2] })).toBe(ADD_ONE_SEED)
    const two = job({ request: request({ axisY: { kind: 'loraStrength', loraIndex: 0, values: [0, 1] } }) })
    expect(draftProblem(two, { ...draftOf(two), valuesY: [0] })).toBe('Second setting: Give 2 to 8 values. You have 1.')
    const f = files('loraFile', ['a', 'b'])
    expect(draftProblem(f, { ...draftOf(f), files: ['a'] })).toMatch(/LoRA files. You have 1/)
  })

  it('labels a column of files with its file', () => {
    const f = files('loraFile', ['x\\cat-1.safetensors', 'cat-2.safetensors'])
    expect(columnLabels(f, { ...draftOf(f), files: ['cat-2.safetensors', 'new.safetensors'] })).toEqual(['cat-2', 'new'])
    expect(columnLabels(job(), draftOf(job()))).toEqual(['0', '0.5', '1'])
  })

  it('tells model files with the same name apart by their folder', () => {
    const f = files('modelFile', ['full\\model.safetensors', 'quant/model.safetensors', 'x/other.safetensors'])
    expect(columnLabels(f, draftOf(f))).toEqual(['full/model', 'quant/model', 'other'])
  })
})

describe('what the window says', () => {
  it('why the button is off', () => {
    expect(addOffReason([job()], job())).toBeNull()
    expect(addOffReason([job(), job({ id: 'g2', status: 'running' })], job())).toBe(ZOOM_RUNNING)
    expect(addOffReason([], job({ request: request({ twoGpus: {} as never }) }))).toBe(ADD_TWO_CARDS)
    expect(addOffReason([], job({ cells: [cell(0, 0, { status: 'error', file: null })] }))).toBe(ADD_NO_IMAGE)
  })

  it('why Start is off', () => {
    const j = job()
    const d = { ...draftOf(j), values: [0, 0.5, 0.7, 1] }
    const s = { grids: [j], job: j, draft: d, typed: NOTHING_TYPED, plan: plan(), checking: false, starting: false, busy: false, ticks: [], big: false }
    expect(addStartReason(s)).toBeNull()
    expect(addStartReason({ ...s, draft: draftOf(j) })).toBe(ADD_CHANGE)
    expect(addStartReason({ ...s, typed: { ...NOTHING_TYPED, prompt: 'x' } })).toMatch(/not added yet/)
    expect(addStartReason({ ...s, draft: { ...d, values: [0] } })).toMatch(/^Give 2 to 8/)
    expect(addStartReason({ ...s, checking: true })).toMatch(/being checked/)
    expect(addStartReason({ ...s, plan: null })).toMatch(/could not be checked/)
    expect(addStartReason({ ...s, plan: plan({ blocks: ['x'] }) })).toMatch(/See above/)
    const asks = { ...s, plan: plan({ confirms: [{ code: 'a:1', message: 'm' }] }) }
    expect([addStartReason(asks), addStartReason({ ...asks, ticks: ['a:1'] })]).toEqual(['Tick every box above first.', null])
    const large = { ...s, plan: plan({ cells: 65 }) }
    expect([addStartReason(large), addStartReason({ ...large, big: true })]).toEqual(['Tick every box above first.', null])
    expect([bigText(64), bigText(65)]).toEqual([null, 'Yes, make a big sweep of 65 images'])
    expect(addStartReason({ ...s, busy: true })).toMatch(/being started/)
    expect(addStartReason({ ...s, starting: true })).toMatch(/being copied/)
  })

  it('text in a field that is switched off does not stop the start', () => {
    const j = job({ request: request({ prompts: ['one'] }) })
    const d = draftOf(j)
    const s = { grids: [j], job: j, draft: { ...d, seeds: [7, 8] }, typed: { ...NOTHING_TYPED, prompt: 'sunset' }, plan: plan(), checking: false, starting: false, busy: false, ticks: [], big: false }
    expect(fieldsOff(s.draft)).toEqual({ values: null, valuesY: null, prompt: ADD_ONE_PROMPT, seed: null })
    expect(addStartReason(s)).toBeNull()
    // It counts again as soon as the field is back.
    expect(addStartReason({ ...s, draft: { ...d, values: [0, 1] } })).toMatch(/not added yet/)
    const prompts = { ...s, draft: { ...d, prompts: ['one', 'two'] }, typed: { ...NOTHING_TYPED, seed: '5' } }
    expect([fieldsOff(prompts.draft).seed, addStartReason(prompts)]).toEqual([ADD_ONE_SEED, null])
    const full = { ...s, draft: { ...d, seeds: [1, 2, 3, 4] }, typed: { ...NOTHING_TYPED, seed: '5' } }
    expect([fieldsOff(full.draft).seed, addStartReason(full)]).toEqual(['The list is full (4 seeds).', null])
    expect(fieldsOff({ ...d, values: Array(8).fill(0), valuesY: Array(8).fill(0), prompts: Array(4).fill('x'), seeds: [] })).toEqual({
      values: 'The list is full (8 values).',
      valuesY: 'The list is full (8 values).',
      prompt: 'The list is full (4 prompts).',
      seed: null
    })
  })

  it('the times of the copied images count when a sweep made very few itself', () => {
    const old = job()
    // One new image, and the first one includes loading the models.
    const grown = job({ id: 'g2', createdAt: old.createdAt + 1, cells: [...Array.from({ length: 8 }, (_, i) => cell(i, 0, { reused: true, seconds: 6 })), cell(8, 0, { seconds: 60 })] })
    expect(estimateSweep([grown, old], 10)).toMatchObject({ perCell: 6, total: 60 })
    expect(planText([grown, old], grown, plan())).toContain('6 s per image')
    const small = job({ id: 'g3', createdAt: old.createdAt + 2, cells: [cell(0, 0, { seconds: 60 }), cell(1, 0, { seconds: 20 })] })
    // The newest one counts, however small: an older one can be of another workflow.
    expect(estimateSweep([small, old], 10)?.perCell).toBe(40)
  })

  it('counts the images, and takes the time from the ones a sweep made itself', () => {
    expect(planText([], job(), plan())).toBe('Of the 8 images, 6 are copied and 2 are made. About 20 s (10 s per image, from the sweep of 2026-12-14 10:31).')
    expect(planText([], job({ cells: [] }), plan({ cells: 2, reused: 1 }))).toBe('Of the 2 images, 1 is copied and 1 is made.')
    const mixed = job({ cells: [cell(0, 0, { reused: true, seconds: 100 }), cell(1, 0, { reused: true, seconds: 100 }), cell(2, 0, { seconds: 4 })] })
    expect(medianCellSeconds(mixed)).toBe(4)
    expect(medianCellSeconds(job({ cells: [cell(0, 0, { reused: true })] }))).toBeNull()
  })

  it('shows on Results and in History that it was added to another sweep', () => {
    const j = job({ id: 'g2', continuedFrom: { id: 'g1', reused: 6 } })
    expect(addedText(job(), [])).toBeNull()
    expect(addedText(j, [job(), j])).toBe('Made from the sweep of 2026-12-14 10:31 with Add to this sweep: 6 images were copied from it.')
    expect(addedText(j, [j])).toBe('Made from an earlier sweep with Add to this sweep: 6 images were copied from it.')
    const summary = (g: GridJob): string => entrySummary({ kind: 'grid', job: g } as never)
    expect(summary(j)).toBe(`${summary(job())} Made from an earlier sweep with Add to this sweep: 6 images were copied from it.`)
    expect(summary({ ...files('modelFile', ['a', 'b']), continuedFrom: { id: 'g1', reused: 1 } })).toMatch(/ Made from an earlier sweep with Add to this sweep: 1 image was copied from it\.$/)
    // The app stopped before anything was copied.
    const cut = job({ id: 'g2', continuedFrom: { id: 'g1', reused: 0 } })
    expect([addedText(cut, [job(), cut]), summary(cut)]).toEqual([null, summary(job())])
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
    const [app, grid, add] = [await load('stores/app.ts'), await load('stores/grid.ts'), await load('stores/addTo.ts')]
    s = { app: app.useApp, grid: grid.useGrid, add: add.useAddTo }
    s.grid.setState({ grids: [job()] })
    vi.useFakeTimers()
  })
  afterEach(() => void vi.useRealTimers())
  // eslint-disable-next-line @typescript-eslint/no-explicit-any
  const state = (): any => s.add.getState()
  const asked = (ch: string): unknown[][] => invoke.mock.calls.filter((c) => c[0] === ch)
  const made = job({ id: 'g2', createdAt: 5000, status: 'running', finishedAt: null, continuedFrom: { id: 'g1', reused: 6 } })

  it('asks once for quick changes, never for ones that cannot be used, and starts with the changes and the ticks', async () => {
    invoke.mockImplementation(async (ch: string) => (ch === 'grid:addPlan' ? plan({ confirms: [{ code: 'version:1', message: 'm' }] }) : made))
    state().open(job())
    expect(invoke).not.toHaveBeenCalled()
    state().edit({ values: [0] })
    await vi.advanceTimersByTimeAsync(1000)
    expect(invoke).not.toHaveBeenCalled()
    state().edit({ values: [0, 1] })
    state().edit({ values: [0, 0.7, 1] })
    expect(state()).toMatchObject({ checking: true, plan: null })
    await vi.advanceTimersByTimeAsync(1000)
    expect(asked('grid:addPlan')).toEqual([['grid:addPlan', 'g1', { values: [0, 0.7, 1] }]])
    // Not without the tick.
    await state().start()
    expect(asked('grid:addTo')).toEqual([])
    state().tick('version:1', true)
    await state().start()
    expect(asked('grid:addTo')).toEqual([['grid:addTo', 'g1', { values: [0, 0.7, 1] }, ['version:1']]])
    expect(state()).toMatchObject({ job: null, starting: false })
    expect([s.grid.getState().selectedId, s.grid.getState().starting, s.app.getState().page]).toEqual(['g2', false, 'sweep'])
  })

  it('an answer for an older change, or after closing, is dropped', async () => {
    const answers: Array<(p: GridAddPlan) => void> = []
    invoke.mockImplementation(() => new Promise((ok) => answers.push(ok)))
    state().open(job())
    state().edit({ values: [0, 0.7, 1] })
    await vi.advanceTimersByTimeAsync(1000)
    state().edit({ values: [0, 0.8, 1] })
    answers[0](plan({ reused: 1 }))
    await vi.advanceTimersByTimeAsync(1000)
    expect(state().plan).toBeNull()
    state().close()
    answers[1](plan())
    await vi.advanceTimersByTimeAsync(1000)
    expect(state()).toMatchObject({ job: null, plan: null })
  })

  it('stays open after a refusal with the reason, and after Cancel without one', async () => {
    let why = 'The images could not be copied, so nothing was started: ENOSPC'
    invoke.mockImplementation(async (ch: string) => {
      if (ch === 'grid:addPlan') return plan()
      throw new Error(`Error invoking remote method 'grid:addTo': Error: ${why}`)
    })
    state().open(job())
    state().edit({ values: [0, 0.7, 1] })
    await vi.advanceTimersByTimeAsync(1000)
    await state().start()
    expect(state()).toMatchObject({ job: { id: 'g1' }, starting: false, error: why })
    why = GRID_START_CANCELLED
    await state().start()
    expect(state()).toMatchObject({ job: { id: 'g1' }, starting: false, error: null })
    expect(s.grid.getState().starting).toBe(false)
  })

  it('Undo all changes also clears what was typed, and nothing is checked', async () => {
    state().open(job())
    state().edit({ values: [0, 0.7, 1] })
    state().type({ prompt: 'sunset', values: '0.3' })
    state().undo()
    await vi.advanceTimersByTimeAsync(1000)
    expect(state()).toMatchObject({ draft: draftOf(job()), typed: NOTHING_TYPED, checking: false, plan: null })
    expect(invoke).not.toHaveBeenCalled()
  })

  describe('drawn', () => {
    const UI = '../src/renderer/src/components/ui'
    const DIALOG = '../src/renderer/src/components/results/AddToSweep'
    /** The dialog with this draft. A server render reads zustand's INITIAL state, and draws nothing inside a portal. */
    const draw = async (j: GridJob, patch: Record<string, unknown>): Promise<string> => {
      const draft = { ...draftOf(j), ...patch }
      Object.assign(s.add.getInitialState(), { job: j, draft, typed: { ...NOTHING_TYPED, prompt: 'sunset' } })
      const { createElement } = await import('react')
      const { renderToStaticMarkup } = await import('react-dom/server')
      const ui = await import(/* @vite-ignore */ UI)
      vi.doMock(UI, () => ({ ...ui, Dialog: (p: { children: never; footer: never }) => createElement('div', null, p.children, p.footer) }))
      try {
        const { AddToSweepDialog } = await import(/* @vite-ignore */ DIALOG)
        return renderToStaticMarkup(createElement(AddToSweepDialog))
      } finally {
        vi.doUnmock(UI)
      }
    }

    it('says when a LoRA file is one of the merge too', async () => {
      const recipe = { ...request().recipe, loras: ['style.safetensors', 'e1.safetensors'].map((name) => ({ name, strength: 1, clipStrength: 1 })) }
      const j = job({ request: request({ recipe, axis: { kind: 'loraFile', loraIndex: 1, values: [0, 1], loraFiles: ['e1.safetensors', 'e2.safetensors'] } }) })
      expect(await draw(j, {})).not.toContain('Already a LoRA of the merge')
      expect(await draw(j, { files: ['e1.safetensors', 'e2.safetensors', 'style.safetensors'] })).toContain('Already a LoRA of the merge: style. It stays on in every column, and its own column has it twice.')
    })

    it('names the model file a button removes, also when two have the same name', async () => {
      const html = await draw(files('modelFile', ['full/model.safetensors', 'quant/model.safetensors']), {})
      expect(html).toContain('aria-label="Remove full/model"')
      expect(html).toContain('aria-label="Remove quant/model"')
    })

    it('switches the prompt off with a second seed, and says so instead of asking for it', async () => {
      const html = await draw(job({ request: request({ prompts: ['one'] }) }), { seeds: [7, 8] })
      expect(html).toMatch(/<input[^>]*aria-label="New prompt"[^>]*disabled=""|<input[^>]*disabled=""[^>]*aria-label="New prompt"/)
      expect(html).toContain(ADD_ONE_PROMPT)
      expect(html).not.toContain('was not added yet')
    })
  })

  it('a yes to a big sweep ends with the next change', async () => {
    invoke.mockImplementation(async () => plan({ cells: 70 }))
    state().open(job())
    state().edit({ values: [0, 0.7, 1] })
    await vi.advanceTimersByTimeAsync(1000)
    state().setBig(true)
    state().edit({ values: [0, 0.8, 1] })
    expect(state().big).toBe(false)
  })
})
