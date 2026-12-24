// LoRA files as columns on the Sweep, Results and History pages: the pure logic, the stores and the parts that draw it. The
// renderer is loaded with dynamic imports, as grid-two-gpu-ui.test.ts does, so this file is typechecked like the other node tests.
import { beforeEach, describe, expect, it, vi } from 'vitest'
import type { GridAxis, GridJob, GridRequest } from '../src/shared/grid'
import type { HistoryEntry } from '../src/shared/history'
import { DEFAULT_RECIPE, MAX_LORAS, type MergeRecipe } from '../src/shared/merge'
import {
  LORA_FILE_STRENGTH_KEY,
  LORA_SLOTS_FULL,
  axisPickerOptions,
  axisPickerOptionsY,
  axisYLabelShort,
  buildBlockState,
  formFromRequest,
  gridBlockReason,
  gridImageName,
  loraFileNotes,
  loraFileSlots,
  loraFilesError,
  pickerKeyOf,
  recipeReadiness,
  resolveAxisOption,
  resolveAxisOptionY,
  sweepLoraProblem,
  twoGpuKeyOfForm
} from '../src/renderer/src/lib/grid'
import { candidateLabel } from '../src/renderer/src/lib/blind'
import { entrySummary, filterEntries } from '../src/renderer/src/lib/history'
import { cellImageName, cellTitle, columnLabel, yRowLabel } from '../src/renderer/src/lib/results'
import { cellIndexMap, chartName, referenceOptions, seriesForRow } from '../src/renderer/src/lib/scores'
import { zoomOffReason } from '../src/renderer/src/lib/zoom'
import { ZOOM_LORA_FILES } from '../src/shared/zoom'

type Lora = MergeRecipe['loras'][number]
const lora = (name: string, strength = 1, clipStrength = 1): Lora => ({ name, strength, clipStrength })
const E1 = 'epochs\\cat-000010.safetensors'
const E2 = 'epochs\\cat-000020.safetensors'
const E3 = 'cat.safetensors'
const FILES = [E1, E2, E3]
const style = lora('style.safetensors', 0.4, 0.3)
const recipe = (loras: Lora[] = [], over: Partial<MergeRecipe> = {}): MergeRecipe => ({ ...DEFAULT_RECIPE, a: 'a.safetensors', b: 'b.safetensors', loras, ...over })
const across = (over: Partial<GridAxis> = {}): GridAxis => ({ kind: 'loraFile', loraIndex: 1, values: [0, 1, 2], loraFiles: FILES, extraSlot: true, ...over })
const template = () => ({
  path: 'C:\\w\\flow.json',
  name: 'flow.json',
  error: null,
  warnings: [],
  modelLoader: { id: '1', classType: 'UNETLoader' },
  promptInput: { id: '2', input: 'text', classType: 'CLIPTextEncode' },
  seedInputs: [],
  imageOutputs: ['9'],
  defaultPrompt: null
})
/** An extra slot after "style", with its strength down the page. */
const request = (over: Partial<GridRequest> = {}): GridRequest => ({
  recipe: recipe([style, lora(E1, 0.8, 0.8)]),
  axis: across(),
  axisY: { kind: 'loraStrength', loraIndex: 1, values: [0, 0.5] },
  rowKind: 'prompts',
  prompts: ['one', 'two'],
  seed: 1,
  templatePath: 'C:\\w\\flow.json',
  ...over
})
const gridJob = (req = request()): GridJob => {
  const rows = req.prompts.length * (req.axisY?.values.length ?? 1)
  return {
    id: 'g1',
    request: req,
    templateName: 'flow.json',
    status: 'done',
    serverUrl: 'http://127.0.0.1:8188',
    own: true,
    createdAt: 1000,
    finishedAt: 2000,
    cells: Array.from({ length: rows * 3 }, (_, i) => ({ col: i % 3, row: Math.floor(i / 3), status: 'done' as const, file: `${i}.png`, error: null, seconds: 1 })),
    progress: null,
    error: null
  }
}

const COMPOSE = '../src/renderer/src/components/grid/compose'

describe('the pickers', () => {
  it('offer LoRA file once as the first setting, whatever slot is chosen', () => {
    expect(axisPickerOptions(recipe([style])).map((o) => o.key)).toEqual(['ratio', 'lora:0', 'loraFile', 'modelFile'])
    expect(['loraFile', 'loraFile:new', 'loraFile:3', 'modelFile', 'lora:1'].map(pickerKeyOf)).toEqual(['loraFile', 'loraFile', 'loraFile', 'modelFile', 'lora:1'])
    expect(resolveAxisOption(recipe([style]), 'loraFile')).toMatchObject({ key: 'loraFile:new', axis: { kind: 'loraFile', loraIndex: 1, extraSlot: true } })
    expect(resolveAxisOption(recipe([style]), 'loraFile:0')?.axis).toEqual({ kind: 'loraFile', loraIndex: 0 })
    // That LoRA is gone from the Merge page.
    expect(resolveAxisOption(recipe([style]), 'loraFile:4')?.key).toBe('loraFile:new')
  })

  it('offer every slot, and say why an extra one is off when the merge is full', () => {
    expect(loraFileSlots(recipe([style, lora('')]))).toEqual([
      { key: 'loraFile:new', label: 'An extra LoRA, only for this sweep', problem: null },
      { key: 'loraFile:0', label: 'In place of style (LoRA 1)', problem: null }
    ])
    const full = recipe(Array.from({ length: MAX_LORAS }, () => style))
    expect(loraFileSlots(full)[0].problem).toBe(LORA_SLOTS_FULL)
    expect(resolveAxisOption(full, 'loraFile')?.key).toBe('loraFile:0')
  })

  it('offer the strength of the files as the second setting, never files', () => {
    expect(axisPickerOptionsY(recipe([style]), 'loraFile:new').map((o) => [o.key, o.axis.loraIndex])).toEqual([[LORA_FILE_STRENGTH_KEY, 1], ['ratio', null], ['lora:0', 0]])
    expect(axisPickerOptionsY(recipe([style]), 'loraFile:0').map((o) => o.key)).toEqual([LORA_FILE_STRENGTH_KEY, 'ratio'])
    expect(resolveAxisOptionY(recipe([style]), 'lora:0', 'loraFile:0')?.key).toBe(LORA_FILE_STRENGTH_KEY)
    expect(resolveAxisOptionY(recipe([style]), LORA_FILE_STRENGTH_KEY, 'ratio')).toBeNull()
  })
})

describe('the notes and reasons', () => {
  const block = (over: Record<string, unknown> = {}, r = recipe([style]), check: unknown = null): string | null => {
    const form = { template: template(), axisKey: 'loraFile:new', valuesText: '', models: [], loraFiles: FILES, loraFileStrength: 1, blockKeys: [], axisYKey: 'none', valuesTextY: '', blockKeysY: [], rowKind: 'prompts', prompts: ['one'], seeds: [1], seed: 1, starting: false, startingSince: null, grids: [], ...over }
    return gridBlockReason(buildBlockState(true, form as never, r, check as never))
  }

  it('say what is wrong with the files', () => {
    expect(loraFilesError([E1])).toBe('Choose 2 to 8 LoRA files. You have 1.')
    expect(loraFilesError([E1, E1])).toBe('Every LoRA file must be different.')
    expect(loraFilesError(FILES)).toBeNull()
    expect(loraFileNotes(FILES, recipe([style, lora(E3)]), 0, [E1, E3])).toEqual([
      "Not in the server's LoRA list: cat-000020.",
      'Also a LoRA of the merge, so its column has it twice: cat.'
    ])
    // The file it takes the place of is not in the merge then, and an unknown list says nothing.
    expect(loraFileNotes(FILES, recipe([lora(E3)]), 0, null)).toEqual([])
  })

  it('turn Start off', () => {
    expect(block({ loraFiles: [] })).toContain('Choose 2 to 8 LoRA files. You have 0.')
    expect(block()).toBeNull()
    const full = recipe(Array.from({ length: MAX_LORAS }, () => style))
    expect(block({}, full)).toBe(LORA_SLOTS_FULL)
    expect(block({ axisKey: 'loraFile:0' }, full)).not.toBe(LORA_SLOTS_FULL)
  })

  it('let a merge that only adds LoRAs be made of the extra one alone', () => {
    const bake = recipe([], { mode: 'bake', b: '' })
    expect(recipeReadiness(bake)).toBe('Add at least one LoRA on the Merge page.')
    expect(recipeReadiness(bake, true)).toBeNull()
  })

  it('do not blame a LoRA whose place the files take', () => {
    const bad = { matched: 0, unmatched: 3, name: 'style.safetensors', error: null, warning: null }
    const check = { a: { name: 'a.safetensors' }, loras: [bad] } as never
    const problem = sweepLoraProblem(recipe([style]), check)
    expect(sweepLoraProblem(recipe([style]), check, 0)).toBeNull()
    expect(sweepLoraProblem(recipe([style]), check, 1)).toBe(problem)
  })
})

describe('the labels', () => {
  it('name the file of every column, and the strength without a file', () => {
    const job = gridJob()
    expect([0, 1, 2].map((c) => columnLabel(job, c))).toEqual(['cat-000010', 'cat-000020', 'cat'])
    expect(axisYLabelShort(job)).toBe('LoRA strength')
    expect(yRowLabel(job, 1)).toContain('LoRA strength 0.5')
    expect(cellTitle(job, { col: 1, row: 1 })).toMatch(/cat-000020.*LoRA strength 0\.5/)
    expect(candidateLabel(job, { col: 2, yi: 0 })).toMatch(/cat.*LoRA strength 0/)
    expect(referenceOptions(job).map((o) => o.label)).toEqual(expect.arrayContaining([expect.stringContaining('Model A'), 'Column 2: cat-000020']))
    expect(zoomOffReason([job], job, [{ col: 0, row: 0 }])).toBe(ZOOM_LORA_FILES)
  })

  it('give file names a PC can save', () => {
    const job = gridJob(request({ axis: across({ loraFiles: ['a\\x.safetensors', 'b\\x.safetensors', E3] }) }))
    for (const n of [gridImageName(job, 0), cellImageName(job, { col: 0, row: 1 })]) expect(n).toMatch(/^[^\\/:*?"<>|]+\.png$/)
    expect(cellImageName(job, { col: 0, row: 1 })).not.toBe(cellImageName(job, { col: 1, row: 1 }))
  })

  it('cut a long name in the saved grid image in its middle, so epochs stay apart', async () => {
    const { cutMiddle } = await import(/* @vite-ignore */ COMPOSE)
    const fits = (t: string): boolean => t.length <= 12
    expect(cutMiddle('cat', fits)).toBe('cat')
    expect(cutMiddle('my-very-long-lora-000010', fits)).toBe('my-ve…000010')
    expect(cutMiddle('my-very-long-lora-000020', fits)).toBe('my-ve…000020')
  })

  it('are what the score charts show', () => {
    const job = gridJob(request({ axisY: undefined, prompts: ['one'] }))
    expect(chartName(job, 0, 'ssim')).toBe('SSIM against the LoRA file, row 1')
    const entry = { reference: { kind: 'column', col: 0 }, ssim: [1, 0.9, 0.8], lpips: [0, 0.1, 0.2], lpipsAbsent: null, notes: [], createdAt: 1 } as const
    expect(seriesForRow(job, entry as never, cellIndexMap(job), 0, 'ssim').map((p) => [p.x, p.label, p.value])).toEqual([[0, 'cat-000010', 1], [1, 'cat-000020', 0.9], [2, 'cat', 0.8]])
  })

  it('are in the History summary, which search finds', () => {
    const entry = (req: GridRequest): HistoryEntry => ({ kind: 'grid', job: gridJob(req) }) as HistoryEntry
    const text = entrySummary(entry(request()))
    expect(text).toContain('LoRA file (3 files: cat-000010, cat-000020, cat) by LoRA strength')
    // The slot the files take is not named as a LoRA of the merge; the others are.
    expect(text).toContain('style')
    expect(text).not.toContain('+ cat-000010')
    expect(filterEntries([entry(request())], 'all', 'cat-000020')).toHaveLength(1)
    // A damaged one does not break the page.
    expect(() => entrySummary(entry(request({ axis: { kind: 'loraFile' } as GridAxis })))).not.toThrow()
  })
})

const GRID_STORE = '../src/renderer/src/stores/grid'
const MERGE_STORE = '../src/renderer/src/stores/merge'
const HISTORY_STORE = '../src/renderer/src/stores/history'
const APP_STORE = '../src/renderer/src/stores/app'
const ACTIONS = '../src/renderer/src/components/results/actions'
const UI = '../src/renderer/src/components/ui'

describe('with the stores', () => {
  const invokeMock = vi.fn()
  const toastInfo = vi.fn()
  const calls = (ch: string) => invokeMock.mock.calls.filter((c) => c[0] === ch)

  beforeEach(() => {
    vi.resetModules()
    invokeMock.mockReset()
    toastInfo.mockReset()
    vi.doMock('sonner', () => ({ toast: { error: vi.fn(), info: toastInfo, success: vi.fn() } }))
    ;(globalThis as unknown as { window: unknown }).window = { rulz: { invoke: invokeMock, on: () => () => undefined }, setTimeout, clearTimeout }
    invokeMock.mockImplementation(async (ch: string) => {
      if (ch === 'grid:start') return gridJob()
      if (ch === 'grid:loadTemplate') return template()
      if (ch === 'queue:add') return { rev: 1, running: false, entries: [] }
      throw new Error('no mock')
    })
  })
  const stores = async (merge = recipe([style])) => {
    const { useGrid } = await import(/* @vite-ignore */ GRID_STORE)
    const { useMerge } = await import(/* @vite-ignore */ MERGE_STORE)
    useMerge.setState({ recipe: merge } as never)
    useGrid.setState({ template: template(), prompts: ['one', 'two'], seed: 1, rowKind: 'prompts', grids: [] } as never)
    return { useGrid, useMerge }
  }
  const sent = async (useGrid: { getState: () => { start: () => Promise<void> } }): Promise<GridRequest> => {
    await useGrid.getState().start()
    return calls('grid:start').at(-1)?.[1] as GridRequest
  }

  it('sends the files as the server spells them, in an extra slot that the Merge page does not get', async () => {
    const { useGrid, useMerge } = await stores()
    useGrid.getState().setLoraFiles([...FILES, E1])
    expect(useGrid.getState().axisKey).toBe('loraFile:new')
    useGrid.getState().setLoraFileStrength(0.8)
    useGrid.getState().setAxisKeyY(LORA_FILE_STRENGTH_KEY)
    useGrid.setState({ valuesTextY: '0, 0.5' } as never)
    const req = await sent(useGrid)
    expect(req).toEqual(request({ recipe: { ...request().recipe, outputName: req.recipe.outputName } }))
    expect(useMerge.getState().recipe.loras).toEqual([style])
    await useGrid.getState().addToQueue()
    expect((calls('queue:add')[0][1] as { recipe: GridRequest }).recipe.axis).toEqual(across())
  })

  it('sends them in the place of a LoRA of the merge, which keeps its strengths', async () => {
    const { useGrid } = await stores()
    useGrid.getState().setAxisKey('loraFile:0')
    useGrid.getState().setLoraFiles([E1, E2])
    const req = await sent(useGrid)
    expect(req.axis).toEqual({ kind: 'loraFile', loraIndex: 0, values: [0, 1], loraFiles: [E1, E2] })
    expect(req.recipe.loras).toEqual([style])
  })

  it('keeps the files of each kind when the setting changes', async () => {
    const { useGrid } = await stores()
    useGrid.getState().setModelFiles(['m1', 'm2', 'm3'])
    useGrid.getState().setLoraFiles([E1, E2])
    // The list of the setting before is not touched, and choosing files switches to their setting.
    expect(useGrid.getState()).toMatchObject({ axisKey: 'loraFile:new', models: ['m1', 'm2', 'm3'], loraFiles: [E1, E2], valuesText: '0, 1' })
    useGrid.getState().setAxisKey('modelFile')
    expect(useGrid.getState()).toMatchObject({ valuesText: '0, 1, 2', loraFiles: [E1, E2] })
    useGrid.getState().setAxisKey('loraFile')
    expect(useGrid.getState().valuesText).toBe('0, 1')
  })

  it('asks the two-card check again when the files change', async () => {
    const { useGrid } = await stores()
    useGrid.getState().setLoraFiles([E1, E2])
    const key = twoGpuKeyOfForm(useGrid.getState(), recipe([style]))
    useGrid.getState().setLoraFiles([E1, E3])
    expect(twoGpuKeyOfForm(useGrid.getState(), recipe([style]))).not.toBe(key)
  })

  it('reopens from History with the merge as it was and the same form, and Re-run sends the same request', async () => {
    const { useGrid, useMerge } = await stores(recipe([], { a: 'other.safetensors' }))
    const { useHistory } = await import(/* @vite-ignore */ HISTORY_STORE)
    for (const req of [request(), request({ axisY: undefined }), request({ axis: across({ loraIndex: 0, extraSlot: undefined }), axisY: { kind: 'loraStrength', loraIndex: 0, values: [0.5, 1] } })]) {
      const clean = JSON.parse(JSON.stringify(req)) as GridRequest
      expect(await useHistory.getState().reopen({ kind: 'grid', job: gridJob(clean) } as HistoryEntry)).toBe(true)
      expect(useMerge.getState().recipe.loras).toEqual(req.axis.extraSlot ? [style] : clean.recipe.loras)
      expect(useMerge.getState().recipe.a).toBe('a.safetensors')
      expect(useGrid.getState()).toMatchObject({ loraFiles: FILES, axisKey: req.axis.extraSlot ? 'loraFile:new' : 'loraFile:0', axisYKey: req.axisY ? LORA_FILE_STRENGTH_KEY : 'none' })
      const again = await sent(useGrid)
      expect({ ...again, recipe: { ...again.recipe, outputName: '' } }).toEqual({ ...clean, recipe: { ...clean.recipe, outputName: '' } })
    }
    expect(toastInfo).toHaveBeenCalled()
    expect(formFromRequest(request())).toMatchObject({ loraFileStrength: 0.8 })
  })

  it('Save this mix adds the picked file with the picked strength, once', async () => {
    const { useMerge } = await stores()
    const { saveMix } = await import(/* @vite-ignore */ ACTIONS)
    saveMix(gridJob(), { col: 1, row: 1 })
    expect(useMerge.getState().recipe.loras).toEqual([style, lora(E2, 0.5, 0.5)])
    saveMix(gridJob(), { col: 2, row: 1 })
    expect(useMerge.getState().recipe.loras).toEqual([style, lora(E3, 0.5, 0.5)])
  })

  describe('drawn', () => {
    // A server render reads zustand's INITIAL state, so the state a test wants is put there as well as in the store.
    const seed = (store: { setState: (p: never) => void; getInitialState: () => object }, patch: Record<string, unknown>): void => {
      Object.assign(store.getInitialState(), patch)
      store.setState(patch as never)
    }
    const editor = async (grid: Record<string, unknown>, app: Record<string, unknown> = {}, merge = recipe([style]), name = 'LoraFilesEditor', file = name): Promise<string> => {
      const { useGrid } = await import(/* @vite-ignore */ GRID_STORE)
      const { useMerge } = await import(/* @vite-ignore */ MERGE_STORE)
      const { useApp } = await import(/* @vite-ignore */ APP_STORE)
      seed(useMerge, { recipe: merge })
      seed(useGrid, { template: template(), axisKey: 'loraFile:new', axisYKey: 'none', loraFiles: [E1, E2], loraFileStrength: 0.8, ...grid })
      seed(useApp, { status: { reachable: true }, capabilities: { loras: FILES }, ...app })
      const { createElement } = await import('react')
      const { renderToStaticMarkup } = await import('react-dom/server')
      const mod = await import(/* @vite-ignore */ `../src/renderer/src/components/grid/${file}`)
      const ui = await import(/* @vite-ignore */ UI)
      return renderToStaticMarkup(createElement(ui.TooltipProvider, null, createElement(mod[name])))
    }

    it('lists the columns and the files left to pick', async () => {
      const out = await editor({})
      expect(out).toContain('An extra LoRA, only for this sweep')
      expect(out).toContain('In place of style (LoRA 1)')
      expect(out).toContain('aria-label="Strength of the LoRA files"')
      expect(out).toContain('2 of 8 files. Click a file to add it as the next column.')
      expect(out.match(new RegExp(`Remove ${E1.replace('\\', '\\\\')}`))).not.toBeNull()
      // Chosen files are not offered again.
      expect(/aria-label="LoRA files of the server">(.*?)<\/ul>/.exec(out)?.[1].match(/<button/g)).toHaveLength(1)
    })

    it('says when the server has more files than the list shows', async () => {
      const many = await editor({}, { capabilities: { loras: [...FILES, ...Array.from({ length: 300 }, (_, i) => `f${i}`)] } })
      expect(many).toContain('The first 200 of 301 files are shown. Search to find the others.')
    })

    it('says why something is off', async () => {
      const full = await editor({ loraFiles: Array.from({ length: 8 }, (_, i) => `f${i}`) })
      expect(full).toMatch(/disabled="" title="The list is full\."/)
      const off = await editor({ loraFiles: [E1] }, { status: null, capabilities: null })
      expect(off).toContain('Connect to ComfyUI on the Server page first.')
      expect(off).toContain('Connect to ComfyUI on the Server page to see its LoRA files.')
      expect(off).toContain('Choose 2 to 8 LoRA files. You have 1.')
      expect(await editor({}, {}, recipe(Array.from({ length: MAX_LORAS }, () => style)))).toContain(LORA_SLOTS_FULL)
    })

    it('says which strength is used', async () => {
      expect(await editor({ axisYKey: LORA_FILE_STRENGTH_KEY })).toContain('The second setting sets the strength.')
      expect(await editor({ axisKey: 'loraFile:0' })).toContain('They keep its strength on the Merge page: 0.4.')
      expect(await editor({ axisKey: 'loraFile:0', axisYKey: LORA_FILE_STRENGTH_KEY }, {}, recipe([style], { kind: 'checkpoint' }))).toContain('The text encoder strength stays 0.3, also at 0.')
    })

    it('says on the merge card that the Merge page does not change', async () => {
      expect(await editor({}, {}, recipe([style]), 'MergeCard', 'SetupCards')).toContain('one more LoRA is added after these')
      expect(await editor({ axisKey: 'loraFile:0' }, {}, recipe([style]), 'MergeCard', 'SetupCards')).toContain('takes the place of LoRA 1')
      expect(await editor({}, {}, recipe([style]), 'SecondSettingCard', 'SetupCards')).toContain('Strength of the LoRA files')
      expect(await editor({}, {}, recipe([style]), 'ValuesCard', 'SetupCards')).toContain('Where the files go')
    })
  })
})
