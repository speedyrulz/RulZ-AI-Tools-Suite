import { beforeEach, describe, expect, it, vi } from 'vitest'
import {
  addModel,
  addSeed,
  axisPickerOptions,
  buildGridRequest,
  columnValueUnavailable,
  filterModels,
  modelsError,
  moveModel,
  removeModel,
  formFromRequest,
  gridDims,
  randomSeeds,
  removeSeed,
  rowCountOf,
  rowsError,
  seedText,
  seedsError,
  setSeedAt,
  axisKeyOf,
  axisOptions,
  cellCount,
  cellCountText,
  clampSteps,
  cellListText,
  doneCellsMissing,
  dropGridImages,
  generateValues,
  gridBlockReason,
  imageKey,
  layoutGrid,
  mergeGridList,
  missingImages,
  parseValues,
  pickShownGrid,
  promptHeader,
  promptsError,
  pruneImages,
  recipeLines,
  recipeReadiness,
  removeGrid,
  resolveAxisOption,
  templateFit,
  upsertGrid,
  validSeed,
  valuesError,
  type GridBlockState
} from '../src/renderer/src/lib/grid'
import {
  EMPTY_Y_FORM,
  NO_AXIS_KEY,
  activeBlockInputs,
  axesLabelShort,
  axisPickerOptionsY,
  axisYLabelShort,
  blockGroups,
  blockKeysProblem,
  blockRange,
  blockShortName,
  buildBlockState,
  cellPlaceText,
  cellsToFetch,
  clampPage,
  dropStaleBlockKeys,
  durationText,
  estimateSweep,
  estimateText,
  formatDate,
  gridDimsText,
  gridImageName,
  medianCellSeconds,
  pageCells,
  pageRowSpan,
  resolveAxisOptionY,
  setBlockKeys,
  staleBlockKeys,
  sweepSummaryText,
  toggleBlockKey,
  valuesPatchForAxis,
  valuesPatchForRange,
  valuesPatchForText
} from '../src/renderer/src/lib/grid'
import { axisLabel, gridRowCount, gridRowLabel, recipeForValue, type GridJob, type GridRequest, type GridTemplateInfo } from '../src/shared/grid'
import { DEFAULT_RECIPE, type MergeRecipe } from '../src/shared/merge'

const recipe = (over: Partial<MergeRecipe> = {}): MergeRecipe => ({ ...DEFAULT_RECIPE, a: 'a.safetensors', b: 'b.safetensors', ...over })
const lora = (name: string, strength = 1) => ({ name, strength, clipStrength: strength })
const template = (over: Partial<GridTemplateInfo> = {}): GridTemplateInfo => ({
  path: 'C:\\w\\flow.json',
  name: 'flow.json',
  error: null,
  warnings: [],
  modelLoader: { id: '1', classType: 'UNETLoader' },
  promptInput: { id: '2', input: 'text', classType: 'CLIPTextEncode' },
  seedInputs: [],
  imageOutputs: ['9'],
  defaultPrompt: null,
  ...over
})
const job = (id: string, status: GridJob['status'], createdAt = 1, over: Partial<GridJob> = {}): GridJob => ({
  id,
  request: { recipe: recipe(), axis: { kind: 'ratio', loraIndex: null, values: [0, 1] }, prompts: ['p'], seed: 1, templatePath: 'x' },
  templateName: 'flow.json',
  status,
  serverUrl: 'http://127.0.0.1:8188',
  own: true,
  createdAt,
  finishedAt: null,
  cells: [
    { col: 0, row: 0, status: 'done', file: 'c0_r0.png', error: null, seconds: 1 },
    { col: 1, row: 0, status: 'pending', file: null, error: null, seconds: null }
  ],
  progress: null,
  error: null,
  ...over
})

describe('axis options', () => {
  it('offers ratio for weighted and blocks, multiplier for addDifference', () => {
    expect(axisOptions(recipe({ mode: 'weighted' })).map((o) => o.key)).toEqual(['ratio'])
    expect(axisOptions(recipe({ mode: 'blocks' })).map((o) => o.key)).toEqual(['ratio'])
    expect(axisOptions(recipe({ mode: 'addDifference' })).map((o) => o.key)).toEqual(['multiplier'])
  })
  it('adds one option per named LoRA and none for bake without LoRAs', () => {
    const r = recipe({ mode: 'weighted', loras: [lora('x/my_lora.safetensors'), lora('')] })
    const opts = axisOptions(r)
    expect(opts.map((o) => o.key)).toEqual(['ratio', 'lora:0'])
    expect(opts[1].label).toBe('Strength of my_lora')
    expect(axisOptions(recipe({ mode: 'bake' }))).toEqual([])
    expect(axisOptions(recipe({ mode: 'bake', loras: [lora('l.safetensors')] })).map((o) => o.key)).toEqual(['lora:0'])
  })
  it('falls back to the first option when the key is gone', () => {
    expect(resolveAxisOption(recipe({ mode: 'weighted' }), 'multiplier')?.key).toBe('ratio')
    expect(resolveAxisOption(recipe({ mode: 'bake' }), 'ratio')).toBeNull()
  })
  it('keys an axis', () => {
    expect(axisKeyOf({ kind: 'loraStrength', loraIndex: 2 })).toBe('lora:2')
    expect(axisKeyOf({ kind: 'ratio', loraIndex: null })).toBe('ratio')
  })
})

describe('values', () => {
  it('generates evenly spaced values rounded to 4 decimals', () => {
    expect(generateValues(0, 1, 5)).toEqual([0, 0.25, 0.5, 0.75, 1])
    expect(generateValues(0, 1, 4)).toEqual([0, 0.3333, 0.6667, 1])
    expect(generateValues(1, 0, 2)).toEqual([1, 0])
  })
  it('clamps steps to 2..8', () => {
    expect(clampSteps(1)).toBe(2)
    expect(clampSteps(20)).toBe(8)
    expect(clampSteps(Number.NaN)).toBe(2)
    expect(generateValues(0, 1, 99)).toHaveLength(8)
  })
  it('parses comma, space and semicolon lists and rounds', () => {
    expect(parseValues('0, 0.25;0.123456 1').values).toEqual([0, 0.25, 0.1235, 1])
    expect(parseValues('0,5').values).toEqual([0, 5])
    expect(parseValues('0, abc').error).toMatch(/not a number/)
  })
  it('validates count and range per axis kind', () => {
    expect(valuesError('ratio', '0, 0.5, 1')).toBeNull()
    expect(valuesError('ratio', '0.5')).toMatch(/2 to 8/)
    expect(valuesError('ratio', '0,1,2,3,4,5,6,7,8')).toMatch(/2 to 8/)
    expect(valuesError('ratio', '0, 1.5')).toMatch(/outside 0 to 1/)
    expect(valuesError('multiplier', '0, 2')).toBeNull()
    expect(valuesError('multiplier', '0, 2.5')).toMatch(/outside 0 to 2/)
    expect(valuesError('loraStrength', '-10, 10')).toBeNull()
    expect(valuesError('loraStrength', '-11, 1')).toMatch(/outside -10 to 10/)
    expect(valuesError('ratio', '0, x')).toMatch(/not a number/)
  })
})

describe('prompts and seed', () => {
  it('needs 1 to 4 non-empty prompts', () => {
    expect(promptsError([''])).toMatch(/at least one/)
    expect(promptsError(['  ', 'a'])).toBeNull()
    expect(promptsError(['a', 'b', 'c', 'd', 'e'])).toMatch(/at most 4/)
    expect(promptsError(['x'.repeat(2001)])).toMatch(/longer/)
  })
  it('checks the seed', () => {
    expect(validSeed(0)).toBe(true)
    expect(validSeed(2 ** 53 - 1)).toBe(true)
    expect(validSeed(2 ** 53)).toBe(false)
    expect(validSeed(-1)).toBe(false)
    expect(validSeed(1.5)).toBe(false)
  })
  it('counts cells and shortens headers', () => {
    expect(cellCount(5, 2)).toBe(10)
    expect(cellCountText(10)).toBe('10 images')
    expect(cellCountText(1)).toBe('1 image')
    expect(promptHeader('a  b\n c')).toBe('a b c')
    expect(promptHeader('x'.repeat(80)).length).toBe(60)
  })
})

describe('template fit and recipe', () => {
  it('matches loader class and kind', () => {
    expect(templateFit(template(), recipe({ kind: 'diffusion' }))).toBeNull()
    expect(templateFit(template(), recipe({ kind: 'checkpoint' }))).toMatch(/UNETLoader/)
    const ck = template({ modelLoader: { id: '1', classType: 'CheckpointLoaderSimple' } })
    expect(templateFit(ck, recipe({ kind: 'checkpoint' }))).toBeNull()
    expect(templateFit(ck, recipe({ kind: 'diffusion' }))).toMatch(/CheckpointLoaderSimple/)
    expect(templateFit(null, recipe())).toBeNull()
  })
  it('reports what is missing in the recipe', () => {
    expect(recipeReadiness(recipe({ a: '' }))).toMatch(/A and B/)
    expect(recipeReadiness(recipe({ mode: 'addDifference' }))).toMatch(/C/)
    expect(recipeReadiness(recipe({ mode: 'bake', b: '' }))).toMatch(/LoRA/)
    expect(recipeReadiness(recipe({ loras: [lora('')] }))).toMatch(/every row/)
    expect(recipeReadiness(recipe())).toBeNull()
  })
  it('summarises the recipe', () => {
    const lines = recipeLines(recipe({ loras: [lora('f/l.safetensors', 0.8)] }))
    expect(lines.find((l) => l.label === 'A')?.value).toBe('a.safetensors')
    expect(lines.find((l) => l.label === 'Ratio')?.value).toBe('0.5')
    expect(lines.find((l) => l.label === 'LoRAs')?.value).toContain('0.8')
  })
})

describe('start gating', () => {
  const ok = (over: Partial<GridBlockState> = {}): GridBlockState => ({
    connected: true,
    template: template(),
    recipe: recipe(),
    axis: resolveAxisOption(recipe(), 'ratio'),
    valuesText: '0, 0.5, 1',
    prompts: ['a cat'],
    seed: 5,
    grids: [],
    starting: false,
    ...over
  })
  it('can start when everything is valid', () => expect(gridBlockReason(ok())).toBeNull())
  it('blocks, with a reason, in order', () => {
    expect(gridBlockReason(ok({ grids: [job('g', 'running')] }))).toMatch(/still running/)
    expect(gridBlockReason(ok({ connected: false }))).toMatch(/Connect/)
    expect(gridBlockReason(ok({ template: null }))).toMatch(/Choose a workflow/)
    expect(gridBlockReason(ok({ template: template({ error: 'bad' }) }))).toMatch(/Fix the workflow/)
    expect(gridBlockReason(ok({ recipe: recipe({ b: '' }) }))).toMatch(/A and B/)
    expect(gridBlockReason(ok({ recipe: recipe({ kind: 'checkpoint' }) }))).toMatch(/does not fit/)
    expect(gridBlockReason(ok({ axis: null }))).toMatch(/nothing to vary/)
    expect(gridBlockReason(ok({ valuesText: '0' }))).toMatch(/2 to 8/)
    expect(gridBlockReason(ok({ prompts: [' '] }))).toMatch(/prompt/)
    expect(gridBlockReason(ok({ seed: -2 }))).toMatch(/seed/)
    expect(gridBlockReason(ok({ starting: true }))).toBe('Starting.')
  })
  it('does not block on finished grids', () => {
    expect(gridBlockReason(ok({ grids: [job('g', 'done'), job('h', 'error')] }))).toBeNull()
  })
})

describe('grid list merging', () => {
  it('adds newest first and replaces by id', () => {
    let g = upsertGrid([], job('a', 'running', 1))
    g = upsertGrid(g, job('b', 'running', 2))
    expect(g.map((x) => x.id)).toEqual(['b', 'a'])
    g = upsertGrid(g, job('a', 'done', 1))
    expect(g.find((x) => x.id === 'a')?.status).toBe('done')
  })
  it('never replaces a finished grid with a running one', () => {
    const g = upsertGrid([job('a', 'done', 1)], job('a', 'running', 1))
    expect(g[0].status).toBe('done')
  })
  it('merges a listing without losing newer events', () => {
    const cur = [job('a', 'done', 1)]
    const merged = mergeGridList(cur, [job('a', 'running', 1), job('c', 'done', 0)])
    expect(merged.map((x) => `${x.id}:${x.status}`)).toEqual(['a:done', 'c:done'])
  })
  it('removes and picks the shown grid', () => {
    const g = [job('b', 'done', 2), job('a', 'running', 1)]
    expect(removeGrid(g, 'b').map((x) => x.id)).toEqual(['a'])
    expect(pickShownGrid(g, 'b')?.id).toBe('b')
    expect(pickShownGrid(g, 'zzz')?.id).toBe('a')
    expect(pickShownGrid([job('x', 'done')], null)?.id).toBe('x')
    expect(pickShownGrid([], null)).toBeNull()
  })
})

describe('image cache', () => {
  it('finds files still to fetch', () => {
    const j = job('g1', 'running')
    expect(missingImages(j, {})).toEqual(['c0_r0.png'])
    expect(missingImages(j, { [imageKey('g1', 'c0_r0.png')]: 'data:' })).toEqual([])
  })
  it('drops images of grids that are gone', () => {
    const imgs = { 'g1/a.png': 'x', 'g2/b.png': 'y' }
    expect(pruneImages(imgs, [job('g1', 'done')])).toEqual({ 'g1/a.png': 'x' })
    expect(dropGridImages(imgs, 'g1')).toEqual({ 'g2/b.png': 'y' })
  })
})

describe('save preparation', () => {
  it('lists done cells missing from the cache', () => {
    const j = job('g1', 'running', 1, {
      cells: [
        { col: 1, row: 1, status: 'done', file: 'c1_r1.png', error: null, seconds: 1 },
        { col: 0, row: 0, status: 'done', file: 'c0_r0.png', error: null, seconds: 1 },
        { col: 1, row: 0, status: 'running', file: null, error: null, seconds: null }
      ]
    })
    expect(doneCellsMissing(j, {}).map((m) => m.file)).toEqual(['c0_r0.png', 'c1_r1.png'])
    expect(doneCellsMissing(j, { [imageKey('g1', 'c0_r0.png')]: 'data:' }).map((m) => m.file)).toEqual(['c1_r1.png'])
    expect(
      cellListText([
        { col: 1, row: 0 },
        { col: 2, row: 1 }
      ])
    ).toBe('column 2, row 1; column 3, row 2')
  })
})

describe('layout of the saved picture', () => {
  it('keeps natural size when it fits and never exceeds 4096 wide', () => {
    const small = layoutGrid(2, 1, 512, 768)
    expect(small.cellW).toBe(512)
    expect(small.cellH).toBe(768)
    const wide = layoutGrid(8, 4, 1024, 1024)
    expect(wide.width).toBeLessThanOrEqual(4096)
    expect(wide.cellW).toBeLessThan(1024)
    expect(wide.cellH).toBe(wide.cellW)
    expect(wide.height).toBeGreaterThan(wide.cellH * 4)
  })
})

describe('seed rows', () => {
  const ok = (over: Partial<GridBlockState> = {}): GridBlockState => ({
    connected: true,
    template: template(),
    recipe: recipe(),
    axis: resolveAxisOption(recipe(), 'ratio'),
    valuesText: '0, 0.5, 1',
    rowKind: 'seeds',
    prompts: ['a cat'],
    seed: -5,
    seeds: [1, 2],
    grids: [],
    starting: false,
    ...over
  })
  it('checks the seed list', () => {
    expect(seedsError([1, 2])).toBeNull()
    expect(seedsError([])).toMatch(/at least one/)
    expect(seedsError([1, 2, 3, 4, 5])).toMatch(/at most 4/)
    expect(seedsError([1, 1])).toMatch(/different/)
    expect(seedsError([1, -1])).toMatch(/whole number/)
    expect(seedsError([1.5])).toMatch(/whole number/)
  })
  it('needs one prompt and valid seeds; ignores the single seed', () => {
    expect(gridBlockReason(ok())).toBeNull()
    expect(gridBlockReason(ok({ prompts: [' ', 'x'] }))).toMatch(/prompt/)
    expect(gridBlockReason(ok({ seeds: [3, 3] }))).toMatch(/different/)
    expect(rowsError('seeds', ['p', 'q'], [1])).toBeNull()
    expect(rowCountOf('seeds', ['p'], [1, 2, 3])).toBe(3)
    expect(rowCountOf('prompts', ['p', ' ', 'q'], [1, 2, 3])).toBe(2)
  })
  it('adds, removes and sets seeds', () => {
    let n = 0
    const rand = () => ((n++ % 6) + 1) / 7 // 6 values, cycling: repeats happen, so distinctness is exercised
    const added = addSeed([0], rand)
    expect(added).toHaveLength(2)
    expect(new Set(added).size).toBe(2)
    expect(addSeed([1, 2, 3, 4])).toEqual([1, 2, 3, 4])
    expect(removeSeed([1, 2], 0)).toEqual([2])
    expect(removeSeed([1], 0)).toEqual([1])
    expect(setSeedAt([1, 2], 1, 9)).toEqual([1, 9])
    const r = randomSeeds(4, rand, [0])
    expect(new Set([...r, 0]).size).toBe(5)
  })
  it('builds the request for each row kind', () => {
    const base = { recipe: recipe(), axis: resolveAxisOption(recipe(), 'ratio')!, valuesText: '0, 1', prompts: [' cat ', 'dog'], seed: 7, seeds: [4, 5], templatePath: 'T' }
    const s = buildGridRequest({ ...base, rowKind: 'seeds' })
    expect(s.rowKind).toBe('seeds')
    expect(s.prompts).toEqual(['cat'])
    expect(s.seeds).toEqual([4, 5])
    expect(s.seed).toBe(4)
    expect(gridRowCount(s)).toBe(2)
    expect(gridRowLabel(s, 1)).toBe('Seed 5')
    const p = buildGridRequest({ ...base, rowKind: 'prompts' })
    expect(p.prompts).toEqual(['cat', 'dog'])
    expect(p.seed).toBe(7)
    expect(p.seeds).toBeUndefined()
    expect(p.axis.values).toEqual([0, 1])
  })
  it('reads old grids as prompt rows and counts dimensions', () => {
    const old = job('g', 'done', 1)
    expect(old.request.rowKind).toBeUndefined()
    expect(gridDims(old)).toEqual({ cols: 2, rows: 1 })
    expect(seedText(old.request)).toBe('seed 1')
    const sj = job('s', 'done', 1, { request: { ...old.request, rowKind: 'seeds', seeds: [3, 8], prompts: ['x'] } })
    expect(gridDims(sj)).toEqual({ cols: 2, rows: 2 })
    expect(seedText(sj.request)).toBe('seeds 3, 8')
  })
  it('refills the form from a request', () => {
    const old = job('g', 'done', 1)
    const f = formFromRequest(old.request)
    expect(f).toMatchObject({ axisKey: 'ratio', from: 0, to: 1, steps: 2, valuesText: '0, 1', rowKind: 'prompts', prompts: ['p'], seeds: null, seed: 1 })
    const s = formFromRequest({ ...old.request, rowKind: 'seeds', seeds: [3, 8], seed: 3, axis: { kind: 'loraStrength', loraIndex: 1, values: [0.2, 0.5, 0.9] } })
    expect(s).toMatchObject({ axisKey: 'lora:1', from: 0.2, to: 0.9, steps: 3, rowKind: 'seeds', seeds: [3, 8], seed: 3 })
  })
})

describe('labels', () => {
  it('labels columns and builds the recipe of a column', () => {
    const r = recipe({ loras: [lora('f/my.safetensors', 0.5)] })
    const axis = { kind: 'loraStrength' as const, loraIndex: 0, values: [0, 1] }
    expect(axisLabel(axis, r, 0.8)).toBe('my strength 0.8')
    expect(recipeForValue(r, axis, 0.8).loras[0].strength).toBe(0.8)
    expect(recipeForValue(r, { kind: 'ratio', loraIndex: null, values: [] }, 0.25).ratio).toBe(0.25)
    expect(recipeForValue(r, { kind: 'multiplier', loraIndex: null, values: [] }, 1.5).multiplier).toBe(1.5)
  })
})

describe('model file sweeps (form helpers)', () => {
  const tpl = (classType: string) =>
    ({ path: 'T', name: 'T', error: null, warnings: [], modelLoader: { id: '1', classType }, promptInput: null, seedInputs: [], imageOutputs: [], defaultPrompt: null }) as GridTemplateInfo
  const mfState = (over: Record<string, unknown> = {}) =>
    ({
      connected: true,
      template: tpl('UNETLoader'),
      recipe: recipe({ a: '', b: '' }),
      axis: resolveAxisOption(recipe(), 'modelFile'),
      valuesText: '0, 1',
      models: ['a.safetensors', 'b.safetensors'],
      prompts: ['x'],
      seed: 1,
      grids: [],
      starting: false,
      ...over
    }) as Parameters<typeof gridBlockReason>[0]

  it('offers Model file in the picker but not in the merge settings', () => {
    expect(axisPickerOptions(recipe({ mode: 'weighted' })).map((o) => o.key)).toEqual(['ratio', 'loraFile', 'modelFile'])
    expect(axisPickerOptions(recipe({ mode: 'bake' })).map((o) => o.key)).toEqual(['loraFile', 'modelFile'])
    expect(resolveAxisOption(recipe({ mode: 'bake' }), 'modelFile')?.axis.kind).toBe('modelFile')
    expect(resolveAxisOption(recipe({ mode: 'bake' }), 'ratio')).toBeNull()
  })

  it('builds the request with models and 0..n-1 values, and reads it back', () => {
    const opt = resolveAxisOption(recipe(), 'modelFile')!
    const r = buildGridRequest({
      recipe: recipe(),
      axis: opt,
      valuesText: 'ignored',
      models: ['a.safetensors', 'q/b.safetensors', 'q/c.safetensors'],
      rowKind: 'prompts',
      prompts: ['cat'],
      seeds: [1, 2],
      seed: 7,
      templatePath: 'T'
    })
    expect(r.axis).toEqual({ kind: 'modelFile', loraIndex: null, values: [0, 1, 2], models: ['a.safetensors', 'q/b.safetensors', 'q/c.safetensors'] })
    const f = formFromRequest(r)
    expect(f.axisKey).toBe('modelFile')
    expect(f.models).toEqual(r.axis.models)
    expect(f.steps).toBe(3)
    expect(formFromRequest({ ...r, axis: { kind: 'ratio', loraIndex: null, values: [0, 1] } }).models).toBeNull()
  })

  it('edits the file list', () => {
    expect(addModel(['a'], 'b')).toEqual(['a', 'b'])
    expect(addModel(['a'], 'a')).toEqual(['a'])
    expect(addModel(Array.from({ length: 8 }, (_, i) => `f${i}`), 'x')).toHaveLength(8)
    expect(removeModel(['a', 'b'], 0)).toEqual(['b'])
    expect(moveModel(['a', 'b', 'c'], 0, 1)).toEqual(['b', 'a', 'c'])
    expect(moveModel(['a', 'b', 'c'], 0, -1)).toEqual(['a', 'b', 'c'])
    expect(filterModels(['q/Flux_int8.safetensors', 'flux.safetensors', 'z.safetensors'], 'FLUX int8')).toEqual(['q/Flux_int8.safetensors'])
    expect(modelsError(['a'])).toMatch(/2 to 8/)
    expect(modelsError(['a', 'a'])).toMatch(/different/)
    expect(modelsError(['a', 'b'])).toBeNull()
  })

  it('gates Start without needing a merge, but needs a UNETLoader template and 2 to 8 files', () => {
    expect(gridBlockReason(mfState())).toBeNull()
    expect(gridBlockReason(mfState({ models: ['a.safetensors'] }))).toMatch(/2 to 8/)
    expect(gridBlockReason(mfState({ template: tpl('CheckpointLoaderSimple') }))).toMatch(/Load Diffusion Model/)
    expect(templateFit(tpl('CheckpointLoaderSimple'), recipe(), 'modelFile')).toMatch(/CheckpointLoaderSimple/)
    expect(templateFit(tpl('UNETLoader'), recipe({ kind: 'checkpoint' }), 'modelFile')).toBeNull()
  })

  it('says a column value cannot go back to the Merge page for model file grids', () => {
    const r = { request: { axis: { kind: 'modelFile', loraIndex: null, values: [0, 1], models: ['a', 'b'] } } } as GridJob
    expect(columnValueUnavailable(r)).toMatch(/model files/)
    expect(columnValueUnavailable({ request: { axis: { kind: 'ratio', loraIndex: null, values: [0, 1] } } } as GridJob)).toBeNull()
  })
})

// ---- two settings (X across, Y down) and per-block sweeps ----

const blocksRecipe = (over: Partial<MergeRecipe> = {}): MergeRecipe => recipe({ mode: 'blocks', blockNode: 'ModelMergeFlux1', ...over })
const ACTIVE = ['double_blocks.0.', 'double_blocks.1.', 'double_blocks.2.', 'single_blocks.0.']
const opt = (r: MergeRecipe, key: string) => resolveAxisOption(r, key)!
const twoState = (over: Partial<GridBlockState> = {}): GridBlockState => ({
  connected: true,
  template: template(),
  recipe: recipe({ loras: [lora('x/my_lora.safetensors')] }),
  axis: opt(recipe(), 'ratio'),
  valuesText: '0, 0.5, 1',
  axisY: opt(recipe({ loras: [lora('x/my_lora.safetensors')] }), 'lora:0'),
  valuesTextY: '0, 1',
  prompts: ['a cat'],
  seed: 5,
  grids: [],
  starting: false,
  ...over
})
const twoRequest = (over: Partial<GridRequest> = {}): GridRequest => ({
  recipe: recipe({ loras: [lora('x/my_lora.safetensors')] }),
  axis: { kind: 'ratio', loraIndex: null, values: [0, 0.5, 1] },
  axisY: { kind: 'loraStrength', loraIndex: 0, values: [0.2, 0.8] },
  rowKind: 'prompts',
  prompts: ['cat', 'dog'],
  seed: 3,
  templatePath: 'T',
  ...over
})
const sweepJob = (id: string, createdAt: number, seconds: Array<number | null>, status: GridJob['status'] = 'done'): GridJob =>
  job(id, status, createdAt, {
    cells: seconds.map((s, i) => ({ col: i, row: 0, status: s === null ? 'error' : 'done', file: s === null ? null : `c${i}.png`, error: null, seconds: s }))
  })

describe('the Block ratio setting', () => {
  it('is offered only in mode blocks with a block node chosen', () => {
    expect(axisOptions(blocksRecipe()).map((o) => o.key)).toEqual(['ratio', 'blockRatio'])
    expect(axisOptions(recipe({ mode: 'blocks' })).map((o) => o.key)).toEqual(['ratio'])
    expect(axisOptions(recipe({ mode: 'weighted', blockNode: 'ModelMergeFlux1' })).map((o) => o.key)).toEqual(['ratio'])
    expect(axisKeyOf({ kind: 'blockRatio', loraIndex: null })).toBe('blockRatio')
    expect(valuesError('blockRatio', '0, 1.5')).toMatch(/outside 0 to 1/)
  })
  it('reads the blocks this model has from the Merge page check', () => {
    const check = { blockNodes: [{ node: 'ModelMergeFlux1', inputs: [...ACTIVE, 'extra.'], match: 1, activeInputs: ACTIVE }] }
    expect(activeBlockInputs(check, blocksRecipe())).toEqual(ACTIVE)
    expect(activeBlockInputs(check, blocksRecipe({ blockNode: 'Other' }))).toBeNull()
    expect(activeBlockInputs(null, blocksRecipe())).toBeNull()
    expect(activeBlockInputs(check, recipe())).toBeNull()
  })
  it('picks blocks: a whole group, a range, single blocks, never ones the other setting has', () => {
    const groups = blockGroups(ACTIVE)
    expect(groups.map((g) => g.name)).toEqual(['double_blocks', 'other'])
    const dbl = groups[0].inputs
    expect(blockShortName('double_blocks.2.', 'double_blocks')).toBe('2')
    expect(setBlockKeys([], dbl, true, ACTIVE)).toEqual(dbl)
    expect(setBlockKeys(dbl, dbl, false, ACTIVE)).toEqual([])
    expect(blockRange(dbl, 2, 1)).toEqual(['double_blocks.1.', 'double_blocks.2.'])
    expect(blockRange(dbl, 0, 99)).toEqual(dbl)
    expect(setBlockKeys([], dbl, true, ACTIVE, ['double_blocks.1.'])).toEqual(['double_blocks.0.', 'double_blocks.2.'])
    expect(toggleBlockKey(['double_blocks.2.'], 'double_blocks.0.', ACTIVE)).toEqual(['double_blocks.0.', 'double_blocks.2.'])
    expect(toggleBlockKey(['double_blocks.0.'], 'double_blocks.0.', ACTIVE)).toEqual([])
  })
  it('reports chosen blocks the model does not have, and never drops them silently', () => {
    expect(staleBlockKeys(['double_blocks.0.', 'gone.'], ACTIVE)).toEqual(['gone.'])
    expect(dropStaleBlockKeys(['double_blocks.0.', 'gone.'], ACTIVE)).toEqual(['double_blocks.0.'])
    expect(blockKeysProblem(['gone.'], ACTIVE)).toMatch(/not in this model/)
    expect(blockKeysProblem([], ACTIVE)).toMatch(/Choose the blocks/)
    expect(blockKeysProblem(['double_blocks.0.'], null)).toMatch(/not known yet/)
    expect(blockKeysProblem(['double_blocks.0.'], ACTIVE)).toBeNull()
  })
  it('gates Start on its blocks', () => {
    const r = blocksRecipe()
    const base = (over: Partial<GridBlockState> = {}): GridBlockState => ({
      connected: true,
      template: template(),
      recipe: r,
      axis: opt(r, 'blockRatio'),
      valuesText: '0, 1',
      blockKeys: ['double_blocks.0.'],
      activeInputs: ACTIVE,
      prompts: ['p'],
      seed: 1,
      grids: [],
      starting: false,
      ...over
    })
    expect(gridBlockReason(base())).toBeNull()
    expect(gridBlockReason(base({ activeInputs: null }))).toMatch(/not known yet/)
    expect(gridBlockReason(base({ blockKeys: [] }))).toMatch(/Choose the blocks/)
    expect(gridBlockReason(base({ blockKeys: ['double_blocks.0.', 'gone.'] }))).toMatch(/not in this model/)
  })
  it('sends the blocks in the request, and only for Block ratio', () => {
    const r = blocksRecipe()
    const req = buildGridRequest({ recipe: r, axis: opt(r, 'blockRatio'), valuesText: '0, 1', blockKeys: ['double_blocks.0.'], rowKind: 'prompts', prompts: ['p'], seeds: [1], seed: 1, templatePath: 'T' })
    expect(req.axis).toEqual({ kind: 'blockRatio', loraIndex: null, values: [0, 1], blockKeys: ['double_blocks.0.'] })
    const plain = buildGridRequest({ recipe: r, axis: opt(r, 'ratio'), valuesText: '0, 1', blockKeys: ['double_blocks.0.'], rowKind: 'prompts', prompts: ['p'], seeds: [1], seed: 1, templatePath: 'T' })
    expect('blockKeys' in plain.axis).toBe(false)
    expect(formFromRequest(req).blockKeys).toEqual(['double_blocks.0.'])
    expect(formFromRequest(plain).blockKeys).toBeNull()
  })
})

describe('the second setting (down)', () => {
  const lr = recipe({ loras: [lora('x/my_lora.safetensors')] })
  it('offers the merge settings, not Model file, and has no fallback', () => {
    expect(axisPickerOptionsY(lr).map((o) => o.key)).toEqual(['ratio', 'lora:0'])
    expect(resolveAxisOptionY(lr, 'lora:0', 'ratio')?.key).toBe('lora:0')
    expect(resolveAxisOptionY(lr, NO_AXIS_KEY, 'ratio')).toBeNull()
    expect(resolveAxisOptionY(lr, '', 'ratio')).toBeNull()
    // A setting the merge no longer has becomes None, never the first option (which could be the same as X).
    expect(resolveAxisOptionY(lr, 'lora:3', 'ratio')).toBeNull()
    expect(resolveAxisOptionY(recipe({ mode: 'weighted' }), 'multiplier', 'ratio')).toBeNull()
    expect(resolveAxisOptionY(recipe({ mode: 'weighted' }), 'blockRatio', 'ratio')).toBeNull()
    expect(resolveAxisOptionY(lr, 'modelFile', 'ratio')).toBeNull()
    // Off while the first setting is Model file.
    expect(resolveAxisOptionY(lr, 'lora:0', 'modelFile')).toBeNull()
  })
  it('keeps own values, per setting', () => {
    const generated = { axisKey: 'ratio', models: [], from: 0, to: 1, steps: 3, valuesText: '0, 0.5, 1' }
    expect(valuesPatchForRange(generated, { steps: 5 }).valuesText).toBe('0, 0.25, 0.5, 0.75, 1')
    expect(valuesPatchForRange({ ...generated, valuesText: '0, 0.9' }, { steps: 5 }).valuesText).toBeUndefined()
    expect(valuesPatchForAxis({ ...generated, valuesText: '0, 0.9' }, opt(lr, 'lora:0')).valuesText).toBeUndefined()
    expect(valuesPatchForAxis(generated, opt(recipe({ mode: 'addDifference', c: 'c' }), 'multiplier'))).toMatchObject({ axisKey: 'multiplier', from: 0.5, to: 1.5, valuesText: '0.5, 1, 1.5' })
    expect(valuesPatchForText('0, 1, 2')).toEqual({ valuesText: '0, 1, 2', steps: 3 })
    expect(valuesPatchForText('0, x')).toEqual({ valuesText: '0, x' })
  })
  it('puts both settings in the request, never one with a Model file', () => {
    const base = { recipe: lr, axis: opt(lr, 'ratio'), valuesText: '0, 1', axisY: opt(lr, 'lora:0'), valuesTextY: '0.2, 0.8', rowKind: 'prompts' as const, prompts: ['p'], seeds: [1], seed: 1, templatePath: 'T' }
    const req = buildGridRequest(base)
    expect(req.axisY).toEqual({ kind: 'loraStrength', loraIndex: 0, values: [0.2, 0.8] })
    expect(buildGridRequest({ ...base, axisY: null }).axisY).toBeUndefined()
    expect('axisY' in buildGridRequest({ ...base, axisY: null })).toBe(false)
    const mf = buildGridRequest({ ...base, axis: opt(lr, 'modelFile'), models: ['a', 'b'] })
    expect('axisY' in mf).toBe(false)
  })
  it('refills the form, and a one-setting sweep clears the second setting', () => {
    const f = formFromRequest(twoRequest())
    expect(f).toMatchObject({ axisYKey: 'lora:0', fromY: 0.2, toY: 0.8, stepsY: 2, valuesTextY: '0.2, 0.8', blockKeysY: [] })
    const one = formFromRequest({ ...twoRequest(), axisY: undefined })
    expect(one.axisYKey).toBe(NO_AXIS_KEY)
    expect(one.valuesTextY).toBe(EMPTY_Y_FORM.valuesText)
    expect(one.blockKeysY).toEqual([])
    const blocks = formFromRequest(twoRequest({ axisY: { kind: 'blockRatio', loraIndex: null, values: [0, 1], blockKeys: ['a.'] } }))
    expect(blocks).toMatchObject({ axisYKey: 'blockRatio', blockKeysY: ['a.'] })
  })
  it('gates Start on the second setting, in order', () => {
    expect(gridBlockReason(twoState())).toBeNull()
    expect(gridBlockReason(twoState({ valuesTextY: '0' }))).toMatch(/^Second setting: Give 2 to 8 values/)
    expect(gridBlockReason(twoState({ valuesTextY: '0, 20' }))).toMatch(/^Second setting: 20 is outside/)
    // Same setting twice is refused with the shared wording.
    expect(gridBlockReason(twoState({ axisY: opt(recipe(), 'ratio') }))).toBe('Choose two different settings to vary.')
    // A Model file sweep ignores a second setting.
    const mf = twoState({ axis: opt(recipe(), 'modelFile'), models: ['a', 'b'], valuesTextY: 'junk' })
    expect(gridBlockReason(mf)).toBeNull()
  })
  it('refuses two Block ratio settings that share a block, and a ratio that changes nothing', () => {
    const r = blocksRecipe()
    const both = (kx: string[], ky: string[], over: Partial<GridBlockState> = {}): GridBlockState => ({
      connected: true,
      template: template(),
      recipe: r,
      axis: opt(r, 'blockRatio'),
      valuesText: '0, 1',
      blockKeys: kx,
      axisY: opt(r, 'blockRatio'),
      valuesTextY: '0, 1',
      blockKeysY: ky,
      activeInputs: ACTIVE,
      prompts: ['p'],
      seed: 1,
      grids: [],
      starting: false,
      ...over
    })
    expect(gridBlockReason(both(['double_blocks.0.'], ['double_blocks.1.']))).toBeNull()
    expect(gridBlockReason(both(['double_blocks.0.'], ['double_blocks.0.']))).toMatch(/share a block/)
    // Ratio sets only blocks without their own value: with every block set elsewhere it changes nothing.
    const allSet = blocksRecipe({ blocks: Object.fromEntries(ACTIVE.map((k) => [k, 0.3])) })
    const ratioWithBlocks = (over: Partial<GridBlockState> = {}): GridBlockState => ({ ...both([], []), recipe: allSet, axis: opt(allSet, 'ratio'), axisY: null, ...over })
    expect(gridBlockReason(ratioWithBlocks())).toMatch(/ratio changes nothing/)
    // Not when it is not known which blocks the model has.
    expect(gridBlockReason(ratioWithBlocks({ activeInputs: null }))).toBeNull()
    // A block sweep covering the rest counts as setting them.
    const partly = blocksRecipe({ blocks: { 'double_blocks.0.': 0.3, 'double_blocks.1.': 0.3 } })
    expect(gridBlockReason(both(['double_blocks.2.', 'single_blocks.0.'], [], { recipe: partly, axis: opt(partly, 'ratio'), axisY: opt(partly, 'blockRatio'), blockKeysY: ['double_blocks.2.', 'single_blocks.0.'] }))).toMatch(/ratio changes nothing/)
  })
  it('builds the check state from every form field (Sweep page and Re-run share it)', () => {
    const slice = {
      template: template(),
      axisKey: 'ratio',
      valuesText: '0, 1',
      models: [],
      blockKeys: [],
      axisYKey: 'lora:0',
      valuesTextY: '0, 1',
      blockKeysY: [],
      rowKind: 'prompts' as const,
      prompts: ['p'],
      seed: 1,
      seeds: [1],
      grids: [],
      starting: false
    }
    const lr2 = recipe({ loras: [lora('x/my_lora.safetensors')] })
    expect(gridBlockReason(buildBlockState(true, slice, lr2, null))).toBeNull()
    expect(gridBlockReason(buildBlockState(true, { ...slice, valuesTextY: '0' }, lr2, null))).toMatch(/Second setting/)
    expect(gridBlockReason(buildBlockState(true, { ...slice, axisYKey: 'ratio' }, lr2, null))).toMatch(/different settings/)
    // A second setting the merge lost is None, so it does not block.
    expect(gridBlockReason(buildBlockState(true, { ...slice, axisYKey: 'lora:4', valuesTextY: 'junk' }, lr2, null))).toBeNull()
    const blockSlice = { ...slice, axisKey: 'blockRatio', axisYKey: NO_AXIS_KEY, blockKeys: ['double_blocks.0.'] }
    const check = { blockNodes: [{ node: 'ModelMergeFlux1', inputs: ACTIVE, match: 1, activeInputs: ACTIVE }] }
    expect(gridBlockReason(buildBlockState(true, blockSlice, blocksRecipe(), check))).toBeNull()
    expect(gridBlockReason(buildBlockState(true, blockSlice, blocksRecipe(), null))).toMatch(/not known yet/)
  })
})

describe('size, time estimate and big sweeps', () => {
  it('writes the count with both settings', () => {
    expect(sweepSummaryText(4, 6, 4, 'prompts')).toBe('96 images (4 x 6 x 4 prompts)')
    expect(sweepSummaryText(3, 2, 1, 'seeds')).toBe('6 images (3 x 2 x 1 seed)')
    expect(sweepSummaryText(5, null, 4, 'prompts')).toBe('20 images (5 columns x 4 rows)')
    expect(sweepSummaryText(2, null, 1, 'prompts')).toBe('2 images (2 columns x 1 row)')
  })
  it('estimates from the newest finished sweep that has done images, with the median', () => {
    expect(medianCellSeconds(sweepJob('a', 1, [10, 2, 6]))).toBe(6)
    expect(medianCellSeconds(sweepJob('a', 1, [10, 2]))).toBe(6)
    expect(medianCellSeconds(sweepJob('a', 1, [null]))).toBeNull()
    const grids = [
      sweepJob('run', 50, [1, 1], 'running'),
      sweepJob('failed', 40, [null, null], 'error'),
      sweepJob('newest', 30, [4, 8, 6]),
      sweepJob('old', 20, [100])
    ]
    const e = estimateSweep(grids, 10)!
    expect(e.perCell).toBe(6)
    expect(e.total).toBe(60)
    expect(e.from).toBe(formatDate(30))
    expect(estimateText(e)).toBe(`About 1 min (6 s per image, from the sweep of ${formatDate(30)})`)
    expect(estimateSweep([sweepJob('run', 50, [1], 'running'), sweepJob('f', 40, [null], 'error')], 10)).toBeNull()
    expect(estimateSweep([], 10)).toBeNull()
  })
  it('writes durations', () => {
    expect(durationText(4.26)).toBe('4.3 s')
    expect(durationText(45)).toBe('45 s')
    expect(durationText(600)).toBe('10 min')
    expect(durationText(3900)).toBe('1 h 5 min')
    expect(durationText(7200)).toBe('2 h')
  })
})

describe('pages of a two-setting sweep', () => {
  const req = twoRequest() // 3 columns, 2 Y rows, 2 prompts: 4 rows, 12 cells
  const doneJob = (): GridJob => {
    const cells: GridJob['cells'] = []
    for (let row = 0; row < 4; row++) for (let col = 0; col < 3; col++) cells.push({ col, row, status: 'done', file: `c${col}_r${row}.png`, error: null, seconds: 2 })
    return job('g', 'done', 1, { request: req, cells })
  }
  it('knows its size and the rows of a page', () => {
    expect(gridDimsText(req)).toBe('3 x 2 x 2')
    expect(gridDimsText({ ...req, axisY: undefined })).toBe('3 x 2')
    expect(pageRowSpan(req, 1)).toEqual({ first: 2, count: 2 })
    expect(pageRowSpan({ ...req, axisY: undefined }, 1)).toEqual({ first: 0, count: 2 })
    expect(clampPage(req, 5)).toBe(1)
    expect(clampPage(req, -1)).toBe(0)
    expect(clampPage({ ...req, axisY: undefined }, 1)).toBe(0)
    expect(pageCells(req, 1)).toHaveLength(6)
    expect(pageCells(req, 1)[0]).toEqual({ col: 0, row: 2 })
  })
  it('fetches only the page shown, the picks, the open cell, and in stars-only the stars', () => {
    const j = doneJob()
    const none = {}
    const page0 = missingImages(j, none, cellsToFetch(req, { page: 0 }))
    expect(page0).toHaveLength(6)
    expect(page0.every((f) => /_r[01]\.png$/.test(f))).toBe(true)
    const withPick = cellsToFetch(req, { page: 0, picks: [{ col: 1, row: 3 }], open: { col: 0, row: 2 } })
    expect(withPick).toHaveLength(8)
    expect(missingImages(j, none, withPick)).toContain('c1_r3.png')
    const starred = cellsToFetch(req, { page: 0, starredOnly: true, stars: [{ col: 2, row: 2 }], picks: [{ col: 2, row: 2 }] })
    expect(starred).toEqual([{ col: 2, row: 2 }])
    // Cached images are not asked for again.
    expect(missingImages(j, { [imageKey('g', 'c0_r0.png')]: 'x' }, cellsToFetch(req, { page: 0 }))).toHaveLength(5)
    // Without a second setting the whole grid is the page.
    expect(cellsToFetch({ ...req, axisY: undefined }, { page: 3 })).toHaveLength(6)
    expect(doneCellsMissing(j, none, pageCells(req, 1)).map((c) => c.file)).toHaveLength(6)
    expect(doneCellsMissing(j, none)).toHaveLength(12)
  })
  it('names cells as the page shows them', () => {
    expect(cellListText([{ col: 1, row: 3 }], req)).toBe('page 2, column 2, row 2')
    expect(cellListText([{ col: 0, row: 0 }], { ...req, prompts: ['one'] })).toBe('column 1, row 1')
    expect(cellListText([{ col: 1, row: 3 }])).toBe('column 2, row 4')
    expect(cellListText([{ col: 1, row: 1 }], { ...req, axisY: undefined })).toBe('column 2, row 2')
  })
  it('names the picture file by both settings and the page, so pages never collide', () => {
    const j = doneJob()
    expect(gridImageName(j, 0)).not.toBe(gridImageName(j, 1))
    expect(gridImageName(j, 1)).toMatch(/^grid_Ratio_by_my_lora_strength_page2_\d{4}-\d{2}-\d{2}\.png$/)
    expect(gridImageName(j, 9)).toBe(gridImageName(j, 1))
    const old = job('o', 'done', 1)
    expect(gridImageName(old)).toMatch(/^grid_Ratio_\d{4}-\d{2}-\d{2}\.png$/)
    expect(gridImageName(old, 3)).toBe(gridImageName(old))
  })
  it('leaves room for the title line of a page', () => {
    const plain = layoutGrid(3, 2, 512, 512)
    const titled = layoutGrid(3, 2, 512, 512, undefined, 70)
    expect(plain.titleH).toBe(0)
    expect(titled.height).toBe(plain.height + 70)
    expect(titled.width).toBe(plain.width)
  })
  it('names the settings in short', () => {
    const j = doneJob()
    expect(axisYLabelShort(j)).toBe('my_lora strength')
    expect(axesLabelShort(j)).toBe('Ratio and my_lora strength')
    expect(axisYLabelShort(job('o', 'done'))).toBeNull()
    expect(axesLabelShort(job('o', 'done'))).toBe('Ratio')
    expect(cellPlaceText(req, { col: 2, row: 1 })).toBe('page 1, column 3, row 2')
  })
})

// ---- the store: big sweeps ask, Reopen clears the second setting, Re-run sees every field ----

const GRID_STORE = '../src/renderer/src/stores/grid'
const MERGE_STORE = '../src/renderer/src/stores/merge'
const HISTORY_STORE = '../src/renderer/src/stores/history'
const APP_STORE = '../src/renderer/src/stores/app'

describe('sweep store', () => {
  const invokeMock = vi.fn()
  beforeEach(() => {
    vi.resetModules()
    invokeMock.mockReset()
    ;(globalThis as unknown as { window: unknown }).window = { rulz: { invoke: invokeMock, on: () => () => undefined }, setTimeout, clearTimeout }
  })
  const fresh = async () => {
    const { useGrid } = await import(/* @vite-ignore */ GRID_STORE)
    const { useMerge } = await import(/* @vite-ignore */ MERGE_STORE)
    const lr = recipe({ loras: [lora('x/my_lora.safetensors')] })
    useMerge.setState({ recipe: lr } as never)
    invokeMock.mockImplementation(async (ch: string) => {
      if (ch === 'grid:start') return job('new', 'running', 99)
      if (ch === 'grid:loadTemplate') return template()
      throw new Error('no mock')
    })
    useGrid.setState({ template: template(), axisKey: 'ratio', valuesText: '0, 1', prompts: ['p'], seed: 1, rowKind: 'prompts', grids: [] } as never)
    return { useGrid, useMerge }
  }
  const started = () => invokeMock.mock.calls.filter((c) => c[0] === 'grid:start')

  it('starts a small sweep at once, with both settings', async () => {
    const { useGrid } = await fresh()
    useGrid.setState({ axisYKey: 'lora:0', valuesTextY: '0.2, 0.8' } as never)
    await useGrid.getState().start()
    expect(started()).toHaveLength(1)
    const req = started()[0][1] as GridRequest
    expect(req.axisY).toEqual({ kind: 'loraStrength', loraIndex: 0, values: [0.2, 0.8] })
    expect(useGrid.getState().pendingStart).toBeNull()
  })
  it('asks above 64 images and starts nothing until the user says yes', async () => {
    const { useGrid } = await fresh()
    // The yes applies the Start conditions again, so the connection must be there.
    const { useApp } = await import(/* @vite-ignore */ APP_STORE)
    useApp.setState({ status: { url: null, reachable: true, own: true, version: null, devices: [], sharedQueueAccepted: false, error: null } } as never)
    // 8 x 8 x 2 prompts = 128 images, with an earlier sweep to estimate from.
    useGrid.setState({
      valuesText: '0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7',
      axisYKey: 'lora:0',
      valuesTextY: '0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7',
      prompts: ['a', 'b'],
      grids: [sweepJob('old', 5, [2, 4, 6])]
    } as never)
    await useGrid.getState().start()
    expect(started()).toHaveLength(0)
    const p = useGrid.getState().pendingStart!
    expect(p.cells).toBe(128)
    expect(p.estimate?.total).toBe(512)
    useGrid.getState().cancelStart()
    expect(useGrid.getState().pendingStart).toBeNull()
    expect(started()).toHaveLength(0)
    await useGrid.getState().start()
    await useGrid.getState().confirmStart()
    expect(started()).toHaveLength(1)
    expect(useGrid.getState().pendingStart).toBeNull()
    // Exactly 64 images does not ask.
    useGrid.setState({ valuesText: '0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7', axisYKey: 'lora:0', valuesTextY: '0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7', prompts: ['a'] } as never)
    await useGrid.getState().start()
    expect(started()).toHaveLength(2)
  })
  it('never sends blocks the model does not have', async () => {
    const { useGrid, useMerge } = await fresh()
    const r = blocksRecipe()
    useMerge.setState({ recipe: r, check: { blockNodes: [{ node: 'ModelMergeFlux1', inputs: ACTIVE, match: 1, activeInputs: ACTIVE }] } } as never)
    useGrid.setState({ axisKey: 'blockRatio', blockKeys: ['double_blocks.0.', 'gone.'] } as never)
    await useGrid.getState().start()
    expect(started()).toHaveLength(0)
    useGrid.setState({ blockKeys: ['double_blocks.0.'] } as never)
    await useGrid.getState().start()
    expect(started()).toHaveLength(1)
    expect((started()[0][1] as GridRequest).axis.blockKeys).toEqual(['double_blocks.0.'])
  })
  it('Reopen of a one-setting sweep clears the second setting, and a two-setting one fills it', async () => {
    const { useGrid } = await fresh()
    await useGrid.getState().loadRequest(twoRequest())
    expect(useGrid.getState()).toMatchObject({ axisYKey: 'lora:0', valuesTextY: '0.2, 0.8', fromY: 0.2, toY: 0.8 })
    await useGrid.getState().loadRequest({ ...twoRequest(), axisY: undefined })
    expect(useGrid.getState().axisYKey).toBe(NO_AXIS_KEY)
    expect(useGrid.getState().blockKeysY).toEqual([])
    const r = blocksRecipe()
    await useGrid.getState().loadRequest(twoRequest({ recipe: r, axis: { kind: 'blockRatio', loraIndex: null, values: [0, 1], blockKeys: ['double_blocks.1.'] }, axisY: undefined }))
    expect(useGrid.getState()).toMatchObject({ axisKey: 'blockRatio', blockKeys: ['double_blocks.1.'] })
  })
  it('keeps the second setting\'s own values when its range changes', async () => {
    const { useGrid } = await fresh()
    useGrid.getState().setAxisKeyY('lora:0')
    expect(useGrid.getState().axisYKey).toBe('lora:0')
    useGrid.getState().setValuesTextY('0.1, 0.9')
    useGrid.getState().setRangeY({ steps: 4 })
    expect(useGrid.getState().valuesTextY).toBe('0.1, 0.9')
    useGrid.getState().fillFromRangeY()
    expect(useGrid.getState().valuesTextY).toBe('0, 0.3333, 0.6667, 1')
    // An unknown key switches it off.
    useGrid.getState().setAxisKeyY('lora:7')
    expect(useGrid.getState().axisYKey).toBe(NO_AXIS_KEY)
  })
  it('Re-run notices a change to the second setting or its blocks, and asks for a big sweep', async () => {
    const { useGrid, useMerge } = await fresh()
    const { useHistory } = await import(/* @vite-ignore */ HISTORY_STORE)
    const { useApp } = await import(/* @vite-ignore */ APP_STORE)
    useApp.setState({ status: { url: null, reachable: true, own: true, version: null, devices: [], sharedQueueAccepted: false, error: null } } as never)
    useMerge.setState({ checking: false } as never)
    const start = vi.fn(async () => undefined)
    useGrid.setState({ axisYKey: 'lora:0', valuesTextY: '0, 1', start, loadList: async () => undefined } as never)
    useHistory.setState({ reopen: async () => true } as never)
    const entry = { kind: 'grid', job: {} } as never
    await useHistory.getState().rerun(entry)
    expect(start).toHaveBeenCalledTimes(1)
    useGrid.setState({ loadList: async () => useGrid.setState({ axisYKey: 'ratio' } as never) } as never)
    await useHistory.getState().rerun(entry)
    useGrid.setState({ axisYKey: 'lora:0', loadList: async () => useGrid.setState({ blockKeysY: ['x.'] } as never) } as never)
    await useHistory.getState().rerun(entry)
    useGrid.setState({ blockKeysY: [], loadList: async () => useGrid.setState({ valuesTextY: '0, 0.5' } as never) } as never)
    await useHistory.getState().rerun(entry)
    expect(start).toHaveBeenCalledTimes(1)
  })
  it('Re-run asks too when it reaches the real start of a big sweep', async () => {
    const { useGrid } = await fresh()
    const { useHistory } = await import(/* @vite-ignore */ HISTORY_STORE)
    const { useApp } = await import(/* @vite-ignore */ APP_STORE)
    useApp.setState({ status: { url: null, reachable: true, own: true, version: null, devices: [], sharedQueueAccepted: false, error: null } } as never)
    const big = '0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7'
    useGrid.setState({ valuesText: big, axisYKey: 'lora:0', valuesTextY: big, prompts: ['p'], seeds: [1, 2], rowKind: 'seeds', loadList: async () => undefined } as never)
    useHistory.setState({ reopen: async () => true } as never)
    await useHistory.getState().rerun({ kind: 'grid', job: {} } as never)
    expect(useGrid.getState().pendingStart?.cells).toBe(128)
    expect(started()).toHaveLength(0)
  })
})
