// Pure helpers of the Measure and Mixes sections (renderer lib code, no DOM): heatmap colouring, pins, filters and sorting,
// slider scales, mix names, disabled reasons, stage texts and the History additions. Store tests are in quant-store.test.ts.
import { describe, expect, it } from 'vitest'
import type { HistoryEntry } from '../src/shared/history'
import type { QuantFormat, QuantMeasureCheck, QuantMeasureJob, QuantMeasureRequest, QuantMix, QuantOptimizerSettings, QuantReport, QuantReportLayer } from '../src/shared/quant'
import { DEFAULT_OPTIMIZER_SETTINGS } from '../src/shared/quantOptimizer'
import { engineBlockReason, nameWithSuffix, quantBlockReason, quantFormatLabel, quantRecipeSummary, sourceBlockReason, validQuantName, type QuantBlockState } from '../src/renderer/src/lib/quant'
import {
  MEASURE_JOB_STATUS,
  buildMeasureRequest,
  checkKey,
  confirmCodes,
  defaultMeasureForm,
  formFromRequest,
  measureFraction,
  measureInputsReason,
  measureRequestSummary,
  measureStageText,
  measureStartReason,
  numbersError,
  parseSeeds,
  promptsError,
  upsertMeasureJob,
  type MeasureForm
} from '../src/renderer/src/lib/quantMeasure'
import {
  FORMAT_BITS,
  FORMAT_CELL_CLASS,
  SENS_MAX_ALPHA,
  SENS_MIN_ALPHA,
  allInt8Bytes,
  clampSettings,
  copyMixName,
  defaultMixOutputName,
  filterLayerIndexes,
  groupByBlock,
  layerLines,
  logPosition,
  mixBuildReason,
  mixDirty,
  mixNameError,
  mixSlug,
  nextMixName,
  nextPin,
  nextFocus,
  reportFacts,
  sensitivityAlpha,
  sensitivityOf,
  sensitivityScale,
  settingsEqual,
  settingsSummary,
  sizeRange,
  sortLayerIndexes,
  timeSavedMs,
  validPins,
  valueAtLog,
  withDefaultTarget,
  withPin,
  DEFAULT_LAYER_FILTER,
  INT8_SLIDER,
  BUDGET_SLIDER
} from '../src/renderer/src/lib/quantMix'
import { HISTORY_FILTERS, entryKindLabel, entryOutput, entryReadable, entryStatus, entrySummary, filterEntries, isMixBuild, measureEntrySummary, rerunBlockReason } from '../src/renderer/src/lib/history'

const layer = (name: string, block: string, over: Partial<QuantReportLayer> = {}): QuantReportLayer => ({
  name,
  block,
  kind: 'attn',
  shape: [64, 64],
  params: 4096,
  allowed: ['bf16', 'int8_convrot', 'nvfp4'],
  bytes: { bf16: 8192, int8_convrot: 4100, nvfp4: 2100 },
  error: { int8_convrot: { rel_mse: 1e-4 }, nvfp4: { rel_mse: 1e-2 } },
  time_ms: { bf16: 4, int8_convrot: 2, nvfp4: 1 },
  ...over
})

const report = (layers: QuantReportLayer[]): QuantReport => ({
  schema: 'mqo/1',
  kind: 'report',
  model: { name: 'm', sha256: 'f'.repeat(64) },
  non_quantizable_bytes: 1000,
  baseline_step_ms: 100,
  layers
})

const small = report([
  layer('b0.q', 'blocks.0', { error: { int8_convrot: { rel_mse: 1e-5 }, nvfp4: { rel_mse: 1e-4 } } }),
  layer('b0.k', 'blocks.0', { kind: 'mlp', error: { int8_convrot: { rel_mse: 1e-3 }, nvfp4: { rel_mse: 1e-1 } } }),
  layer('b1.q', 'blocks.1', { allowed: ['bf16'], bytes: { bf16: 8192 }, error: {}, time_ms: null }),
  layer('b1.k', 'blocks.1', { error: { int8_convrot: { rel_mse: 1e-4 }, nvfp4: { rel_mse: 1e-2 } } })
])

describe('heatmap', () => {
  it('labels cells with the bits of the format and styles them with the chosen tokens only', () => {
    expect(FORMAT_BITS).toEqual({ bf16: '16', int8_convrot: '8', w6a8: '6', nvfp4: '4' })
    expect(FORMAT_CELL_CLASS.w6a8).toContain('border-chart-1')
    expect(FORMAT_CELL_CLASS.w6a8).toContain('text-text')
    expect(FORMAT_CELL_CLASS.bf16).toContain('bg-panel-2')
    expect(FORMAT_CELL_CLASS.int8_convrot).toContain('bg-border-strong')
    expect(FORMAT_CELL_CLASS.nvfp4).toContain('bg-accent-soft')
    expect(FORMAT_CELL_CLASS.nvfp4).toContain('text-accent-text')
  })

  it('sensitivity uses the nvfp4 error, falling back to int8, and is null for a layer without errors', () => {
    expect(sensitivityOf(small.layers[0])).toBe(1e-4)
    expect(sensitivityOf({ error: { int8_convrot: { rel_mse: 3e-3 } } })).toBe(3e-3)
    expect(sensitivityOf(small.layers[2])).toBeNull()
    expect(sensitivityOf({ error: { nvfp4: { rel_mse: 0 } } })).toBeNull()
  })

  it('the sensitivity ramp is logarithmic, rising with the error, and stays inside its bounds', () => {
    const scale = sensitivityScale(small.layers)
    expect(scale.lo).toBeCloseTo(-4)
    expect(scale.hi).toBeCloseTo(-1)
    const lo = sensitivityAlpha(small.layers[0], scale)
    const mid = sensitivityAlpha(small.layers[3], scale)
    const hi = sensitivityAlpha(small.layers[1], scale)
    expect(lo).toBeCloseTo(SENS_MIN_ALPHA)
    expect(hi).toBeCloseTo(SENS_MAX_ALPHA)
    // 1e-2 sits two thirds up the log range -4..-1.
    expect(mid).toBeCloseTo(SENS_MIN_ALPHA + (2 / 3) * (SENS_MAX_ALPHA - SENS_MIN_ALPHA))
    expect(lo).toBeLessThan(mid)
    expect(mid).toBeLessThan(hi)
    expect(sensitivityAlpha(small.layers[2], scale)).toBe(SENS_MIN_ALPHA)
  })

  it('a flat report gets the middle of the ramp and no layers gives a harmless scale', () => {
    const flat = [layer('a', 'x'), layer('b', 'x')]
    const scale = sensitivityScale(flat)
    expect(sensitivityAlpha(flat[0], scale)).toBeCloseTo((SENS_MIN_ALPHA + SENS_MAX_ALPHA) / 2)
    expect(sensitivityScale([])).toEqual({ lo: 0, hi: 0 })
  })

  it('groups layers by block in order of first appearance, keeping report order', () => {
    const rows = groupByBlock([layer('a', 'B'), layer('b', 'A'), layer('c', 'B'), layer('d', 'A')])
    expect(rows).toEqual([
      { block: 'B', indexes: [0, 2] },
      { block: 'A', indexes: [1, 3] }
    ])
    expect(groupByBlock([])).toEqual([])
  })

  it('hover text lists the layer, its shape and every allowed format, and the assignment', () => {
    const lines = layerLines(small.layers[0], 'int8_convrot', 'int8_convrot')
    expect(lines[0]).toBe('b0.q')
    expect(lines[1]).toBe('attn, 64 x 64')
    expect(lines.filter((l) => l.startsWith('bf16') || l.startsWith('int8') || l.startsWith('nvfp4'))).toHaveLength(3)
    expect(lines[lines.length - 1]).toBe('Assigned: int8 (pinned)')
    expect(layerLines(small.layers[2], 'bf16', undefined).some((l) => l.includes('not timed'))).toBe(true)
  })
})

describe('pins', () => {
  it('a click cycles none, each allowed format, none', () => {
    const l = small.layers[0]
    const seen: Array<QuantFormat | undefined> = []
    let cur: QuantFormat | undefined = undefined
    for (let i = 0; i < 5; i++) {
      cur = nextPin(l, cur)
      seen.push(cur)
    }
    expect(seen).toEqual(['bf16', 'int8_convrot', 'nvfp4', undefined, 'bf16'])
    // A layer that only allows bf16 toggles between none and bf16.
    expect(nextPin(small.layers[2], undefined)).toBe('bf16')
    expect(nextPin(small.layers[2], 'bf16')).toBeUndefined()
  })

  it('withPin sets and removes without changing the original', () => {
    const a = withPin({}, 'x', 'nvfp4')
    expect(a).toEqual({ x: 'nvfp4' })
    const b = withPin(a, 'x', undefined)
    expect(b).toEqual({})
    expect(a).toEqual({ x: 'nvfp4' })
  })

  it('validPins drops unknown layers and formats the layer does not allow', () => {
    expect(validPins(small, { 'b0.q': 'nvfp4', 'b1.q': 'int8_convrot', gone: 'bf16' })).toEqual({ 'b0.q': 'nvfp4' })
  })
})

describe('heatmap keyboard', () => {
  const lens = [3, 1, 4]
  it('moves within a row and clamps at its ends', () => {
    expect(nextFocus(lens, { row: 0, col: 1 }, 'ArrowRight')).toEqual({ row: 0, col: 2 })
    expect(nextFocus(lens, { row: 0, col: 2 }, 'ArrowRight')).toEqual({ row: 0, col: 2 })
    expect(nextFocus(lens, { row: 0, col: 0 }, 'ArrowLeft')).toEqual({ row: 0, col: 0 })
    expect(nextFocus(lens, { row: 2, col: 2 }, 'Home')).toEqual({ row: 2, col: 0 })
    expect(nextFocus(lens, { row: 2, col: 0 }, 'End')).toEqual({ row: 2, col: 3 })
  })
  it('Up and Down keep the column, use the last cell of a shorter row, and clamp at the first and last row', () => {
    expect(nextFocus(lens, { row: 0, col: 2 }, 'ArrowDown')).toEqual({ row: 1, col: 0 })
    expect(nextFocus(lens, { row: 1, col: 0 }, 'ArrowDown')).toEqual({ row: 2, col: 0 })
    expect(nextFocus(lens, { row: 2, col: 3 }, 'ArrowUp')).toEqual({ row: 1, col: 0 })
    expect(nextFocus(lens, { row: 0, col: 1 }, 'ArrowUp')).toEqual({ row: 0, col: 1 })
    expect(nextFocus(lens, { row: 2, col: 1 }, 'ArrowDown')).toEqual({ row: 2, col: 1 })
  })
  it('other keys and an empty grid do not move', () => {
    expect(nextFocus(lens, { row: 0, col: 0 }, 'a')).toBeNull()
    expect(nextFocus(lens, { row: 0, col: 0 }, 'Enter')).toBeNull()
    expect(nextFocus([], { row: 0, col: 0 }, 'ArrowDown')).toBeNull()
    expect(nextFocus(lens, { row: 9, col: 9 }, 'ArrowLeft')).toEqual({ row: 2, col: 2 })
  })
})

describe('layers table', () => {
  it('filters by kind, block text and pinned only', () => {
    const f = (patch: Partial<typeof DEFAULT_LAYER_FILTER>, pins: Record<string, QuantFormat> = {}) => filterLayerIndexes(small.layers, { ...DEFAULT_LAYER_FILTER, ...patch }, pins)
    expect(f({})).toEqual([0, 1, 2, 3])
    expect(f({ kind: 'mlp' })).toEqual([1])
    expect(f({ text: 'BLOCKS.1' })).toEqual([2, 3])
    expect(f({ text: 'blocks 1 q' })).toEqual([2])
    expect(f({ pinnedOnly: true }, { 'b0.k': 'bf16' })).toEqual([1])
    expect(f({ kind: 'mlp', text: 'blocks.1' })).toEqual([])
  })

  it('sorts by name, size, errors and time saved, with missing values last', () => {
    const idx = [0, 1, 2, 3]
    expect(sortLayerIndexes(small.layers, idx, 'name')).toEqual([1, 0, 3, 2])
    expect(sortLayerIndexes(small.layers, [3, 2, 1, 0], 'name')).toEqual([1, 0, 3, 2])
    expect(sortLayerIndexes(small.layers, idx, 'nvfp4Error')).toEqual([1, 3, 0, 2])
    expect(sortLayerIndexes(small.layers, idx, 'int8Error')).toEqual([1, 3, 0, 2])
    // b1.q has no timing and no quantized format: last for the time sort, and the rest keep report order.
    expect(sortLayerIndexes(small.layers, idx, 'timeSaved')).toEqual([0, 1, 3, 2])
    const big = [layer('s', 'x', { bytes: { bf16: 10 } }), layer('t', 'x', { bytes: { bf16: 30 } })]
    expect(sortLayerIndexes(big, [0, 1], 'size')).toEqual([1, 0])
  })

  it('time saved is bf16 minus the fastest quantized format, null when not timed', () => {
    expect(timeSavedMs(small.layers[0])).toBe(3)
    expect(timeSavedMs(small.layers[2])).toBeNull()
    expect(timeSavedMs({ time_ms: { bf16: 4 } })).toBeNull()
  })
})

describe('optimizer settings', () => {
  it('log slider helpers round-trip and stay in the slider', () => {
    expect(valueAtLog(logPosition(0.08, BUDGET_SLIDER), 4)).toBeCloseTo(0.08, 3)
    expect(logPosition(1e9, BUDGET_SLIDER)).toBe(BUDGET_SLIDER.max)
    expect(logPosition(0, INT8_SLIDER)).toBe(INT8_SLIDER.min)
  })

  it('all-int8 size counts int8 where allowed and bf16 elsewhere, plus the non-quantizable bytes', () => {
    expect(allInt8Bytes(small)).toBe(1000 + 4100 * 3 + 8192)
    const range = sizeRange(small)
    expect(range.max).toBe(1000 + 8192 * 4)
    expect(range.min).toBe(1000 + 2100 * 3 + 8192)
  })

  it('a vram target mix with no target starts at the all-int8 size, and nothing else changes', () => {
    const s: QuantOptimizerSettings = { ...DEFAULT_OPTIMIZER_SETTINGS, mode: 'vram_target', targetGb: 0, pins: {} }
    expect(withDefaultTarget(s, small).targetGb).toBe(Math.round((allInt8Bytes(small) / 1e9) * 100) / 100)
    const set = { ...s, targetGb: 5 }
    expect(withDefaultTarget(set, small)).toBe(set)
    const eb = { ...DEFAULT_OPTIMIZER_SETTINGS, pins: {} }
    expect(withDefaultTarget(eb, small)).toBe(eb)
  })

  it('clamps values into their ranges and replaces non-numbers', () => {
    const c = clampSettings({ ...DEFAULT_OPTIMIZER_SETTINGS, budget: 1e6, speedWeight: 5, int8Threshold: -1, targetGb: -3, pins: {} })
    expect(c.budget).toBe(10)
    expect(c.speedWeight).toBe(0.9)
    expect(c.int8Threshold).toBeGreaterThan(0)
    expect(c.targetGb).toBe(0)
    expect(clampSettings({ ...DEFAULT_OPTIMIZER_SETTINGS, budget: Number.NaN, pins: {} }).budget).toBeGreaterThan(0)
  })

  it('settings equality ignores pin order; a mix is dirty when the working settings differ', () => {
    const a: QuantOptimizerSettings = { ...DEFAULT_OPTIMIZER_SETTINGS, pins: { x: 'bf16', y: 'nvfp4' } }
    const b: QuantOptimizerSettings = { ...DEFAULT_OPTIMIZER_SETTINGS, pins: { y: 'nvfp4', x: 'bf16' } }
    expect(settingsEqual(a, b)).toBe(true)
    const mix: Pick<QuantMix, 'settings'> = { settings: a }
    expect(mixDirty(b, mix)).toBe(false)
    expect(mixDirty({ ...b, budget: 0.5 }, mix)).toBe(true)
    expect(mixDirty({ ...b, pins: { x: 'bf16' } }, mix)).toBe(true)
    expect(mixDirty(a, null)).toBe(false)
  })

  it('summarises a mix in one line', () => {
    expect(settingsSummary({ ...DEFAULT_OPTIMIZER_SETTINGS, pins: {} })).toBe(`Error budget ${DEFAULT_OPTIMIZER_SETTINGS.budget}`)
    expect(settingsSummary({ ...DEFAULT_OPTIMIZER_SETTINGS, mode: 'vram_target', targetGb: 12.5, pins: { a: 'bf16' } })).toBe('VRAM target 12.5 GB, 1 pinned')
  })
})

describe('mixes', () => {
  const mixes = [
    { id: '1', name: 'Mix 1' },
    { id: '2', name: 'Mix 3' },
    { id: '3', name: 'Safe' }
  ]

  it('names a new mix with the first free number', () => {
    expect(nextMixName([])).toBe('Mix 1')
    expect(nextMixName(mixes)).toBe('Mix 2')
    expect(nextMixName([{ name: 'mix 1' }, { name: 'MIX 2' }])).toBe('Mix 3')
  })

  it('validates names: 1 to 80 characters, unique without regard to case, the mix itself excepted', () => {
    expect(mixNameError('', mixes)).toBe('Give the mix a name.')
    expect(mixNameError('   ', mixes)).toBe('Give the mix a name.')
    expect(mixNameError('x'.repeat(81), mixes)).toContain('80')
    expect(mixNameError('x'.repeat(80), mixes)).toBeNull()
    expect(mixNameError('safe', mixes)).toBe('Another mix already has this name.')
    expect(mixNameError(' SAFE ', mixes, '3')).toBeNull()
    expect(mixNameError('Fresh', mixes)).toBeNull()
  })

  it('copies get a free name within the length cap', () => {
    expect(copyMixName('Safe', mixes)).toBe('Safe copy')
    expect(copyMixName('Safe', [...mixes, { id: '4', name: 'Safe copy' }])).toBe('Safe copy 2')
    expect(mixNameError(copyMixName('x'.repeat(80), []), [])).toBeNull()
  })

  it('slugs and default output names pass the Q1 name rule', () => {
    expect(mixSlug('Mix 1')).toBe('mix-1')
    expect(mixSlug('  Fast / small!  ')).toBe('fast-small')
    expect(mixSlug('???')).toBe('mix')
    const name = defaultMixOutputName('flux/Klein 9b.safetensors', 'Mix 1')
    expect(name).toBe('Klein 9b_mix-1')
    expect(validQuantName(name)).toBe(true)
    const long = defaultMixOutputName('m'.repeat(200) + '.safetensors', 'y'.repeat(80))
    expect(validQuantName(long)).toBe(true)
    expect(long.length).toBeLessThanOrEqual(80)
    expect(nameWithSuffix('a.safetensors', '_x')).toBe('a_x')
  })

  const build = (over: Partial<Parameters<typeof mixBuildReason>[0]> = {}) =>
    mixBuildReason({ source: 'a.safetensors', mixSaved: true, dirty: false, busy: false, starting: false, outputName: 'a_mix-1', engine: null, ...over })

  it('Build is disabled with the reason, in order', () => {
    expect(build()).toBeNull()
    expect(build({ busy: true })).toContain('run is going')
    expect(build({ starting: true })).toBe('Starting.')
    expect(build({ source: null })).toContain('source file of this report')
    expect(build({ engine: 'The engine is not ready.' })).toBe('The engine is not ready.')
    expect(build({ mixSaved: false })).toContain('Save the mix')
    expect(build({ dirty: true })).toBe('Update the mix first, or load it again: Build uses the saved mix.')
    expect(build({ outputName: 'a/b' })).toContain('valid name')
    expect(build({ outputName: '' })).toContain('valid name')
  })

  it('reportFacts says model, layers, origin and timing', () => {
    expect(
      reportFacts({ id: 'r', name: 'n', origin: 'measured', source: null, modelName: 'Flux', modelSha256: '', reportSha256: '', createdAt: 1, layers: 1234, hasTiming: false, measureJobId: null })
    ).toBe('Flux, 1,234 layers, measured here, no speed numbers')
  })
})

describe('measure inputs', () => {
  const workflow = { error: null, modelLoader: { id: '1' }, promptInput: { id: '2' } }
  const form = (over: Partial<MeasureForm> = {}): MeasureForm => ({ ...defaultMeasureForm(), workflowPath: 'C:\\w.json', prompts: ['a cat'], device: { kind: 'cpu' }, ...over })

  it('parses seeds from commas and spaces and refuses anything else', () => {
    expect(parseSeeds('1, 2 3')).toEqual([1, 2, 3])
    expect(parseSeeds('0')).toEqual([0])
    expect(parseSeeds('9007199254740991')).toEqual([9007199254740991])
    expect(parseSeeds('9007199254740992')).toBeNull()
    expect(parseSeeds('')).toBeNull()
    expect(parseSeeds('1, x')).toBeNull()
    expect(parseSeeds('-1')).toBeNull()
    expect(parseSeeds('1.5')).toBeNull()
    expect(parseSeeds('1,2,3,4,5,6,7,8')).toHaveLength(8)
    expect(parseSeeds('1,2,3,4,5,6,7,8,9')).toBeNull()
  })

  it('prompts: 1 to 8, none empty', () => {
    expect(promptsError(['a'])).toBeNull()
    expect(promptsError([])).toBe('Add a prompt.')
    expect(promptsError(['a', ' '])).toContain('every prompt')
    expect(promptsError(Array.from({ length: 9 }, () => 'a'))).toContain('at most 8')
  })

  it('checks the numbers', () => {
    const ok = { steps: 8, timestepSamples: 4, maxTokensPerLayer: 512, maxRamGb: null, minFreeRamGb: null, memCapGb: 48 }
    expect(numbersError(ok)).toBeNull()
    expect(numbersError({ ...ok, steps: 0 })).toContain('Steps')
    expect(numbersError({ ...ok, steps: 201 })).toContain('Steps')
    expect(numbersError({ ...ok, timestepSamples: 9 })).toContain('Timestep')
    expect(numbersError({ ...ok, maxTokensPerLayer: 15 })).toContain('Tokens')
    expect(numbersError({ ...ok, maxTokensPerLayer: 4097 })).toContain('Tokens')
    expect(numbersError({ ...ok, memCapGb: 0 })).toContain('Memory')
    expect(numbersError({ ...ok, steps: 8.5 })).toContain('Steps')
  })

  it('names the first missing input', () => {
    const args = { source: 'a.safetensors', workflow, form: form() }
    expect(measureInputsReason(args)).toBeNull()
    expect(measureInputsReason({ ...args, source: null })).toBe('Pick a source file.')
    expect(measureInputsReason({ ...args, workflow: null })).toBe('Choose a workflow.')
    expect(measureInputsReason({ ...args, workflow: { ...workflow, error: 'bad' } })).toBe('Fix the workflow first.')
    expect(measureInputsReason({ ...args, workflow: { ...workflow, modelLoader: null } })).toContain('model loader')
    expect(measureInputsReason({ ...args, workflow: { ...workflow, promptInput: null } })).toContain('prompt node')
    expect(measureInputsReason({ ...args, form: form({ prompts: [''] }) })).toContain('prompt')
    expect(measureInputsReason({ ...args, form: form({ seedsText: 'x' }) })).toContain('Seeds')
    expect(measureInputsReason({ ...args, form: form({ steps: 0 }) })).toContain('Steps')
    expect(measureInputsReason({ ...args, form: form({ device: null }) })).toBe('Pick a device.')
  })

  it('builds the request from the form and the source, or null while incomplete', () => {
    const req = buildMeasureRequest('a.safetensors', form({ prompts: [' a cat '], seedsText: '3, 4' }), ['same-gpu'])
    expect(req).toMatchObject({
      source: 'a.safetensors',
      workflowPath: 'C:\\w.json',
      prompts: ['a cat'],
      seeds: [3, 4],
      steps: 8,
      timestepSamples: 4,
      maxTokensPerLayer: 512,
      benchmark: true,
      device: { kind: 'cpu' },
      memCapGb: 48,
      confirmed: ['same-gpu']
    })
    expect(buildMeasureRequest(null, form())).toBeNull()
    expect(buildMeasureRequest('a', form({ workflowPath: null }))).toBeNull()
    expect(buildMeasureRequest('a', form({ device: null }))).toBeNull()
    expect(buildMeasureRequest('a', form({ seedsText: '' }))).toBeNull()
  })

  it('the check key ignores confirmations only', () => {
    const a = buildMeasureRequest('a', form(), ['x'])
    const b = buildMeasureRequest('a', form(), [])
    const c = buildMeasureRequest('a', form({ steps: 9 }), [])
    expect(checkKey(a)).toBe(checkKey(b))
    expect(checkKey(a)).not.toBe(checkKey(c))
    expect(checkKey(null)).toBe('')
  })

  it('a saved request fills the form again (and back) without its confirmations', () => {
    const req = buildMeasureRequest('a', form({ prompts: ['p1', 'p2'], seedsText: '5', maxRamGb: 40, device: { kind: 'gpu', index: 1 } }), ['x']) as QuantMeasureRequest
    const f = formFromRequest(req)
    expect(f.prompts).toEqual(['p1', 'p2'])
    expect(f.seedsText).toBe('5')
    expect(f.device).toEqual({ kind: 'gpu', index: 1 })
    expect(buildMeasureRequest(req.source, f)).toEqual({ ...req, confirmed: [] })
    expect(formFromRequest({ ...req, prompts: [] }).prompts).toEqual([''])
  })
})

describe('measure start reason', () => {
  const clean: QuantMeasureCheck = { issues: [], extraFiles: [], workflowWarnings: [], runs: 1 }
  const base = { inputs: null, engine: null, busy: false, starting: false, checking: false, checkError: null, check: clean, confirmed: [] as string[] }
  it('goes through busy, starting, engine, inputs, check, block and confirm', () => {
    expect(measureStartReason(base)).toBeNull()
    expect(measureStartReason({ ...base, busy: true, engine: 'e', inputs: 'i' })).toContain('run is going')
    expect(measureStartReason({ ...base, starting: true, engine: 'e' })).toBe('Starting.')
    expect(measureStartReason({ ...base, engine: 'e', inputs: 'i' })).toBe('e')
    expect(measureStartReason({ ...base, inputs: 'Pick a device.' })).toBe('Pick a device.')
    expect(measureStartReason({ ...base, checking: true })).toBe('The check is running.')
    expect(measureStartReason({ ...base, checkError: 'boom' })).toBe('The check failed: boom')
    expect(measureStartReason({ ...base, check: null })).toBe('The check has not run yet.')
    const issues: QuantMeasureCheck = { ...clean, issues: [{ level: 'block', code: 'b', message: 'No GPU.' }] }
    expect(measureStartReason({ ...base, check: issues })).toBe('No GPU.')
    const confirm: QuantMeasureCheck = { ...clean, issues: [{ level: 'confirm', code: 'same-gpu', message: 'Same GPU.' }, { level: 'info', code: 'i', message: 'Fine.' }] }
    expect(measureStartReason({ ...base, check: confirm })).toContain('Tick')
    expect(measureStartReason({ ...base, check: confirm, confirmed: ['same-gpu'] })).toBeNull()
    expect(confirmCodes(confirm)).toEqual(['same-gpu'])
    expect(confirmCodes(null)).toEqual([])
  })
})

describe('measure run text', () => {
  const job = (over: Partial<QuantMeasureJob> = {}): QuantMeasureJob => ({
    id: 'm1',
    kind: 'measure',
    request: buildMeasureRequest('f/a.safetensors', { ...defaultMeasureForm(), workflowPath: 'w', prompts: ['p'], device: { kind: 'gpu', index: 0 } }) as QuantMeasureRequest,
    status: 'running',
    stage: 'calibrate',
    createdAt: 1,
    finishedAt: null,
    progress: null,
    error: null,
    runDir: null,
    captureBytes: null,
    reportId: null,
    ...over
  })

  it('says what each stage is doing', () => {
    expect(measureStageText(job({ stage: 'install' }))).toBe('Installing engine')
    expect(measureStageText(job({ stage: 'prepare' }))).toBe('Preparing')
    expect(measureStageText(job({ stage: 'calibrate', progress: { done: 1, total: 4 } }))).toBe('Calibrating run 2 of 4')
    expect(measureStageText(job({ stage: 'calibrate', progress: { done: 4, total: 4 } }))).toBe('Calibrating run 4 of 4')
    expect(measureStageText(job({ stage: 'calibrate' }))).toBe('Calibrating')
    expect(measureStageText(job({ stage: 'measure', progress: { done: 119, total: 480 } }))).toBe('Measuring layer 120 of 480')
    expect(measureStageText(job({ stage: 'measure' }))).toBe('Measuring')
  })

  it('progress is a fraction only while calibrating or measuring with a count', () => {
    expect(measureFraction(job({ stage: 'measure', progress: { done: 1, total: 4 } }))).toBe(0.25)
    expect(measureFraction(job({ stage: 'calibrate', progress: { done: 9, total: 4 } }))).toBe(1)
    expect(measureFraction(job({ stage: 'prepare', progress: { done: 1, total: 4 } }))).toBeNull()
    expect(measureFraction(job({ stage: 'measure', progress: { done: 0, total: 0 } }))).toBeNull()
  })

  it('keeps the newest state of each measurement, never replacing a finished one by a running one', () => {
    let jobs: QuantMeasureJob[] = []
    jobs = upsertMeasureJob(jobs, job({ id: 'a', createdAt: 1 }))
    jobs = upsertMeasureJob(jobs, job({ id: 'b', createdAt: 5 }))
    expect(jobs.map((j) => j.id)).toEqual(['b', 'a'])
    jobs = upsertMeasureJob(jobs, job({ id: 'a', createdAt: 1, status: 'done', finishedAt: 3 }))
    jobs = upsertMeasureJob(jobs, job({ id: 'a', createdAt: 1, status: 'running' }))
    expect(jobs.find((j) => j.id === 'a')?.status).toBe('done')
    expect(MEASURE_JOB_STATUS.error.tone).toBe('danger')
  })

  it('summarises a request with source, runs, steps and device', () => {
    expect(measureRequestSummary(job().request)).toBe('a, 1 calibration run, 8 steps, with speed, GPU 0')
  })
})

describe('quantize page changes for mixes', () => {
  const mix = { reportId: 'r', mixId: 'm', mixName: 'Mix 1', estimate: { bytes: 1, stepMs: null, sumRelMse: 0 } }

  it('labels a mix build "mix: <name>"', () => {
    expect(quantFormatLabel('mix', mix)).toBe('mix: Mix 1')
    expect(quantFormatLabel('mix', null)).toBe('mix')
    expect(quantFormatLabel('int8_convrot')).toBe('int8')
    expect(quantFormatLabel('nvfp4')).toBe('nvfp4')
    expect(quantRecipeSummary({ source: 'f/a.safetensors', format: 'mix', outputName: 'a_mix-1' }, mix)).toBe('a to mix: Mix 1, saved as a_mix-1')
  })

  const state = (over: Partial<QuantBlockState> = {}): QuantBlockState => ({
    probe: { ok: true, engineVersion: '1', engineCommit: null, installed: true, python: '3', torch: '2', cuda: false, comfyKitchen: null, safetensors: '1', lpips: null, problems: [], warnings: [] },
    probing: false,
    probeError: null,
    source: 'a.safetensors',
    info: { name: 'a.safetensors', sizeBytes: 1, inspect: null, quantizableLayers: 1, keptLayers: [], estimates: null, problems: [], warnings: [] },
    inspecting: false,
    inspectError: null,
    outputName: 'a_int8',
    jobs: [],
    starting: false,
    ...over
  })

  it('a running measurement stops a quick quantize, and the split reasons match the whole', () => {
    expect(quantBlockReason(state())).toBeNull()
    expect(quantBlockReason(state({ measureBusy: true }))).toBe('A measure run is going.')
    expect(engineBlockReason(state({ probe: null }))).toBe('The engine has not been checked yet.')
    expect(engineBlockReason(state())).toBeNull()
    expect(sourceBlockReason(state({ source: null }))).toBe('Pick a source file.')
    expect(sourceBlockReason(state())).toBeNull()
    expect(quantBlockReason(state({ source: null }))).toBe('Pick a source file.')
  })
})

describe('History additions', () => {
  const request = buildMeasureRequest('f/a.safetensors', { ...defaultMeasureForm(), workflowPath: 'w', prompts: ['p', 'q'], device: { kind: 'cpu' } }) as QuantMeasureRequest
  const measure = (over: Partial<QuantMeasureJob> = {}): HistoryEntry => ({
    kind: 'quantMeasure',
    job: {
      id: 'm1',
      kind: 'measure',
      request,
      status: 'done',
      stage: 'measure',
      createdAt: 1,
      finishedAt: 2,
      progress: null,
      error: null,
      runDir: null,
      captureBytes: null,
      reportId: 'r1',
      ...over
    }
  })
  const mixEntry = (): HistoryEntry => ({
    kind: 'quantize',
    job: {
      id: 'q1',
      kind: 'mix',
      mix: { reportId: 'r', mixId: 'm', mixName: 'Mix 1', estimate: { bytes: 1, stepMs: null, sumRelMse: 0 } },
      recipe: { source: 'f/a.safetensors', format: 'mix', outputName: 'a_mix-1' },
      status: 'done',
      stage: 'move',
      createdAt: 2,
      finishedAt: 3,
      progress: null,
      error: null,
      output: null,
      runDir: null
    }
  })

  it('a measurement entry is a Measure with its source, runs and status', () => {
    const e = measure()
    expect(entryReadable(e)).toBe(true)
    expect(entryKindLabel(e)).toBe('Measure')
    expect(entryStatus(e).label).toBe('Done')
    expect(entrySummary(e)).toBe('a, 2 calibration runs, done')
    expect(entryOutput(e)).toBeNull()
    expect(entrySummary(measure({ status: 'error' }))).toBe('a, 2 calibration runs, failed')
    expect(measureEntrySummary((measure() as Extract<HistoryEntry, { kind: 'quantMeasure' }>).job)).toBe('a, 2 calibration runs, done')
  })

  it('has a Measure filter that finds measurements by source name', () => {
    expect(HISTORY_FILTERS.find((f) => f.value === 'measure')?.label).toBe('Measure')
    const all = [measure(), mixEntry()]
    expect(filterEntries(all, 'measure', '')).toHaveLength(1)
    expect(filterEntries(all, 'quantize', '')).toHaveLength(1)
    expect(filterEntries(all, 'all', 'a.safetensors')).toHaveLength(2)
    expect(filterEntries(all, 'all', 'mix 1')).toHaveLength(1)
  })

  it('a mix build shows "mix: <name>", and Re-run is refused with where to go', () => {
    const e = mixEntry()
    expect(isMixBuild(e)).toBe(true)
    expect(isMixBuild(measure())).toBe(false)
    expect(entrySummary(e)).toBe('a to mix: Mix 1, saved as a_mix-1')
    expect(rerunBlockReason(e, { connected: true, merges: [], loraMerges: [] })).toBe('Build it again from the Mixes section.')
  })

  it('Re-run of a measurement waits for running quantize and measure runs', () => {
    const ctx = { connected: false, merges: [], loraMerges: [] }
    expect(rerunBlockReason(measure(), ctx)).toBeNull()
    expect(rerunBlockReason(measure(), { ...ctx, measures: [{ status: 'running' as const }] })).toContain('run is going')
    expect(rerunBlockReason(measure(), { ...ctx, quantizes: [{ status: 'running' as const }] })).toContain('run is going')
    const mixJob = (mixEntry() as Extract<HistoryEntry, { kind: 'quantize' }>).job
    const quick: HistoryEntry = { kind: 'quantize', job: { ...mixJob, kind: 'quick', recipe: { source: 'a', format: 'nvfp4', outputName: 'a_nvfp4' } } }
    expect(rerunBlockReason(quick, { ...ctx, measures: [{ status: 'running' as const }] })).toBe('A measure run is going.')
    expect(rerunBlockReason(quick, ctx)).toBeNull()
  })
})
