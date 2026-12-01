import { describe, expect, it } from 'vitest'
import type { HistoryEntry } from '../src/shared/history'
import type { GridJob } from '../src/shared/grid'
import { DEFAULT_RECIPE } from '../src/shared/merge'
import type { QuantVerifyCheck, QuantVerifyJob, QuantVerifyModelStats, QuantVerifyResult, QuantVerifySample } from '../src/shared/quant'
import { columnValueUnavailable } from '../src/renderer/src/lib/grid'
import {
  buildVerifyRequest,
  defaultVerifyForm,
  defaultVerifyId,
  parseVerifySeeds,
  scoreText,
  stepTimeText,
  upsertVerifyJob,
  verifyCellTitle,
  verifyCheckKey,
  verifyColumns,
  verifyConfirmCodes,
  verifyFormFromRequest,
  verifyFraction,
  verifyInputsReason,
  verifyMissingFiles,
  verifyPickerLabel,
  verifyRequestSummary,
  verifySampleFile,
  verifySampleScores,
  verifyScoresLine,
  verifyStageText,
  verifyStartReason,
  verifySummaryRows,
  viewableVerifications,
  type VerifyForm
} from '../src/renderer/src/lib/quantVerify'
import { entryKindLabel, entryOutput, entryStatus, entrySummary, filterEntries, rerunBlockReason, verifyEntrySummary } from '../src/renderer/src/lib/history'

const stats = (label: string, over: Partial<QuantVerifyModelStats> = {}): QuantVerifyModelStats => ({
  label,
  bytes: 2 * 1024 ** 3,
  stepMs: 850,
  peakVramBytes: null,
  samplingVramBytes: 3 * 1024 ** 3,
  offloadedBytes: null,
  meanSsim: null,
  meanLpips: null,
  ...over
})
const sample = (seed: number, over: Partial<QuantVerifySample> = {}): QuantVerifySample => ({
  seed,
  prompt: 'a red fox in the snow',
  original: `o${seed}.png`,
  target: `t${seed}.png`,
  reference: `r${seed}.png`,
  ssim: 0.9,
  lpips: 0.1,
  referenceSsim: 0.95,
  referenceLpips: 0.05,
  ...over
})
const result = (over: Partial<QuantVerifyResult> = {}): QuantVerifyResult => ({
  original: stats('bf16'),
  reference: stats('int8_convrot', { meanSsim: 0.95, meanLpips: 0.05 }),
  target: stats('nvfp4', { meanSsim: 0.9123, meanLpips: 0.1, stepMs: 1500, bytes: 1024 ** 3 }),
  samples: [sample(11), sample(12)],
  notes: [],
  ...over
})
const vjob = (id: string, status: QuantVerifyJob['status'], createdAt = 1, over: Partial<QuantVerifyJob> = {}): QuantVerifyJob => ({
  id,
  kind: 'verify',
  request: {
    target: 'quantized/x_nvfp4.safetensors',
    workflowPath: 'C:\\w\\flow.json',
    prompts: ['a red fox'],
    seeds: [11, 12],
    steps: 8,
    referenceInt8: true,
    device: { kind: 'gpu', index: 1 },
    maxRamGb: null,
    minFreeRamGb: null,
    memCapGb: 48,
    confirmed: []
  },
  source: 'm/x.safetensors',
  targetLabel: 'nvfp4',
  status,
  stage: 'render',
  createdAt,
  finishedAt: status === 'running' ? null : createdAt + 5,
  progress: null,
  error: null,
  runDir: null,
  referenceBytes: null,
  result: status === 'done' ? result() : null,
  ...over
})

const wf = { error: null, modelLoader: {}, promptInput: {} }
const form = (over: Partial<VerifyForm> = {}): VerifyForm => ({ ...defaultVerifyForm(), workflowPath: 'C:\\w\\flow.json', prompts: ['fox'], device: { kind: 'cpu' }, ...over })
const check = (over: Partial<QuantVerifyCheck> = {}): QuantVerifyCheck => ({ issues: [], source: 'm/x.safetensors', targetLabel: 'nvfp4', extraFiles: [], workflowWarnings: [], images: 6, ...over })

describe('verify form and request', () => {
  it('starts with the contract defaults and no device', () => {
    const f = defaultVerifyForm()
    expect([f.seedsText, f.steps, f.referenceInt8, f.device, f.memCapGb]).toEqual(['11, 12, 13', 8, true, null, 48])
  })

  it('parses seeds and rejects bad lists', () => {
    expect(parseVerifySeeds('1, 2 3')).toEqual([1, 2, 3])
    expect(parseVerifySeeds('')).toBeNull()
    expect(parseVerifySeeds('1.5')).toBeNull()
    expect(parseVerifySeeds('1,2,3,4,5,6,7,8,9')).toBeNull()
  })

  it('names the first missing input', () => {
    const base = { target: 'quantized/x.safetensors', workflow: wf, form: form() }
    expect(verifyInputsReason({ ...base, target: null })).toBe('Pick a quantized file.')
    expect(verifyInputsReason({ ...base, workflow: null })).toBe('Choose a workflow.')
    expect(verifyInputsReason({ ...base, workflow: { ...wf, modelLoader: null } })).toContain('model loader')
    expect(verifyInputsReason({ ...base, form: form({ prompts: [' '] }) })).toContain('prompt')
    expect(verifyInputsReason({ ...base, form: form({ seedsText: 'x' }) })).toContain('Seeds')
    expect(verifyInputsReason({ ...base, form: form({ steps: 0 }) })).toContain('Steps')
    expect(verifyInputsReason({ ...base, form: form({ device: null }) })).toBe('Pick a device.')
    expect(verifyInputsReason(base)).toBeNull()
  })

  it('builds the request with trimmed prompts and the given confirmations', () => {
    const req = buildVerifyRequest('quantized/x.safetensors', form({ prompts: [' fox '], seedsText: '5, 6' }), ['c1'])
    expect(req).toMatchObject({ target: 'quantized/x.safetensors', prompts: ['fox'], seeds: [5, 6], steps: 8, referenceInt8: true, confirmed: ['c1'] })
    expect(buildVerifyRequest(null, form())).toBeNull()
    expect(buildVerifyRequest('x', form({ device: null }))).toBeNull()
  })

  it('the check key ignores confirmations and round-trips through a request', () => {
    const req = buildVerifyRequest('x', form())!
    expect(verifyCheckKey({ ...req, confirmed: ['a'] })).toBe(verifyCheckKey(req))
    expect(verifyCheckKey({ ...req, steps: 9 })).not.toBe(verifyCheckKey(req))
    expect(verifyFormFromRequest(req)).toEqual(form())
  })
})

describe('verify start gating', () => {
  const base = { inputs: null, engine: null, busy: false, starting: false, checking: false, checkError: null, check: check(), confirmed: [] as string[] }
  it('orders the reasons', () => {
    expect(verifyStartReason({ ...base, busy: true, engine: 'e' })).toContain('run is going')
    expect(verifyStartReason({ ...base, engine: 'engine reason', inputs: 'i' })).toBe('engine reason')
    expect(verifyStartReason({ ...base, inputs: 'Pick a device.' })).toBe('Pick a device.')
    expect(verifyStartReason({ ...base, checking: true })).toBe('The check is running.')
    expect(verifyStartReason({ ...base, checkError: 'boom' })).toContain('boom')
    expect(verifyStartReason({ ...base, check: null })).toBe('The check has not run yet.')
    expect(verifyStartReason(base)).toBeNull()
  })

  it('a block stops it and a confirm needs its tick', () => {
    const blocked = check({ issues: [{ level: 'block', code: 'b', message: 'No recipe file.' }] })
    expect(verifyStartReason({ ...base, check: blocked })).toBe('No recipe file.')
    const ask = check({ issues: [{ level: 'confirm', code: 'c1', message: 'Slow on CPU.' }] })
    expect(verifyStartReason({ ...base, check: ask })).toContain('Tick the boxes')
    expect(verifyStartReason({ ...base, check: ask, confirmed: ['c1'] })).toBeNull()
    expect(verifyConfirmCodes(ask)).toEqual(['c1'])
  })
})

describe('verify job text and progress', () => {
  it('words each stage', () => {
    const j = (stage: QuantVerifyJob['stage'], progress: QuantVerifyJob['progress']) => ({ stage, progress })
    expect(verifyStageText(j('install', null))).toBe('Installing engine')
    expect(verifyStageText(j('prepare', null))).toBe('Preparing')
    expect(verifyStageText(j('reference', { done: 3, total: 10 }))).toBe('Building the all-int8 reference: layer 4 of 10')
    expect(verifyStageText(j('render', { done: 9, total: 9 }))).toBe('Rendering image 9 of 9')
    expect(verifyStageText(j('score', null))).toBe('Scoring')
    expect(verifyFraction(j('render', { done: 3, total: 6 }))).toBe(0.5)
    expect(verifyFraction(j('score', { done: 1, total: 1 }))).toBeNull()
  })

  it('upsert keeps the newest state and a finished job is not replaced by a running one', () => {
    let jobs = upsertVerifyJob([], vjob('a', 'running', 1))
    jobs = upsertVerifyJob(jobs, vjob('b', 'running', 2))
    expect(jobs.map((j) => j.id)).toEqual(['b', 'a'])
    jobs = upsertVerifyJob(jobs, vjob('a', 'done', 1))
    jobs = upsertVerifyJob(jobs, vjob('a', 'running', 1))
    expect(jobs.find((j) => j.id === 'a')?.status).toBe('done')
  })

  it('summarises a request', () => {
    expect(verifyRequestSummary(vjob('a', 'done').request)).toBe('x_nvfp4, 2 seeds, 8 steps, with all-int8 reference, GPU 1')
    expect(verifyRequestSummary(null)).toBe('')
  })
})

describe('verify numbers', () => {
  it('shows a dash for missing numbers', () => {
    expect(scoreText(0.98765)).toBe('0.988')
    expect(scoreText(null)).toBe('\u2014')
    expect(stepTimeText(842)).toBe('842 ms')
    expect(stepTimeText(1500)).toBe('1.50 s')
    expect(stepTimeText(null)).toBe('\u2014')
  })

  it('has a row per model, Original first and the reference only when built', () => {
    const rows = verifySummaryRows(result())
    expect(rows.map((r) => r.name)).toEqual(['Original', 'All-int8', 'Target'])
    expect(rows[2]).toMatchObject({ size: '1.0 GiB', stepTime: '1.50 s', vram: '3.0 GiB', ssim: '0.912', lpips: '0.100' })
    expect(rows[0].ssim).toBe('\u2014')
    expect(verifySummaryRows(result({ reference: null })).map((r) => r.name)).toEqual(['Original', 'Target'])
    expect(verifySummaryRows(null)).toEqual([])
  })
})

describe('verify results page helpers', () => {
  it('lists columns and finds each image and its scores', () => {
    const r = result()
    expect(verifyColumns(r).map((c) => c.key)).toEqual(['original', 'reference', 'target'])
    expect(verifyColumns(result({ reference: null })).map((c) => c.key)).toEqual(['original', 'target'])
    expect(verifySampleFile(r.samples[0], 'target')).toBe('t11.png')
    expect(verifySampleFile(sample(1, { reference: null }), 'reference')).toBeNull()
    expect(verifySampleScores(r.samples[0], 'original')).toBeNull()
    expect(verifySampleScores(r.samples[0], 'reference')).toEqual({ ssim: 0.95, lpips: 0.05 })
    expect(verifyScoresLine({ ssim: 0.9, lpips: null })).toBe('SSIM 0.900')
    expect(verifyScoresLine({ ssim: 0.9, lpips: 0.1 })).toBe('SSIM 0.900, LPIPS 0.100')
    expect(verifyCellTitle(r, 2, 1)).toBe('Target, Seed 12: a red fox in the snow')
  })

  it('lists only finished verifications, newest first, and falls back to the newest', () => {
    const jobs = [vjob('a', 'done', 1), vjob('b', 'running', 5), vjob('c', 'done', 3), vjob('d', 'error', 4)]
    expect(viewableVerifications(jobs).map((j) => j.id)).toEqual(['c', 'a'])
    expect(defaultVerifyId(jobs, 'a')).toBe('a')
    expect(defaultVerifyId(jobs, 'b')).toBe('c')
    expect(defaultVerifyId([], null)).toBeNull()
    expect(verifyPickerLabel(vjob('a', 'done'))).toContain('x_nvfp4 (nvfp4)')
  })

  it('finds the images that are not cached yet', () => {
    const j = vjob('a', 'done')
    expect(verifyMissingFiles(j, {})).toHaveLength(6)
    expect(verifyMissingFiles(j, { 'a/o11.png': 'data:' })).toHaveLength(5)
  })
})

describe('verify history entries', () => {
  const entry = (j: QuantVerifyJob): HistoryEntry => ({ kind: 'quantVerify', job: j })
  it('labels, statuses, summaries and the filter', () => {
    const done = entry(vjob('a', 'done'))
    expect(entryKindLabel(done)).toBe('Verify')
    expect(entryStatus(done).label).toBe('Done')
    expect(entryStatus(entry(vjob('b', 'error'))).tone).toBe('danger')
    expect(entrySummary(done)).toBe('x_nvfp4 (nvfp4), 2 seeds, done, mean SSIM 0.912')
    expect(verifyEntrySummary(vjob('c', 'running'))).toBe('x_nvfp4 (nvfp4), 2 seeds, running')
    expect(entryOutput(done)).toBeNull()
    const list = [done, { kind: 'quantize', job: { id: 'q' } } as unknown as HistoryEntry]
    expect(filterEntries(list, 'verify', '').map((e) => e.kind)).toEqual(['quantVerify'])
    expect(filterEntries(list, 'all', 'nvfp4')).toHaveLength(1)
  })

  it('Re-run is refused while a run is going', () => {
    const e: HistoryEntry = { kind: 'quantVerify', job: vjob('a', 'done') }
    const ctx = { connected: true, merges: [], loraMerges: [] }
    expect(rerunBlockReason(e, ctx)).toBeNull()
    expect(rerunBlockReason(e, { ...ctx, verifies: [{ status: 'running' }] })).toContain('run is going')
    expect(rerunBlockReason(e, { ...ctx, quantizes: [{ status: 'running' }] })).toContain('run is going')
  })
})

describe('model file sweeps in History and Results', () => {
  const grid = (): GridJob => ({
    id: 'g',
    request: {
      recipe: { ...DEFAULT_RECIPE, a: 'f/alpha.safetensors' },
      axis: { kind: 'modelFile', loraIndex: null, values: [0, 1], models: ['f/alpha.safetensors', 'quantized/alpha_int8.safetensors'] },
      prompts: ['cat'],
      seed: 1,
      templatePath: 'T'
    },
    templateName: 'flow.json',
    status: 'done',
    serverUrl: 'x',
    own: true,
    createdAt: 1,
    finishedAt: null,
    cells: [],
    progress: null,
    error: null
  })
  it('the History summary says Model file and lists the file stems', () => {
    const s = entrySummary({ kind: 'grid', job: grid() })
    expect(s).toContain('Model file (2 files)')
    expect(s).toContain('alpha, alpha_int8')
    expect(s).not.toContain('LoRA strength')
  })

  it('Save this mix is unavailable with a reason for model file grids only', () => {
    expect(columnValueUnavailable(grid())).toContain('model files')
    const ratio = grid()
    ratio.request.axis = { kind: 'ratio', loraIndex: null, values: [0, 1] }
    expect(columnValueUnavailable(ratio)).toBeNull()
  })
})
