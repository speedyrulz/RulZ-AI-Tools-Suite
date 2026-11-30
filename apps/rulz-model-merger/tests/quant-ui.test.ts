import { describe, expect, it } from 'vitest'
import type { HistoryEntry } from '../src/shared/history'
import { DEFAULT_RECIPE, type MergeJob } from '../src/shared/merge'
import type { QuantJob, QuantProbe, QuantSourceInfo } from '../src/shared/quant'
import {
  LOG_MAX_CHARS,
  appendLog,
  buildQuantRecipe,
  defaultOutputName,
  diffusionRelName,
  estimateText,
  formatBytes,
  layerCountsText,
  mergeSnapshot,
  quantBlockReason,
  quantFraction,
  quantizeThisState,
  stageText,
  upsertQuantJob,
  validQuantName,
  type QuantBlockState
} from '../src/renderer/src/lib/quant'
import { entryKindLabel, entryOutput, entryStatus, entrySummary, filterEntries, rerunBlockReason } from '../src/renderer/src/lib/history'

const probe = (over: Partial<QuantProbe> = {}): QuantProbe => ({
  ok: true,
  engineVersion: '1',
  engineCommit: null,
  installed: true,
  python: '3.12',
  torch: '2.9',
  cuda: false,
  comfyKitchen: '0.2',
  safetensors: '0.6',
  lpips: null,
  systemdRun: false,
  problems: [],
  warnings: [],
  ...over
})
const info = (over: Partial<QuantSourceInfo> = {}): QuantSourceInfo => ({
  name: 'merged/a.safetensors',
  sizeBytes: 1000,
  inspect: null,
  quantizableLayers: 10,
  keptLayers: [],
  estimates: { int8_convrot: 520, nvfp4: 280 },
  problems: [],
  warnings: [],
  ...over
})
const ready = (over: Partial<QuantBlockState> = {}): QuantBlockState => ({
  probe: probe(),
  probing: false,
  probeError: null,
  source: 'merged/a.safetensors',
  info: info(),
  inspecting: false,
  inspectError: null,
  outputName: 'a_int8',
  jobs: [],
  starting: false,
  ...over
})
const job = (id: string, status: QuantJob['status'], createdAt = 1, over: Partial<QuantJob> = {}): QuantJob => ({
  id,
  kind: 'quick',
  recipe: { source: 'f/a.safetensors', format: 'int8_convrot', outputName: 'a_int8' },
  status,
  stage: 'build',
  createdAt,
  finishedAt: status === 'running' ? null : createdAt + 5,
  progress: null,
  error: null,
  output: null,
  runDir: null,
  ...over
})

describe('output name', () => {
  it('defaults to the source stem plus the format', () => {
    expect(defaultOutputName('merged/my model.safetensors', 'int8_convrot')).toBe('my model_int8')
    expect(defaultOutputName('x.safetensors', 'nvfp4')).toBe('x_nvfp4')
    expect(defaultOutputName('a/b/c.v2.safetensors', 'nvfp4')).toBe('c.v2_nvfp4')
  })
  it('cleans characters that merges do not allow', () => {
    expect(defaultOutputName('we(ird)@name.safetensors', 'int8_convrot')).toBe('we_ird_name_int8')
    expect(validQuantName(defaultOutputName('we(ird)@name.safetensors', 'nvfp4'))).toBe(true)
  })
  it('keeps a long default inside the limit', () => {
    const n = defaultOutputName(`${'x'.repeat(200)}.safetensors`, 'nvfp4')
    expect(n.length).toBeLessThanOrEqual(80)
    expect(n.endsWith('_nvfp4')).toBe(true)
  })
  it('validates like merges', () => {
    expect(validQuantName('ok name-1_2.3')).toBe(true)
    expect(validQuantName('')).toBe(false)
    expect(validQuantName('   ')).toBe(false)
    expect(validQuantName('a/b')).toBe(false)
    expect(validQuantName('x'.repeat(81))).toBe(false)
  })
  it('trims the name in the recipe', () => {
    expect(buildQuantRecipe('a.safetensors', 'nvfp4', ' out ')).toEqual({ source: 'a.safetensors', format: 'nvfp4', outputName: 'out' })
  })
})

describe('Quantize button reasons', () => {
  it('is free when everything is fine', () => {
    expect(quantBlockReason(ready())).toBeNull()
  })
  it('blocks while a run is going or starting', () => {
    expect(quantBlockReason(ready({ jobs: [{ status: 'running' }] }))).toContain('run is going')
    expect(quantBlockReason(ready({ jobs: [{ status: 'done' }, { status: 'error' }] }))).toBeNull()
    expect(quantBlockReason(ready({ starting: true }))).toBe('Starting.')
  })
  it('blocks when the engine is not ok, with its first problem', () => {
    expect(quantBlockReason(ready({ probe: probe({ ok: false, problems: ['torch is missing'] }) }))).toBe('torch is missing')
    expect(quantBlockReason(ready({ probe: probe({ ok: false }) }))).toBe('The engine is not ready.')
    expect(quantBlockReason(ready({ probe: null }))).toContain('not been checked')
    expect(quantBlockReason(ready({ probing: true }))).toContain('being checked')
    expect(quantBlockReason(ready({ probeError: 'wsl failed' }))).toContain('wsl failed')
  })
  it('blocks without a usable source', () => {
    expect(quantBlockReason(ready({ source: null, info: null }))).toBe('Pick a source file.')
    expect(quantBlockReason(ready({ inspecting: true, info: null }))).toContain('being read')
    expect(quantBlockReason(ready({ inspectError: 'bad header', info: null }))).toContain('bad header')
    expect(quantBlockReason(ready({ info: null }))).toContain('not been read')
    expect(quantBlockReason(ready({ info: info({ problems: ['already quantized'] }) }))).toContain('problems')
  })
  it('allows warnings but not a bad name', () => {
    expect(quantBlockReason(ready({ info: info({ warnings: ['careful'] }) }))).toBeNull()
    expect(quantBlockReason(ready({ outputName: 'a/b' }))).toContain('valid name')
    expect(quantBlockReason(ready({ outputName: '' }))).toContain('valid name')
  })
})

describe('run texts', () => {
  it('names the stage', () => {
    expect(stageText({ stage: 'install', progress: null })).toBe('Installing engine')
    expect(stageText({ stage: 'hash', progress: null })).toBe('Hashing the source')
    expect(stageText({ stage: 'build', progress: { done: 12, total: 1440 } })).toBe('Quantizing 12 of 1,440 layers')
    expect(stageText({ stage: 'build', progress: null })).toBe('Quantizing')
    expect(stageText({ stage: 'move', progress: null })).toBe('Moving into the models folder')
  })
  it('computes progress only for the build stage', () => {
    expect(quantFraction({ stage: 'build', progress: { done: 1, total: 4 } })).toBe(0.25)
    expect(quantFraction({ stage: 'build', progress: { done: 9, total: 4 } })).toBe(1)
    expect(quantFraction({ stage: 'build', progress: { done: 0, total: 0 } })).toBeNull()
    expect(quantFraction({ stage: 'hash', progress: { done: 1, total: 4 } })).toBeNull()
    expect(quantFraction({ stage: 'build', progress: null })).toBeNull()
  })
  it('formats sizes, savings and layer counts', () => {
    expect(formatBytes(1024 ** 3 * 6.3)).toBe('6.3 GiB')
    expect(formatBytes(5 * 1024 ** 2)).toBe('5 MiB')
    expect(formatBytes(null)).toBe('unknown')
    expect(estimateText(1024 ** 3 * 12, 1024 ** 3 * 6.2)).toBe('6.2 GiB (saves 48%)')
    expect(estimateText(null, 1024 ** 3)).toBe('1.0 GiB')
    expect(layerCountsText({ int8_convrot: 1440, bf16: 12, nvfp4: 0 })).toBe('int8 1,440, bf16 12')
  })
})

describe('jobs and log', () => {
  it('keeps jobs newest first and updates in place', () => {
    let jobs = upsertQuantJob([], job('a', 'done', 1))
    jobs = upsertQuantJob(jobs, job('b', 'running', 2))
    expect(jobs.map((j) => j.id)).toEqual(['b', 'a'])
    jobs = upsertQuantJob(jobs, job('b', 'done', 2))
    expect(jobs[0].status).toBe('done')
  })
  it('does not replace a finished job by a stale running one', () => {
    const jobs = upsertQuantJob([job('a', 'done', 1)], job('a', 'running', 1))
    expect(jobs[0].status).toBe('done')
  })
  it('appends log text and caps it at a line start', () => {
    expect(appendLog('a\n', 'b\n')).toBe('a\nb\n')
    const long = appendLog('x'.repeat(LOG_MAX_CHARS - 2) + '\n', 'second line\n')
    expect(long.length).toBeLessThanOrEqual(LOG_MAX_CHARS)
    expect(long.endsWith('second line\n')).toBe(true)
  })
  it('merges a fetched log with events seen meanwhile without doubling them', () => {
    expect(mergeSnapshot('a\nb\n', '')).toBe('a\nb\n')
    expect(mergeSnapshot('a\nb\n', 'b\n')).toBe('a\nb\n')
    expect(mergeSnapshot('a\n', 'b\n')).toBe('a\nb\n')
    // Live lines that were already in the snapshot when it was read are not added twice.
    expect(mergeSnapshot('a\nb\nc\n', 'b\nc\nd\n')).toBe('a\nb\nc\nd\n')
    expect(mergeSnapshot('a\nbc\n', 'c\nd\n')).toBe('a\nbc\nc\nd\n')
  })
})

describe('Quantize this (merge result)', () => {
  const output = (movedTo: string | null) => ({ relPath: 'diffusion_models/m_00001_.safetensors', wslPath: '/out/diffusion_models/m_00001_.safetensors', sizeBytes: 1, sidecarPath: null, verify: null, movedTo })
  const merge = (over: Partial<MergeJob> = {}, movedTo: string | null = '/home/u/ComfyUI/models/diffusion_models/merged/m.safetensors'): MergeJob => ({
    id: 'j',
    recipe: { ...DEFAULT_RECIPE, kind: 'diffusion', a: 'base/a.safetensors', b: 'b.safetensors' },
    status: 'done',
    serverUrl: 'x',
    own: true,
    promptId: null,
    createdAt: 1,
    finishedAt: 2,
    progress: null,
    output: output(movedTo),
    error: null,
    ...over
  })
  it('reads the name relative to diffusion_models', () => {
    expect(diffusionRelName('/home/u/ComfyUI/models/diffusion_models/merged/m.safetensors')).toBe('merged/m.safetensors')
    expect(diffusionRelName('/x/models/checkpoints/merged/m.safetensors')).toBeNull()
    expect(diffusionRelName(null)).toBeNull()
    expect(diffusionRelName('/a/diffusion_models/')).toBeNull()
  })
  it('shows an enabled button for a moved diffusion-model merge', () => {
    expect(quantizeThisState(merge(), null)).toEqual({ show: true, disabled: false, reason: null, name: 'merged/m.safetensors' })
  })
  it('disables it until the file is in the models folder', () => {
    const s = quantizeThisState(merge({}, null), null)
    expect(s).toMatchObject({ show: true, disabled: true, reason: 'Move it into models first.' })
  })
  it('hides it for unfinished merges and checkpoints', () => {
    expect(quantizeThisState(merge({ status: 'running' }), null).show).toBe(false)
    expect(quantizeThisState(merge({ status: 'error', output: null }), null).show).toBe(false)
    expect(quantizeThisState(merge({ recipe: { ...DEFAULT_RECIPE, kind: 'checkpoint', a: 'a.safetensors' } }), null).show).toBe(false)
  })
  it('hides it when source A of this merge is known to be quantized', () => {
    expect(quantizeThisState(merge(), { name: 'base/a.safetensors', quantized: true }).show).toBe(false)
    expect(quantizeThisState(merge(), { name: 'base/a.safetensors', quantized: false }).show).toBe(true)
    // the check on screen is for another A: it says nothing about this merge
    expect(quantizeThisState(merge(), { name: 'other.safetensors', quantized: true }).show).toBe(true)
  })
})

describe('history entries of kind quantize', () => {
  const done = job('q1', 'done', 5, {
    output: { wslPath: '/m/diffusion_models/quantized/a_int8.safetensors', modelName: 'quantized/a_int8.safetensors', sizeBytes: 3 * 1024 ** 3, layers: { int8_convrot: 10 }, sidecarPath: null }
  })
  const q = (j: QuantJob): HistoryEntry => ({ kind: 'quantize', job: j })
  it('labels, statuses and summarises', () => {
    expect(entryKindLabel(q(done))).toBe('Quantize')
    expect(entryStatus(q(done)).label).toBe('Done')
    expect(entryStatus(q(job('e', 'error'))).tone).toBe('danger')
    expect(entrySummary(q(done))).toBe('a to int8, saved as a_int8, 3.0 GiB')
    expect(entrySummary(q(job('r', 'running')))).toBe('a to int8, saved as a_int8')
    expect(entryOutput(q(done))).toBe('/m/diffusion_models/quantized/a_int8.safetensors')
    expect(entryOutput(q(job('r', 'running')))).toBeNull()
  })
  it('filters by the Quantize kind and searches names', () => {
    const merge: HistoryEntry = { kind: 'merge', job: { id: 'm', recipe: { ...DEFAULT_RECIPE, a: 'a.safetensors', b: 'b.safetensors' }, status: 'done', serverUrl: 'x', own: true, promptId: null, createdAt: 1, finishedAt: 2, progress: null, output: null, error: null } }
    const all = [merge, q(done)]
    expect(filterEntries(all, 'quantize', '').map((e) => e.kind)).toEqual(['quantize'])
    expect(filterEntries(all, 'all', 'int8')).toHaveLength(1)
    expect(filterEntries(all, 'merges', '').map((e) => e.kind)).toEqual(['merge'])
  })
  it('refuses Re-run while a run is going or the name is bad', () => {
    const ctx = { connected: false, merges: [], loraMerges: [], quantizes: [{ status: 'running' as const }] }
    expect(rerunBlockReason(q(done), ctx)).toContain('quantize run is going')
    expect(rerunBlockReason(q(done), { ...ctx, quantizes: [] })).toBeNull()
    expect(rerunBlockReason(q(job('b', 'done', 1, { recipe: { source: 's', format: 'nvfp4', outputName: 'a/b' } })), { ...ctx, quantizes: [] })).toContain('not valid')
  })
})
