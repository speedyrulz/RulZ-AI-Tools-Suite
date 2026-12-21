// Extract a LoRA, page logic: start reason, status, names, "from this merge", and History entries of kind 'extract'.
import { describe, expect, it } from 'vitest'
import { DEFAULT_EXTRACT_RECIPE, EXTRACT_RANK_MAX, EXTRACT_RANK_MIN, type ExtractCheck, type ExtractJob, type ExtractOutput, type ExtractRecipe } from '../src/shared/extract'
import type { HistoryEntry } from '../src/shared/history'
import { DEFAULT_RECIPE, type MergeJob, type MergeRecipe } from '../src/shared/merge'
import {
  QUANTIZED_NOTE,
  clampExtractRank,
  extractFraction,
  extractFromMergeState,
  extractKey,
  extractProgressLabel,
  extractRecipeSummary,
  extractStartReason,
  extractStatusView,
  extractVerifyView,
  keptText,
  movedModelName,
  parentFolder,
  resultCounts,
  suggestExtractName,
  upsertExtractJob,
  validExtractName,
  validExtractRank,
  type ExtractStartState
} from '../src/renderer/src/lib/extract'
import {
  HISTORY_FILTERS,
  entryKindLabel,
  entryOutput,
  entryReadable,
  entryStatus,
  entrySummary,
  filterEntries,
  rerunBlockReason
} from '../src/renderer/src/lib/history'

const recipe = (over: Partial<ExtractRecipe> = {}): ExtractRecipe => ({ ...DEFAULT_EXTRACT_RECIPE, a: 'base.safetensors', b: 'tuned/model.safetensors', ...over })
const okCheck: Pick<ExtractCheck, 'problems'> = { problems: [] }
const state = (over: Partial<ExtractStartState> = {}): ExtractStartState => {
  const r = over.recipe ?? recipe()
  return { recipe: r, jobs: [], check: okCheck, checkKey: extractKey(r), checking: false, checkError: null, starting: false, ...over }
}
const output = (over: Partial<ExtractOutput> = {}): ExtractOutput => ({
  wslPath: 'C:\\models\\loras\\extracted\\x.safetensors',
  loraName: 'extracted/x.safetensors',
  sizeBytes: 100 * 1024 ** 2,
  layers: 120,
  diffs: 4,
  unchanged: 10,
  unmatched: 2,
  unmatchedSample: ['a.weight', 'b.weight'],
  kept: { overall: 0.934, min: 0.712, minLayer: 'blocks.3.attn.to_q' },
  quantized: false,
  verify: { ok: true, message: 'File checked: 120 layers.' },
  sidecarPath: null,
  ...over
})
const job = (id: string, status: ExtractJob['status'], createdAt = 1, over: Partial<ExtractJob> = {}): ExtractJob => ({
  id,
  recipe: recipe(),
  status,
  createdAt,
  finishedAt: status === 'running' || status === 'saving' ? null : createdAt + 1,
  progress: null,
  error: null,
  output: null,
  ...over
})

describe('extract start reason', () => {
  it('is null when everything is in order', () => {
    expect(extractStartReason(state())).toBeNull()
  })
  it('names the missing model first', () => {
    expect(extractStartReason(state({ recipe: recipe({ a: '', b: '' }) }))).toBe('Choose the base model (A).')
    expect(extractStartReason(state({ recipe: recipe({ b: '' }) }))).toBe('Choose the changed model (B).')
  })
  it('refuses the same file twice', () => {
    expect(extractStartReason(state({ recipe: recipe({ a: 'x.safetensors', b: 'x.safetensors' }) }))).toMatch(/same file/)
  })
  it('refuses a rank outside the contract limits and a bad name', () => {
    expect(extractStartReason(state({ recipe: recipe({ rank: EXTRACT_RANK_MAX + 1 }) }))).toMatch(/whole number from 1 to 512/)
    expect(extractStartReason(state({ recipe: recipe({ rank: 0 }) }))).toMatch(/whole number/)
    expect(extractStartReason(state({ recipe: recipe({ rank: 12.5 }) }))).toMatch(/whole number/)
    expect(extractStartReason(state({ recipe: recipe({ outputName: 'a/b' }) }))).toBe('Give the output a valid name.')
    expect(extractStartReason(state({ recipe: recipe({ outputName: 'x'.repeat(121) }) }))).toBe('Give the output a valid name.')
  })
  it('waits for the check and says when it failed or never ran', () => {
    expect(extractStartReason(state({ checking: true }))).toMatch(/still being checked/)
    expect(extractStartReason(state({ checkError: 'no models folder' }))).toContain('no models folder')
    expect(extractStartReason(state({ check: null, checkKey: null }))).toMatch(/not been checked/)
  })
  it('does not accept a check made for other files or another rank', () => {
    const r = recipe()
    expect(extractStartReason(state({ recipe: r, checkKey: extractKey({ ...r, b: 'other.safetensors' }) }))).toMatch(/not been checked/)
    expect(extractStartReason(state({ recipe: r, checkKey: extractKey({ ...r, rank: 64 }) }))).toMatch(/not been checked/)
    expect(extractStartReason(state({ recipe: r, checkKey: extractKey({ ...r, kind: 'checkpoint' }) }))).toMatch(/not been checked/)
  })
  it('says the first problem of the check, and how many more there are', () => {
    expect(extractStartReason(state({ check: { problems: ['B has no layers in common with A.'] } }))).toBe('B has no layers in common with A.')
    expect(extractStartReason(state({ check: { problems: ['First.', 'Second.', 'Third.'] } }))).toBe('First. (and 2 more in the check)')
  })
  it('a running or starting extract blocks first', () => {
    expect(extractStartReason(state({ jobs: [{ status: 'running' }], recipe: recipe({ a: '' }) }))).toMatch(/is running/)
    expect(extractStartReason(state({ jobs: [{ status: 'saving' }] }))).toMatch(/is running/)
    expect(extractStartReason(state({ jobs: [{ status: 'done' }, { status: 'error' }, { status: 'cancelled' }] }))).toBeNull()
    expect(extractStartReason(state({ starting: true }))).toBe('Starting.')
  })
})

describe('rank and names', () => {
  it('uses the contract limits', () => {
    expect(validExtractRank(EXTRACT_RANK_MIN)).toBe(true)
    expect(validExtractRank(EXTRACT_RANK_MAX)).toBe(true)
    expect(validExtractRank(EXTRACT_RANK_MIN - 1)).toBe(false)
    expect(validExtractRank(Number.NaN)).toBe(false)
    expect(clampExtractRank(1000)).toBe(EXTRACT_RANK_MAX)
    expect(clampExtractRank(-3)).toBe(EXTRACT_RANK_MIN)
    expect(clampExtractRank(12.6)).toBe(13)
    expect(clampExtractRank(Number.NaN)).toBe(EXTRACT_RANK_MIN)
  })
  it('accepts the merge name rule up to 120 characters', () => {
    expect(validExtractName('my lora_v1.2-x')).toBe(true)
    expect(validExtractName('x'.repeat(120))).toBe(true)
    expect(validExtractName('x'.repeat(121))).toBe(false)
    expect(validExtractName('')).toBe(false)
    expect(validExtractName('a+b')).toBe(false)
    for (const n of ['---', '...', '.x', ' .x']) expect(validExtractName(n)).toBe(false)
  })
  it('suggests a name from B and the rank', () => {
    expect(suggestExtractName({ b: '', rank: 32 })).toBe('extracted-lora')
    expect(suggestExtractName({ b: 'tuned/my model+x.safetensors', rank: 64 })).toBe('my model_x_lora_r64')
    expect(validExtractName(suggestExtractName({ b: 'q'.repeat(300) + '.safetensors', rank: 8 }))).toBe(true)
  })
  it('a key differs for every question', () => {
    const r = recipe()
    const keys = new Set([extractKey(r), extractKey({ ...r, a: 'z' }), extractKey({ ...r, b: 'z' }), extractKey({ ...r, rank: 33 }), extractKey({ ...r, kind: 'checkpoint' })])
    expect(keys.size).toBe(5)
    const renamed = { ...r, outputName: 'other' }
    expect(extractKey(r)).toBe(extractKey(renamed))
  })
})

describe('jobs', () => {
  it('keeps a finished job when an older running event arrives late', () => {
    const done = job('a', 'done', 1)
    expect(upsertExtractJob([done], job('a', 'running', 1))[0].status).toBe('done')
    expect(upsertExtractJob([job('a', 'running', 1)], done)[0].status).toBe('done')
  })
  it('lists the newest first', () => {
    const list = upsertExtractJob(upsertExtractJob([], job('old', 'done', 1)), job('new', 'running', 5))
    expect(list.map((j) => j.id)).toEqual(['new', 'old'])
  })
  it('has no progress while the models are opened', () => {
    expect(extractFraction(null)).toBeNull()
    expect(extractProgressLabel(job('a', 'running'))).toBe('Opening the models')
    expect(extractProgressLabel(job('a', 'running', 1, { progress: { done: 3, total: 12 } }))).toBe('Layers')
    expect(extractFraction({ done: 3, total: 12 })).toBe(0.25)
    expect(extractProgressLabel(job('a', 'saving', 1, { progress: { done: 12, total: 12 } }))).toBe('Saving the LoRA')
  })
  it('does not show a failed file check as a success', () => {
    expect(extractStatusView(job('a', 'done', 1, { output: output() })).label).toBe('Done')
    const bad = extractStatusView(job('a', 'done', 1, { output: output({ verify: { ok: false, message: 'a layer is missing' } }) }))
    expect(bad).toEqual({ label: 'Check failed', tone: 'danger', busy: false })
    expect(extractStatusView(job('a', 'error')).tone).toBe('danger')
    expect(extractStatusView(job('a', 'running')).busy).toBe(true)
    const v = extractVerifyView(output({ verify: { ok: false, message: 'a layer is missing' } }))
    expect(v?.ok).toBe(false)
    expect(v?.text).toContain('a layer is missing')
    expect(v?.text).toMatch(/failed/)
    expect(extractVerifyView(output())?.ok).toBe(true)
  })
})

describe('result text', () => {
  it('reports the kept share overall and for the lowest layer', () => {
    expect(keptText(output().kept)).toBe('Kept 93.4% of the change overall. The lowest layer keeps 71.2% (blocks.3.attn.to_q).')
    expect(keptText(null)).toBeNull()
    expect(keptText({ overall: 1.0000001, min: -0.0000001, minLayer: '' })).toBe('Kept 100.0% of the change overall. The lowest layer keeps 0.0%.')
  })
  it('explains the rounding noise of quantized files', () => {
    expect(QUANTIZED_NOTE).toMatch(/rounding noise/)
    expect(QUANTIZED_NOTE).toMatch(/counts as change/)
    expect(QUANTIZED_NOTE).toMatch(/still be a good LoRA/)
  })
  it('lists the counts and the folder', () => {
    expect(resultCounts(output())).toEqual([
      { label: 'Layers saved', value: '120' },
      { label: 'Biases and 1-D weights', value: '4' },
      { label: 'Unchanged, left out', value: '10' },
      { label: 'Only in one model, left out', value: '2' }
    ])
    expect(parentFolder('C:\\models\\loras\\extracted\\x.safetensors')).toBe('C:\\models\\loras\\extracted')
    // the folder keeps the separators of the path it came from
    expect(parentFolder('C:/models/loras/x.safetensors')).toBe('C:/models/loras')
    expect(parentFolder('C:\\x.safetensors')).toBe('C:\\')
    expect(parentFolder('x.safetensors')).toBe('')
    expect(parentFolder(null)).toBe('')
  })
  it('summarises the recipe as B minus A', () => {
    expect(extractRecipeSummary(recipe({ rank: 16 }))).toBe('model − base, rank 16')
    expect(extractRecipeSummary(recipe({ kind: 'checkpoint' }))).toContain('checkpoint')
  })
})

describe('Extract a LoRA from this merge', () => {
  const mergeRecipe = (over: Partial<MergeRecipe> = {}): MergeRecipe => ({ ...DEFAULT_RECIPE, a: 'flux/base.safetensors', b: 'tuned.safetensors', ...over })
  const merge = (over: Partial<MergeJob> = {}, rec: Partial<MergeRecipe> = {}, movedTo: string | null = '/mnt/c/ComfyUI/models/diffusion_models/merged/out_00001_.safetensors'): MergeJob => ({
    id: 'm1',
    recipe: mergeRecipe(rec),
    status: 'done',
    serverUrl: 'x',
    own: true,
    promptId: null,
    createdAt: 1,
    finishedAt: 2,
    progress: null,
    output: { relPath: 'diffusion_models/out_00001_.safetensors', wslPath: 'D:\\out\\out_00001_.safetensors', sizeBytes: 1, sidecarPath: null, verify: null, movedTo },
    error: null,
    ...over
  })
  it('fills A with the merge A and B with the file in the models folder', () => {
    expect(extractFromMergeState(merge())).toEqual({
      show: true,
      disabled: false,
      reason: null,
      recipe: { kind: 'diffusion', a: 'flux/base.safetensors', b: 'merged/out_00001_.safetensors' }
    })
  })
  it('works for a bake, which has no model B', () => {
    const s = extractFromMergeState(merge({}, { mode: 'bake', b: '' }))
    expect(s).toMatchObject({ show: true, disabled: false })
    expect(s.show && s.recipe?.a).toBe('flux/base.safetensors')
  })
  it('uses the checkpoints folder for a checkpoint merge', () => {
    const s = extractFromMergeState(merge({}, { kind: 'checkpoint' }, 'D:\\ComfyUI\\models\\checkpoints\\merged\\c.safetensors'))
    expect(s.show && s.recipe).toEqual({ kind: 'checkpoint', a: 'flux/base.safetensors', b: 'merged/c.safetensors' })
  })
  it('is off, with the reason, until the file is in the models folder', () => {
    expect(extractFromMergeState(merge({}, {}, null))).toEqual({ show: true, disabled: true, reason: 'Move it into models first.', recipe: null })
    const wrong = extractFromMergeState(merge({}, {}, '/mnt/c/ComfyUI/output/c.safetensors'))
    expect(wrong).toMatchObject({ show: true, disabled: true })
    expect(extractFromMergeState(merge({ own: false }))).toMatchObject({ show: true, disabled: true })
  })
  it('is not shown for a merge that did not finish', () => {
    expect(extractFromMergeState(merge({ status: 'running' }))).toEqual({ show: false })
    expect(extractFromMergeState(merge({ status: 'error', output: null }))).toEqual({ show: false })
    expect(extractFromMergeState(merge({ output: null }))).toEqual({ show: false })
  })
  it('reads the model name the way extract:models lists it', () => {
    expect(movedModelName('/m/diffusion_models/merged/a.safetensors')).toBe('merged/a.safetensors')
    // models/diffusion_models is a link to another drive.
    expect(movedModelName('/mnt/d/Weights/merged/a-2.safetensors')).toBe('merged/a-2.safetensors')
    expect(movedModelName('/m/diffusion_models/merged/')).toBeNull()
    expect(movedModelName('/m/diffusion_models/a.safetensors')).toBeNull()
    expect(movedModelName(null)).toBeNull()
  })
})

describe('History entries of kind extract', () => {
  const e = (j: ExtractJob): HistoryEntry => ({ kind: 'extract', job: j })
  const done = job('x1', 'done', 5, { output: output() })

  it('has its own label, filter and status', () => {
    expect(entryKindLabel(e(done))).toBe('Extract')
    expect(HISTORY_FILTERS.find((f) => f.value === 'extracts')?.label).toBe('Extracts')
    expect(entryStatus(e(done)).label).toBe('Done')
    expect(entryStatus(e(job('x2', 'done', 1, { output: output({ verify: { ok: false, message: 'bad' } }) }))).tone).toBe('danger')
    expect(entryStatus(e(job('x3', 'cancelled'))).label).toBe('Cancelled')
  })
  it('summarises the recipe and names the saved file', () => {
    expect(entrySummary(e(done))).toBe('model − base, rank 32')
    expect(entryOutput(e(done))).toBe('C:\\models\\loras\\extracted\\x.safetensors')
    expect(entryOutput(e(job('x4', 'error')))).toBeNull()
  })
  it('is found by its filter and by the names in it', () => {
    const merge = { kind: 'merge', job: { id: 'm', recipe: { ...DEFAULT_RECIPE, a: 'q.safetensors', b: 'r.safetensors' }, status: 'done', createdAt: 1, finishedAt: 2, output: null } } as unknown as HistoryEntry
    const list = [e(done), merge]
    expect(filterEntries(list, 'extracts', '')).toEqual([e(done)])
    expect(filterEntries(list, 'merges', '')).toEqual([merge])
    expect(filterEntries(list, 'all', 'tuned base')).toEqual([e(done)])
    expect(filterEntries(list, 'all', 'x.safetensors')).toEqual([e(done)])
  })
  it('re-run follows the same rules as the other kinds', () => {
    const ctx = { connected: false, merges: [], loraMerges: [] }
    // No ComfyUI connection is needed.
    expect(rerunBlockReason(e(done), ctx)).toBeNull()
    expect(rerunBlockReason(e(done), { ...ctx, extracts: [{ status: 'running' }] })).toMatch(/is running/)
    expect(rerunBlockReason(e(done), { ...ctx, extracts: [{ status: 'done' }] })).toBeNull()
    expect(rerunBlockReason(e(job('x5', 'done', 1, { recipe: recipe({ outputName: 'a/b' }) })), ctx)).toMatch(/not valid/)
  })
  it('does not throw on a broken entry', () => {
    const bad = [{ kind: 'extract', job: { id: 'z' } }, { kind: 'extract', job: { id: 'z', recipe: {}, output: {} } }] as unknown as HistoryEntry[]
    for (const b of bad) {
      expect(entryReadable(b)).toBe(true)
      expect(() => {
        entryKindLabel(b)
        entryStatus(b)
        entrySummary(b)
        entryOutput(b)
        filterEntries([b], 'all', 'x')
      }).not.toThrow()
    }
    expect(entryStatus(bad[0]).label).toBe('Unknown')
  })
})
