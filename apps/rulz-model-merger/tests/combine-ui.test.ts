// Combine fine-tunes, page logic: start reason, names, numbers, status, summaries, and History and Queue entries of kind 'combine'.
import { describe, expect, it } from 'vitest'
import {
  COMBINE_DROP_MAX,
  COMBINE_KEEP_MIN,
  COMBINE_MAX_TUNES,
  COMBINE_SEED_MAX,
  DEFAULT_COMBINE_RECIPE,
  combineMemoryProblem,
  combineNonFiniteWarning,
  type CombineCheck,
  type CombineJob,
  type CombineOutput,
  type CombineRecipe
} from '../src/shared/combine'
import type { HistoryEntry } from '../src/shared/history'
import {
  COMBINE_JOB_STATUS,
  addTune,
  clampCombineSeed,
  clampCombineWeight,
  combineCanCheck,
  combineCounts,
  combineFraction,
  combineKey,
  combineProgressCount,
  combineProgressLabel,
  combineQueueReason,
  combineRecipeSummary,
  combineSourcesKey,
  combineStartReason,
  combineStatusView,
  dropFromPercent,
  keepFromPercent,
  newCombineSeed,
  normalizeCombineRecipe,
  percentFromShare,
  removeTune,
  setTune,
  suggestCombineName,
  upsertCombineJob,
  validCombineDrop,
  validCombineKeep,
  validCombineName,
  validCombineSeed,
  validCombineWeight,
  type CombineStartState
} from '../src/renderer/src/lib/combine'
import { extractStartReason } from '../src/renderer/src/lib/extract'
import { DEFAULT_EXTRACT_RECIPE } from '../src/shared/extract'
import { diffStartReason } from '../src/renderer/src/lib/diffmap'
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

const recipe = (over: Partial<CombineRecipe> = {}): CombineRecipe => ({
  ...DEFAULT_COMBINE_RECIPE,
  a: 'base.safetensors',
  tunes: [
    { name: 'tuned/one.safetensors', weight: 1 },
    { name: 'tuned/two.safetensors', weight: 0.5 }
  ],
  outputName: 'combined',
  ...over
})
const okCheck: Pick<CombineCheck, 'problems'> = { problems: [] }
const state = (over: Partial<CombineStartState> = {}): CombineStartState => {
  const r = over.recipe ?? recipe()
  return { recipe: r, jobs: [], otherRunning: null, check: okCheck, checkKey: combineKey(r), checking: false, checkError: null, starting: false, ...over }
}
const output = (over: Partial<CombineOutput> = {}): CombineOutput => ({
  wslPath: '/mnt/c/models/diffusion_models/merged/x.safetensors',
  modelName: 'merged/x.safetensors',
  sizeBytes: 6 * 1024 ** 3,
  combined: 300,
  single: 40,
  unchanged: 12,
  copied: 5,
  verify: { ok: true, message: 'File checked: 40 layers.' },
  sidecarPath: null,
  ...over
})
const job = (id: string, status: CombineJob['status'], createdAt = 1, over: Partial<CombineJob> = {}): CombineJob => ({
  id,
  recipe: recipe(),
  status,
  createdAt,
  finishedAt: status === 'running' || status === 'checking' || status === 'saving' ? null : createdAt + 1,
  progress: null,
  error: null,
  output: null,
  ...over
})

describe('combine start reason', () => {
  it('is null when everything is in order', () => {
    expect(combineStartReason(state())).toBeNull()
  })
  it('names the missing base model, then the missing fine-tune', () => {
    expect(combineStartReason(state({ recipe: recipe({ a: '' }) }))).toBe('Choose the base model (A).')
    const second = recipe({ tunes: [{ name: 'x.safetensors', weight: 1 }, { name: '', weight: 1 }] })
    expect(combineStartReason(state({ recipe: second }))).toBe('Choose fine-tune 2, or remove it.')
    expect(combineStartReason(state({ recipe: recipe({ tunes: [{ name: 'x.safetensors', weight: 1 }] }) }))).toBe('Add at least 2 fine-tunes.')
    const six = recipe({ tunes: Array.from({ length: COMBINE_MAX_TUNES + 1 }, (_, i) => ({ name: `t${i}.safetensors`, weight: 1 })) })
    expect(combineStartReason(state({ recipe: six }))).toMatch(/at most 5/)
  })
  it('refuses a file used twice, also as the base model', () => {
    const base = recipe({ tunes: [{ name: 'base.safetensors', weight: 1 }, { name: 'b.safetensors', weight: 1 }] })
    expect(combineStartReason(state({ recipe: base }))).toBe('Fine-tune 1 is the base model. Choose a different file.')
    const twice = recipe({ tunes: [{ name: 'b.safetensors', weight: 1 }, { name: 'c.safetensors', weight: 1 }, { name: 'b.safetensors', weight: 1 }] })
    expect(combineStartReason(state({ recipe: twice }))).toMatch(/Fine-tunes 1 and 3 are the same file/)
  })
  it('refuses weights, Keep, Drop and seed outside the contract limits', () => {
    const w = (weight: number): CombineRecipe => recipe({ tunes: [{ name: 'a1.safetensors', weight: 1 }, { name: 'a2.safetensors', weight }] })
    expect(combineStartReason(state({ recipe: w(0) }))).toMatch(/weight of fine-tune 2/)
    expect(combineStartReason(state({ recipe: w(2.01) }))).toMatch(/weight of fine-tune 2/)
    expect(combineStartReason(state({ recipe: w(Number.NaN) }))).toMatch(/weight of fine-tune 2/)
    expect(combineStartReason(state({ recipe: w(2) }))).toBeNull()
    expect(combineStartReason(state({ recipe: recipe({ keep: 0.005 }) }))).toMatch(/Keep must be from 1% to 100%/)
    expect(combineStartReason(state({ recipe: recipe({ keep: 1.2 }) }))).toMatch(/Keep must be/)
    // A setting of the other method does not matter.
    expect(combineStartReason(state({ recipe: recipe({ drop: 0.99, seed: -1 }) }))).toBeNull()
    const dare = (over: Partial<CombineRecipe>): CombineRecipe => recipe({ method: 'dare', ...over })
    expect(combineStartReason(state({ recipe: dare({ drop: 0.96 }) }))).toMatch(/Drop must be from 0% to 95%/)
    expect(combineStartReason(state({ recipe: dare({ seed: 1.5 }) }))).toMatch(/seed must be a whole number from 0 to 4294967295/)
    expect(combineStartReason(state({ recipe: dare({ seed: COMBINE_SEED_MAX + 1 }) }))).toMatch(/seed/)
    expect(combineStartReason(state({ recipe: dare({ drop: 0, seed: COMBINE_SEED_MAX }) }))).toBeNull()
  })
  it('refuses a bad output name', () => {
    expect(combineStartReason(state({ recipe: recipe({ outputName: 'a/b' }) }))).toBe('Give the output a valid name.')
    expect(combineStartReason(state({ recipe: recipe({ outputName: 'x'.repeat(121) }) }))).toBe('Give the output a valid name.')
    expect(validCombineName('my model_v1.2')).toBe(true)
    expect(validCombineName('.hidden')).toBe(false)
  })
  it('waits for the check and says when it failed or never ran', () => {
    expect(combineStartReason(state({ checking: true }))).toMatch(/still being checked/)
    expect(combineStartReason(state({ checkError: 'no WSL' }))).toContain('no WSL')
    expect(combineStartReason(state({ check: null, checkKey: null }))).toMatch(/not been checked/)
  })
  it('does not accept a check made for another question', () => {
    const r = recipe()
    const other: CombineRecipe[] = [
      { ...r, a: 'z' },
      { ...r, tunes: [r.tunes[0], { ...r.tunes[1], name: 'other' }] },
      { ...r, tunes: [r.tunes[0], { ...r.tunes[1], weight: 0.6 }] },
      { ...r, keep: 0.3 },
      { ...r, method: 'dare' },
      { ...r, kind: 'checkpoint' },
      { ...r, kind: 'checkpoint', textEncoder: 'a' }
    ]
    for (const o of other) expect(combineStartReason(state({ recipe: r, checkKey: combineKey(o) }))).toMatch(/not been checked/)
  })
  it('says the first problem of the check, and how many more there are', () => {
    expect(combineStartReason(state({ check: { problems: ['Fine-tune 2 has other layers than A.'] } }))).toBe('Fine-tune 2 has other layers than A.')
    expect(combineStartReason(state({ check: { problems: ['First.', 'Second.', 'Third.'] } }))).toBe('First. (and 2 more in the check)')
  })
  it('a running combine, extract or comparison blocks first; a finished one does not', () => {
    const empty = recipe({ a: '' })
    for (const status of ['running', 'checking', 'saving'] as const) expect(combineStartReason(state({ jobs: [{ status }], recipe: empty }))).toMatch(/combine is running/)
    expect(combineStartReason(state({ jobs: [{ status: 'done' }, { status: 'error' }, { status: 'cancelled' }] }))).toBeNull()
    expect(combineStartReason(state({ otherRunning: 'extract' }))).toBe('An extract is running. Wait for it or cancel it.')
    expect(combineStartReason(state({ otherRunning: 'compare' }))).toBe('A comparison is running. Wait for it or cancel it.')
    expect(combineStartReason(state({ starting: true }))).toBe('Starting.')
  })
})

describe('combine queue reason', () => {
  const GIB = 1024 ** 3
  it('too little memory right now does not stop it; other problems, and a missing check, do', () => {
    const memory = combineMemoryProblem(30 * GIB, 10 * GIB)
    const base = state({ jobs: [{ status: 'running' }], otherRunning: 'extract', starting: true })
    const tight = { problems: [memory], ramNeededBytes: 30 * GIB, ramFreeBytes: 10 * GIB }
    expect(combineStartReason({ ...base, check: tight })).toMatch(/combine is running/)
    expect(combineQueueReason({ ...base, check: tight })).toBeNull()
    expect(combineQueueReason({ ...base, check: { ...tight, problems: ['Model A was not found.', memory] } })).toBe('Model A was not found.')
    expect(combineQueueReason({ ...base, check: { problems: [memory] } })).toBe(memory)
    expect(combineQueueReason({ ...base, check: null })).toBe('The files have not been checked yet.')
    expect(combineQueueReason({ ...base, recipe: recipe({ a: '' }), check: null })).toBe('Choose the base model (A).')
  })
})

describe('numbers', () => {
  it('uses the contract limits', () => {
    expect(validCombineKeep(COMBINE_KEEP_MIN)).toBe(true)
    expect(validCombineKeep(1)).toBe(true)
    expect(validCombineKeep(0)).toBe(false)
    expect(validCombineKeep(Number.NaN)).toBe(false)
    expect(validCombineDrop(0)).toBe(true)
    expect(validCombineDrop(COMBINE_DROP_MAX)).toBe(true)
    expect(validCombineDrop(0.951)).toBe(false)
    expect(validCombineSeed(0)).toBe(true)
    expect(validCombineSeed(COMBINE_SEED_MAX)).toBe(true)
    expect(validCombineSeed(COMBINE_SEED_MAX + 1)).toBe(false)
    expect(validCombineSeed(-1)).toBe(false)
    expect(validCombineSeed(2.5)).toBe(false)
    expect(validCombineWeight(0.05)).toBe(true)
    expect(validCombineWeight(0)).toBe(false)
  })
  it('turns typed percentages into shares without float noise', () => {
    expect(keepFromPercent(20)).toBe(0.2)
    expect(keepFromPercent(12.5)).toBe(0.125)
    expect(keepFromPercent(0)).toBe(COMBINE_KEEP_MIN)
    expect(keepFromPercent(250)).toBe(1)
    expect(dropFromPercent(50)).toBe(0.5)
    expect(dropFromPercent(95)).toBe(0.95)
    expect(dropFromPercent(99)).toBe(COMBINE_DROP_MAX)
    expect(dropFromPercent(-4)).toBe(0)
    expect(percentFromShare(0.2)).toBe(20)
    expect(percentFromShare(0.125)).toBe(12.5)
    for (let p = 1; p <= 100; p++) expect(percentFromShare(keepFromPercent(p))).toBe(p)
  })
  it('keeps a seed a whole number inside 0..2^32-1, and the random one too', () => {
    expect(clampCombineSeed(-5)).toBe(0)
    expect(clampCombineSeed(12.6)).toBe(13)
    expect(clampCombineSeed(2 ** 40)).toBe(COMBINE_SEED_MAX)
    expect(clampCombineSeed(Number.NaN)).toBe(0)
    // Two decimals, as the box shows them.
    expect([0.123, 0.35, 9, 0, Number.NaN].map(clampCombineWeight)).toEqual([0.12, 0.35, 2, 0.05, 1])
    expect(newCombineSeed(() => 0)).toBe(0)
    expect(newCombineSeed(() => 0.9999999999999999)).toBe(COMBINE_SEED_MAX)
    expect(validCombineSeed(newCombineSeed())).toBe(true)
  })
})

describe('the list of fine-tunes', () => {
  it('adds up to five, removes down to two, and edits one row', () => {
    let t = recipe().tunes
    t = addTune(addTune(addTune(t)))
    expect(t).toHaveLength(5)
    expect(t[4]).toEqual({ name: '', weight: 1 })
    expect(addTune(t)).toBe(t)
    expect(removeTune(t, 0)).toHaveLength(4)
    const two = recipe().tunes
    expect(removeTune(two, 0)).toBe(two)
    expect(removeTune(t, 9)).toBe(t)
    expect(setTune(two, 1, { weight: 0.7 })[1]).toEqual({ name: 'tuned/two.safetensors', weight: 0.7 })
    expect(setTune(two, 5, { weight: 0.7 })).toBe(two)
  })
})

describe('keys and checks', () => {
  it('a key differs for every question, but not for the name or for a setting the method does not use', () => {
    const r = recipe()
    const keys = new Set([
      combineKey(r),
      combineKey({ ...r, a: 'z' }),
      combineKey({ ...r, kind: 'checkpoint' }),
      combineKey({ ...r, keep: 0.3 }),
      combineKey({ ...r, method: 'dare' }),
      combineKey({ ...r, tunes: [r.tunes[0]] })
    ])
    expect(keys.size).toBe(6)
    expect(combineKey({ ...r, outputName: 'other' })).toBe(combineKey(r))
    expect(combineKey({ ...r, drop: 0.9, seed: 5 })).toBe(combineKey(r))
    expect(combineKey({ ...r, textEncoder: 'a' })).toBe(combineKey(r))
    const d = recipe({ method: 'dare' })
    expect(combineKey({ ...d, keep: 0.9 })).toBe(combineKey(d))
    expect(combineKey({ ...d, seed: 9 })).not.toBe(combineKey(d))
    const c = recipe({ kind: 'checkpoint' })
    expect(combineKey({ ...c, textEncoder: 'a' })).not.toBe(combineKey(c))
  })
  it('the sources key only names the files', () => {
    const r = recipe()
    const numbers = { ...r, keep: 0.5, method: 'dare' as const, tunes: r.tunes.map((t) => ({ ...t, weight: 2 })) }
    expect(combineSourcesKey(r)).toBe(combineSourcesKey(numbers))
    expect(combineSourcesKey(r)).not.toBe(combineSourcesKey({ ...r, a: 'q' }))
    expect(combineSourcesKey(r)).not.toBe(combineSourcesKey({ ...r, tunes: [...r.tunes, { name: '', weight: 1 }] }))
  })
  it('asks only with a base model, a fine-tune, no file twice and valid numbers', () => {
    expect(combineCanCheck(recipe())).toBe(true)
    // A fine-tune that is not chosen yet does not stop the check.
    expect(combineCanCheck(recipe({ tunes: [{ name: 'x.safetensors', weight: 1 }, { name: '', weight: 1 }] }))).toBe(true)
    expect(combineCanCheck(recipe({ a: '' }))).toBe(false)
    expect(combineCanCheck(recipe({ tunes: [{ name: '', weight: 1 }, { name: '', weight: 1 }] }))).toBe(false)
    expect(combineCanCheck(recipe({ tunes: [{ name: 'base.safetensors', weight: 1 }, { name: 'x', weight: 1 }] }))).toBe(false)
    expect(combineCanCheck(recipe({ keep: 5 }))).toBe(false)
    expect(combineCanCheck(recipe({ method: 'dare', seed: -3 }))).toBe(false)
  })
})

describe('names and summaries', () => {
  it('warns about the layers of a fine-tune that hold no numbers, by its file and their names', () => {
    expect(combineNonFiniteWarning({ tune: 2, file: 'sdxl/tuned.safetensors', layers: ['te.layers.11.weight'] })).toBe(
      "Fine-tune 2 (sdxl/tuned.safetensors) has a layer whose values are all not numbers (NaN or infinity): te.layers.11.weight. It was taken as no change for that fine-tune, so the result has the base model's values there for its share."
    )
    const many = combineNonFiniteWarning({ tune: 1, file: 'a.safetensors', layers: Array.from({ length: 10 }, (_, i) => `l${i}`) })
    expect(many).toContain('has 10 layers whose values')
    expect(many).toContain('l0, l1, l2, l3, l4, l5, l6, l7 and 2 more. They were taken as no change')
  })
  it('suggests a name from the base model and the method', () => {
    expect(suggestCombineName({ a: '', method: 'ties' })).toBe('combined-model')
    expect(suggestCombineName({ a: 'flux/my base+x.safetensors', method: 'dare' })).toBe('my base_x_dare')
    expect(validCombineName(suggestCombineName({ a: 'q'.repeat(300) + '.safetensors', method: 'ties' }))).toBe(true)
  })
  it('summarises the recipe for TIES and DARE', () => {
    expect(combineRecipeSummary(recipe())).toBe('TIES of one × 1, two × 0.5 on base, keep 20%')
    expect(combineRecipeSummary(recipe({ method: 'dare', drop: 0.5, seed: 77 }))).toBe('DARE of one × 1, two × 0.5 on base, drop 50%, seed 77')
    expect(combineRecipeSummary(recipe({ kind: 'checkpoint', textEncoder: 'a' }))).toContain("text encoder kept from the base model")
    expect(combineRecipeSummary(recipe({ kind: 'checkpoint' }))).toContain('text encoder combined too')
  })
  it('says what the plan did with the text encoder when combining it was asked, and keeps the old wording without it', () => {
    const r = recipe({ kind: 'checkpoint' })
    const kept = { textEncoder: { result: 'kept' as const, reason: 'x.position_ids is stored as F16 in the base model and as I64 in fine-tune 1' } }
    expect(combineRecipeSummary(r, kept)).toContain('text encoder kept from the base model (x.position_ids is stored as F16 in the base model and as I64 in fine-tune 1)')
    expect(combineRecipeSummary(r, kept)).not.toContain('combined too')
    expect(combineRecipeSummary(r, { textEncoder: { result: 'kept', reason: null } })).toMatch(/text encoder kept from the base model$/)
    expect(combineRecipeSummary(r, { textEncoder: { result: 'combined', reason: null } })).toContain('text encoder combined too')
    // An entry of an older version has no such field.
    expect(combineRecipeSummary(r, {})).toContain('text encoder combined too')
    expect(combineRecipeSummary(r, null)).toContain('text encoder combined too')
    // The recipe's own choice to keep the base model's is not "although asked".
    expect(combineRecipeSummary(recipe({ kind: 'checkpoint', textEncoder: 'a' }), kept)).toMatch(/text encoder kept from the base model$/)
    expect(combineRecipeSummary(recipe(), kept)).toBe(combineRecipeSummary(recipe()))
  })
  it('the history entry shows it too', () => {
    const j = job('c9', 'done', 5, { recipe: recipe({ kind: 'checkpoint' }), output: output({ textEncoder: { result: 'kept', reason: 'why' } }) })
    expect(entrySummary({ kind: 'combine', job: j })).toContain('text encoder kept from the base model (why)')
    expect(entrySummary({ kind: 'combine', job: { ...j, output: output() } })).toContain('text encoder combined too')
  })
  it('does not throw on a damaged recipe', () => {
    for (const bad of [null, undefined, 5, {}, { tunes: 'x' }, { tunes: [null, 3, {}] }, { method: 'dare', seed: 'a', drop: null }]) {
      expect(() => combineRecipeSummary(bad as never)).not.toThrow()
    }
    expect(combineRecipeSummary(null as never)).toBe('')
  })
  it('reads a damaged recipe into the form without changing numbers that are only out of range', () => {
    const fixed = normalizeCombineRecipe({ kind: 'weird', a: 5, tunes: [{ name: 'x', weight: 'heavy' }], method: 'both', keep: 'a', drop: 7, seed: null, textEncoder: 1, outputName: null })
    expect(fixed).toEqual({
      kind: 'diffusion',
      a: '',
      tunes: [
        { name: 'x', weight: 1 },
        { name: '', weight: 1 }
      ],
      method: 'ties',
      keep: DEFAULT_COMBINE_RECIPE.keep,
      drop: 7,
      seed: 0,
      textEncoder: 'combine',
      outputName: DEFAULT_COMBINE_RECIPE.outputName
    })
    expect(normalizeCombineRecipe(null).tunes).toHaveLength(2)
    expect(normalizeCombineRecipe(recipe({ method: 'dare', seed: 9 }))).toEqual(recipe({ method: 'dare', seed: 9 }))
    expect(normalizeCombineRecipe({ ...recipe(), tunes: Array.from({ length: 7 }, () => ({ name: 'n', weight: 3 })) }).tunes).toHaveLength(7)
  })
})

describe('jobs', () => {
  it('keeps a finished job when an older running event arrives late', () => {
    const done = job('a', 'done', 1)
    expect(upsertCombineJob([done], job('a', 'running', 1))[0].status).toBe('done')
    expect(upsertCombineJob([done], job('a', 'checking', 1))[0].status).toBe('done')
    expect(upsertCombineJob([job('a', 'running', 1)], done)[0].status).toBe('done')
  })
  it('lists the newest first', () => {
    const list = upsertCombineJob(upsertCombineJob([], job('old', 'done', 1)), job('new', 'running', 5))
    expect(list.map((j) => j.id)).toEqual(['new', 'old'])
  })
  it('words the progress for each phase', () => {
    expect(combineProgressLabel(job('a', 'running'))).toBe('Opening the models')
    expect(combineFraction(job('a', 'running'))).toBeNull()
    expect(combineProgressCount(job('a', 'running'))).toBeNull()
    const written = job('a', 'running', 1, { progress: { done: 3 * 1024 ** 3, total: 12 * 1024 ** 3 } })
    expect(combineProgressLabel(written)).toBe('Writing the model')
    expect(combineFraction(written)).toBe(0.25)
    expect(combineProgressCount(written)).toBe('3.0 GiB / 12.0 GiB')
    const checking = job('a', 'checking', 1, { progress: { done: 4, total: 16 } })
    expect(combineProgressLabel(checking)).toBe('Checking the saved file')
    expect(combineProgressCount(checking)).toBe('4 / 16 layers')
    expect(combineFraction(checking)).toBe(0.25)
    const saving = job('a', 'saving', 1, { progress: { done: 16, total: 16 } })
    expect(combineProgressLabel(saving)).toBe('Moving the model into the models folder')
    expect(combineFraction(saving)).toBeNull()
    expect(combineProgressCount(saving)).toBeNull()
  })
  it('does not show a failed file check as a success', () => {
    expect(combineStatusView(job('a', 'done', 1, { output: output() })).label).toBe('Done')
    expect(combineStatusView(job('a', 'done', 1, { output: output({ verify: { ok: false, message: 'a layer differs' } }) }))).toEqual({ label: 'Check failed', tone: 'danger', busy: false })
    expect(combineStatusView(job('a', 'error')).tone).toBe('danger')
    for (const s of ['running', 'checking', 'saving'] as const) expect(COMBINE_JOB_STATUS[s].busy).toBe(true)
    expect(combineStatusView({ status: 'weird' as never, output: null }).label).toBe('Unknown')
  })
  it('lists the counts of a finished combine', () => {
    expect(combineCounts(output())).toEqual([
      { label: 'Layers combined', value: '300' },
      { label: 'Taken whole from one fine-tune', value: '40' },
      { label: 'Unchanged', value: '12' },
      { label: 'Copied from the base model', value: '5' }
    ])
  })
})

describe('the other halves know about a running combine', () => {
  it('extract and comparison buttons say so', () => {
    const r = { ...DEFAULT_EXTRACT_RECIPE, a: 'a', b: 'b' }
    const s = { recipe: r, jobs: [], check: { problems: [] }, checkKey: null, checking: false, checkError: null, starting: false }
    expect(extractStartReason({ ...s, combineRunning: true })).toBe('A combine is running. Wait for it or cancel it.')
    expect(extractStartReason(s)).not.toMatch(/combine/)
    const d = { recipe: { kind: 'diffusion' as const, a: 'a', b: 'b' }, otherRunning: true, running: false, starting: false, check: null, checkKey: null, checking: false, checkError: null }
    expect(diffStartReason(d)).toBe('An extract is running. Wait for it or cancel it.')
    expect(diffStartReason({ ...d, otherKind: 'combine' })).toBe('A combine is running. Wait for it or cancel it.')
  })
})

describe('History entries of kind combine', () => {
  const e = (j: CombineJob): HistoryEntry => ({ kind: 'combine', job: j })
  const done = job('c1', 'done', 5, { output: output() })

  it('is labelled Combine and sits under the Merges filter', () => {
    expect(entryKindLabel(e(done))).toBe('Combine')
    expect(HISTORY_FILTERS.find((f) => f.value === 'merges')?.label).toBe('Merges')
    expect(entryStatus(e(done)).label).toBe('Done')
    expect(entryStatus(e(job('c2', 'done', 1, { output: output({ verify: { ok: false, message: 'bad' } }) }))).tone).toBe('danger')
    expect(entryStatus(e(job('c3', 'cancelled'))).label).toBe('Cancelled')
    expect(entryStatus(e(job('c4', 'checking'))).busy).toBe(true)
  })
  it('summarises the recipe and names the saved file', () => {
    expect(entrySummary(e(done))).toBe('TIES of one × 1, two × 0.5 on base, keep 20%')
    expect(entryOutput(e(done))).toBe('/mnt/c/models/diffusion_models/merged/x.safetensors')
    expect(entryOutput(e(job('c5', 'error')))).toBeNull()
  })
  it('is found under Merges and All, and by the names in it', () => {
    const merge = { kind: 'merge', job: { id: 'm', recipe: { a: 'q.safetensors', b: 'r.safetensors', loras: [], mode: 'weighted', ratio: 0.5, outputName: 'm' }, status: 'done', createdAt: 1, finishedAt: 2, output: null } } as unknown as HistoryEntry
    const list = [e(done), merge]
    expect(filterEntries(list, 'merges', '')).toEqual([e(done), merge])
    expect(filterEntries(list, 'extracts', '')).toEqual([])
    expect(filterEntries(list, 'all', 'tuned two base')).toEqual([e(done)])
    expect(filterEntries(list, 'all', 'x.safetensors')).toEqual([e(done)])
    expect(filterEntries(list, 'all', 'combine')).toEqual([e(done)])
  })
  it('re-run follows the same rules as extracts, and does not need ComfyUI', () => {
    const ctx = { connected: false, merges: [], loraMerges: [] }
    expect(rerunBlockReason(e(done), ctx)).toBeNull()
    expect(rerunBlockReason(e(done), { ...ctx, combines: [{ status: 'running' }] })).toMatch(/combine is running/)
    expect(rerunBlockReason(e(done), { ...ctx, combines: [{ status: 'checking' }] })).toMatch(/combine is running/)
    expect(rerunBlockReason(e(done), { ...ctx, combines: [{ status: 'done' }] })).toBeNull()
    expect(rerunBlockReason(e(done), { ...ctx, extracts: [{ status: 'running' }] })).toMatch(/extract is running/)
    expect(rerunBlockReason(e(job('c6', 'done', 1, { recipe: recipe({ outputName: 'a/b' }) })), ctx)).toMatch(/not valid/)
    // An extract waits for a combine too.
    const extract = { kind: 'extract', job: { id: 'x', recipe: { ...DEFAULT_EXTRACT_RECIPE, outputName: 'ok' }, status: 'done' } } as unknown as HistoryEntry
    expect(rerunBlockReason(extract, { ...ctx, combines: [{ status: 'running' }] })).toMatch(/combine is running/)
  })
  it('does not throw on a broken entry', () => {
    const bad = [
      { kind: 'combine', job: { id: 'z' } },
      { kind: 'combine', job: { id: 'z', recipe: {}, output: {} } },
      { kind: 'combine', job: { id: 'z', recipe: { tunes: 'x', a: 3 }, output: { verify: null } } }
    ] as unknown as HistoryEntry[]
    for (const b of bad) {
      expect(entryReadable(b)).toBe(true)
      expect(() => {
        entryKindLabel(b)
        entryStatus(b)
        entrySummary(b)
        entryOutput(b)
        filterEntries([b], 'all', 'x')
        rerunBlockReason(b, { connected: true, merges: [], loraMerges: [] })
      }).not.toThrow()
    }
    expect(entryStatus(bad[0]).label).toBe('Unknown')
  })
})
