import type { CheckpointGroup, Job, LoraInfo, ServerConfig, ServerStatus, TestStatus } from '@shared/types'
import { describe, expect, it } from 'vitest'
import { FAKE_LORAS, FAKE_RECIPES, sampleSettings } from '@renderer/dev/fakeStudio'
import {
  DEFAULT_STRENGTHS,
  availableAxisKinds,
  axisUnavailable,
  buildAxis,
  buildSpec,
  checkpointBase,
  defaultCard,
  defaultTestName,
  effectiveCard,
  estimateSeconds,
  formatEstimate,
  groupFit,
  measuredSecondsPerPicture,
  needsConfirm,
  newAxisDraft,
  newTestSeed,
  parseNumberList,
  parsePromptLines,
  promptSetProblem,
  savedPromptSetId,
  runBlocker,
  testProgress,
  toggleFile,
  visibleGroups,
  type AxisDraft,
  type SpecInput
} from '@renderer/lib/test-spec'

const krea = FAKE_RECIPES[0]
const styleLora = { file: 'krea2/example_style.safetensors', strength: 0.8, triggers: ['examplestyle'] }
const baseWithLora = sampleSettings(krea, 7, 'a lighthouse', [styleLora])
const baseNoLora = sampleSettings(krea, 7, 'a lighthouse')
const NOW = new Date(2026, 11, 10, 12, 0, 0)

const input = (patch: Partial<SpecInput> = {}): SpecInput => ({
  mode: 'strength',
  base: baseWithLora,
  strength: { slot: 0, values: [...DEFAULT_STRENGTHS] },
  checkpoints: { slot: 0, files: [], includeNone: false },
  xy: { x: null, y: null },
  prompts: [],
  seeds: [7],
  gpu: 'launcher:test-5060',
  name: null,
  loras: FAKE_LORAS,
  recipes: FAKE_RECIPES,
  now: NOW,
  ...patch
})

describe('number lists', () => {
  it('reads commas, spaces and semicolons, drops junk and repeats, and clamps', () => {
    expect(parseNumberList('0, 0.5  1;1 abc 9', { min: 0, max: 2 })).toEqual([0, 0.5, 1, 2])
    expect(parseNumberList('4.6 5', { integer: true })).toEqual([5])
  })
  it('splits prompt lines and checks a prompt set', () => {
    expect(parsePromptLines('one\n\n  two  \r\nthree')).toEqual(['one', 'two', 'three'])
    expect(promptSetProblem('', ['a'])).toMatch(/name/)
    expect(promptSetProblem('x', [])).toMatch(/at least one/)
    expect(promptSetProblem('x', Array.from({ length: 51 }, () => 'a'))).toMatch(/50/)
    expect(promptSetProblem('x', ['a'.repeat(4001)])).toMatch(/4000/)
    expect(promptSetProblem('x', ['a'])).toBeNull()
  })
})

describe('strength sweep spec', () => {
  it('makes a loraStrength axis with the six usual strengths and a default name', () => {
    const r = buildSpec(input())
    if (!('spec' in r)) throw new Error(r.error)
    expect(r.spec.x).toEqual({ kind: 'loraStrength', loraIndex: 0, values: [0, 0.25, 0.5, 0.75, 1, 1.25] })
    expect(r.spec.y).toBeUndefined()
    expect(r.spec.prompts).toBeUndefined()
    expect(r.spec.seeds).toEqual([7])
    expect(r.spec.name).toBe('Strength sweep · example_style · 2026-12-10')
    expect(r.spec.gpu).toBe('launcher:test-5060')
  })
  it('uses the typed name, the prompt set and the seeds', () => {
    const r = buildSpec(input({ name: ' My sweep ', prompts: ['a', 'b'], seeds: [1, 2, 3] }))
    if (!('spec' in r)) throw new Error(r.error)
    expect(r.spec.name).toBe('My sweep')
    expect(r.spec.prompts).toEqual(['a', 'b'])
    expect(r.spec.seeds).toEqual([1, 2, 3])
  })
  it('says why it cannot be built', () => {
    expect(buildSpec(input({ base: null }))).toEqual({ error: 'Take the settings from Create first.' })
    expect(buildSpec(input({ base: baseNoLora }))).toMatchObject({ error: expect.stringContaining('no LoRA') })
    expect(buildSpec(input({ strength: { slot: 0, values: [] } }))).toMatchObject({ error: expect.stringContaining('strength') })
    expect(buildSpec(input({ seeds: [] }))).toMatchObject({ error: expect.stringContaining('seeds') })
    expect(buildSpec(input({ seeds: Array.from({ length: 17 }, (_, i) => i) }))).toMatchObject({ error: expect.stringContaining('seeds') })
    expect(buildSpec(input({ name: 'x'.repeat(81) }))).toMatchObject({ error: expect.stringContaining('80') })
    expect(buildSpec(input({ name: '   ' }))).toMatchObject({ error: expect.stringContaining('name') })
  })
  it('clamps strengths to -2..2', () => {
    const r = buildSpec(input({ strength: { slot: 0, values: [3, -5, 0.5] } }))
    if (!('spec' in r)) throw new Error(r.error)
    expect(r.spec.x).toMatchObject({ values: [2, -2, 0.5] })
  })
})

describe('checkpoint compare spec', () => {
  const files = ['krea2/example-run-a_000500.safetensors', 'krea2/example-run-a_001000.safetensors']
  it('compares files of the base LoRA slot, with a no-LoRA column first when asked', () => {
    const r = buildSpec(input({ mode: 'checkpoints', checkpoints: { slot: 0, files, includeNone: true } }))
    if (!('spec' in r)) throw new Error(r.error)
    expect(r.spec.x).toEqual({ kind: 'loraFile', loraIndex: 0, files: ['', ...files] })
    expect(r.spec.base).toBe(baseWithLora)
    expect(r.spec.name).toContain('Checkpoint compare · example_style')
  })
  it('adds the first chosen file to a base without LoRA at 1.0 with its trigger words', () => {
    const loras: LoraInfo[] = [{ ...FAKE_LORAS[0], file: files[0], triggers: ['examplerun'] }]
    const r = buildSpec(input({ mode: 'checkpoints', base: baseNoLora, loras, checkpoints: { slot: 0, files, includeNone: false } }))
    if (!('spec' in r)) throw new Error(r.error)
    expect(r.spec.base.loras).toEqual([{ file: files[0], strength: 1, triggers: ['examplerun'] }])
    expect(r.spec.x).toMatchObject({ kind: 'loraFile', loraIndex: 0 })
    expect(baseNoLora.loras).toEqual([])
    expect(checkpointBase(baseNoLora, ['', files[1]], loras).loras[0].file).toBe(files[1])
  })
  it('needs at least one real file', () => {
    expect(buildSpec(input({ mode: 'checkpoints', checkpoints: { slot: 0, files: [], includeNone: true } }))).toMatchObject({ error: expect.stringContaining('LoRA file') })
  })
})

describe('X/Y grid spec', () => {
  const draft = (kind: AxisDraft['kind'], patch: Partial<AxisDraft> = {}): AxisDraft => ({ ...newAxisDraft(kind, baseWithLora, krea), ...patch })
  it('needs an x axis and builds x and y', () => {
    expect(buildSpec(input({ mode: 'xy' }))).toMatchObject({ error: expect.stringContaining('columns') })
    const r = buildSpec(input({ mode: 'xy', xy: { x: draft('steps', { numbers: [4, 8] }), y: draft('sampler', { choices: ['euler', 'heun'] }) } }))
    if (!('spec' in r)) throw new Error(r.error)
    expect(r.spec.x).toEqual({ kind: 'steps', values: [4, 8] })
    expect(r.spec.y).toEqual({ kind: 'sampler', values: ['euler', 'heun'] })
  })
  it('refuses the same kind twice, and names which axis is not ready', () => {
    expect(buildSpec(input({ mode: 'xy', xy: { x: draft('steps'), y: draft('steps') } }))).toMatchObject({ error: expect.stringContaining('different') })
    expect(buildSpec(input({ mode: 'xy', xy: { x: draft('steps'), y: draft('promptReplace') } }))).toMatchObject({ error: expect.stringMatching(/^Rows: /) })
    expect(buildSpec(input({ mode: 'xy', xy: { x: draft('promptReplace'), y: null } }))).toMatchObject({ error: expect.stringMatching(/^Columns: /) })
  })
  it('uses only the base seed when a seed is on an axis', () => {
    const r = buildSpec(input({ mode: 'xy', seeds: [1, 2, 3], xy: { x: draft('seed', { numbers: [10, 20] }), y: null } }))
    if (!('spec' in r)) throw new Error(r.error)
    expect(r.spec.seeds).toEqual([7])
  })
  it('builds each axis kind', () => {
    const b = baseWithLora
    expect(buildAxis(draft('loraFile', { files: ['', 'krea2/example_detail.safetensors'] }), b)).toEqual({ axis: { kind: 'loraFile', loraIndex: 0, files: ['', 'krea2/example_detail.safetensors'] } })
    expect(buildAxis(draft('variant'), b)).toEqual({ axis: { kind: 'variant', variantIds: ['int8', 'nvfp4'] } })
    expect(buildAxis(draft('guidance', { numbers: [1.5] }), b)).toEqual({ axis: { kind: 'guidance', values: [1.5] } })
    expect(buildAxis(draft('promptReplace', { find: 'lighthouse', replacements: ['tower', ''] }), b)).toEqual({
      axis: { kind: 'promptReplace', find: 'lighthouse', replacements: ['tower', ''] }
    })
    expect(buildAxis(draft('loraStrength', { loraIndex: 3 }), b)).toMatchObject({ error: expect.stringContaining('Choose which LoRA') })
    expect(buildAxis(draft('variant', { choices: [] }), b)).toMatchObject({ error: expect.stringContaining('variant') })
  })
  it('knows which kinds the base allows', () => {
    expect(axisUnavailable('loraStrength', baseNoLora, krea)).toMatch(/no LoRA/)
    expect(axisUnavailable('loraStrength', baseWithLora, krea)).toBeNull()
    // Krea 2 Turbo hides guidance; the single-variant Qwen recipe has no variant axis.
    expect(axisUnavailable('guidance', baseWithLora, krea)).toMatch(/not used/)
    expect(axisUnavailable('variant', sampleSettings(FAKE_RECIPES[1], 1, 'x'), FAKE_RECIPES[1])).toMatch(/one variant/)
    expect(availableAxisKinds(baseNoLora, krea)).toEqual(['variant', 'steps', 'sampler', 'seed', 'promptReplace'])
    expect(newAxisDraft('steps', baseWithLora, krea).numbers).toEqual([Number(baseWithLora.values.steps)])
  })
})

describe('card choice', () => {
  const servers: ServerConfig[] = [
    { id: 'a', name: '4060 Ti', url: 'http://a', source: 'launcher', enabled: true },
    { id: 'b', name: '5060 Ti', url: 'http://b', source: 'launcher', enabled: true }
  ]
  const status = (id: string, gpuName: string, online = true): ServerStatus => ({
    id, online, gpuName, checkedAt: 0, queueRunning: 0, queuePending: 0, studioRunning: 0, studioPending: 0, otherJobs: 0
  })
  it('prefers the RTX 50 card, else the first online one, else both', () => {
    expect(defaultCard(servers, [status('a', 'RTX 4060 Ti'), status('b', 'RTX 5060 Ti')])).toBe('b')
    expect(defaultCard(servers, [status('a', 'RTX 4060 Ti'), status('b', 'RTX 5060 Ti', false)])).toBe('a')
    expect(defaultCard(servers, [status('a', 'RTX 4060 Ti', false), status('b', 'RTX 5060 Ti', false)])).toBe('both')
    expect(defaultCard(servers, [status('a', 'GTX 1080'), status('b', 'RTX  5090')])).toBe('b')
  })
  it('keeps the user choice while it is usable', () => {
    const st = [status('a', 'RTX 4060 Ti'), status('b', 'RTX 5060 Ti')]
    expect(effectiveCard('a', servers, st)).toBe('a')
    expect(effectiveCard('both', servers, st)).toBe('both')
    expect(effectiveCard(null, servers, st)).toBe('b')
    expect(effectiveCard('a', servers, [status('a', 'RTX 4060 Ti', false), status('b', 'RTX 5060 Ti')])).toBe('b')
  })
})

describe('checkpoint groups', () => {
  const group = (stem: string): CheckpointGroup => ({ stem, files: [1, 2].map((n) => ({ file: `${stem}_00000${n}.safetensors`, step: n })) })
  const loras: LoraInfo[] = [
    { file: 'krea2/a_000001.safetensors', family: 'krea2', familySource: 'notes', adapter: 'lora', triggers: [], triggerSource: 'none' },
    { file: 'qwen/b_000001.safetensors', family: 'qwen-image-2.1', familySource: 'notes', adapter: 'lora', triggers: [], triggerSource: 'none' },
    { file: 'misc/c_000001.safetensors', familySource: 'unknown', adapter: 'unknown', triggers: [], triggerSource: 'none' }
  ]
  it('shows groups that fit or are unknown, and hides other families', () => {
    expect(groupFit(group('krea2/a'), loras, 'krea2')).toBe('fits')
    expect(groupFit(group('qwen/b'), loras, 'krea2')).toBe('other')
    expect(groupFit(group('misc/c'), loras, 'krea2')).toBe('unknown')
    expect(groupFit(group('nothing/here'), loras, 'krea2')).toBe('unknown')
    expect(visibleGroups([group('krea2/a'), group('qwen/b'), group('misc/c')], loras, 'krea2').map((g) => [g.group.stem, g.fit])).toEqual([
      ['krea2/a', 'fits'],
      ['misc/c', 'unknown']
    ])
  })
  it('ticks in the order of the run', () => {
    const order = ['s1', 's2', 's3', 's4']
    expect(toggleFile(['s1', 's4'], 's2', order)).toEqual(['s1', 's2', 's4'])
    expect(toggleFile(['s1', 's2'], 's1', order)).toEqual(['s2'])
    expect(toggleFile(['s1', 'hand'], 's3', order)).toEqual(['s1', 's3', 'hand'])
  })
})

describe('count, estimate and progress', () => {
  const job = (state: Job['state'], startedAt?: number, finishedAt?: number): Job => ({
    id: 'j', batchId: 'b', index: 0, settings: baseWithLora, sentPrompt: '', state, createdAt: 0, resultIds: [], startedAt, finishedAt
  })
  it('asks above 64 pictures', () => {
    expect(needsConfirm(64)).toBe(false)
    expect(needsConfirm(65)).toBe(true)
  })
  it('measures seconds per picture from finished jobs only', () => {
    expect(measuredSecondsPerPicture([])).toBeNull()
    expect(measuredSecondsPerPicture([job('running', 0), job('failed', 0, 1000)])).toBeNull()
    expect(measuredSecondsPerPicture([job('done', 0, 20_000), job('done', 0, 30_000)])).toBe(25)
  })
  it('estimates with the cards working at once, and says unknown without a measure', () => {
    expect(estimateSeconds(100, 20, 2)).toBe(1000)
    expect(estimateSeconds(100, null, 2)).toBeNull()
    expect(formatEstimate(null)).toBe('unknown')
    expect(formatEstimate(30)).toBe('about 1 minute')
    expect(formatEstimate(1000)).toBe('about 17 minutes')
    expect(formatEstimate(7200)).toBe('about 2.0 hours')
  })
  it('counts a test by cell state', () => {
    const status = {
      run: {},
      cells: [{ state: 'done' }, { state: 'done' }, { state: 'failed' }, { state: 'cancelled' }, { state: 'gone' }, { state: 'running' }, { state: 'queued' }],
      needsGrid: false
    } as unknown as TestStatus
    expect(testProgress(status)).toEqual({ total: 7, done: 2, failed: 1, lost: 2, active: 2 })
  })
  it('makes a seed that is not in the list', () => {
    expect(newTestSeed([5], () => 0.5)).not.toBe(5)
    expect(newTestSeed([0], () => 0)).toBe(1)
  })
  it('names a test', () => {
    expect(defaultTestName('xy', 'Krea 2 Turbo', NOW)).toBe('X/Y grid · Krea 2 Turbo · 2026-12-10')
    expect(defaultTestName('xy', 'x'.repeat(100), NOW).length).toBe(80)
  })
})

describe('run button', () => {
  const ok = buildSpec(input())
  const preview = (cells: number) => ({ status: 'ok' as const, cells, cols: ['a'], rows: [''] })
  it('is open for a valid spec with a count of 1..400', () => {
    expect(runBlocker({ result: ok, preview: preview(6), onlineServers: 1, running: false })).toBeNull()
    expect(runBlocker({ result: ok, preview: preview(400), onlineServers: 1, running: false })).toBeNull()
  })
  it('says why not, in plain words', () => {
    expect(runBlocker({ result: ok, preview: preview(401), onlineServers: 1, running: false })).toMatch(/401 pictures.*400/)
    expect(runBlocker({ result: ok, preview: preview(0), onlineServers: 1, running: false })).toMatch(/no pictures/)
    expect(runBlocker({ result: ok, preview: preview(6), onlineServers: 0, running: false })).toMatch(/No server/)
    expect(runBlocker({ result: ok, preview: { status: 'error', message: 'The base settings have no LoRA number 2.' }, onlineServers: 1, running: false })).toMatch(/LoRA number 2/)
    expect(runBlocker({ result: ok, preview: { status: 'loading' }, onlineServers: 1, running: false })).toMatch(/Counting/)
    expect(runBlocker({ result: { error: 'Pick a file.' }, preview: preview(6), onlineServers: 1, running: false })).toBe('Pick a file.')
    expect(runBlocker({ result: ok, preview: preview(6), onlineServers: 1, running: true })).toMatch(/Starting/)
  })
})

describe('the prompt set to select after a save', () => {
  const sets = (ids: string[]) => ids.map((id) => ({ id, name: 'Portraits', prompts: ['a'] }))

  it('is the new set, even when another set has the same name', () => {
    expect(savedPromptSetId(['a', 'b'], sets(['a', 'b', 'c']), '')).toBe('c')
    expect(savedPromptSetId([], sets(['x']), '')).toBe('x')
  })

  it('is the edited set when one is being edited, and empty when nothing is new', () => {
    expect(savedPromptSetId(['a', 'b'], sets(['a', 'b']), 'b')).toBe('b')
    expect(savedPromptSetId(['a', 'b'], sets(['a']), 'b')).toBe('')
    expect(savedPromptSetId(['a'], sets(['a']), '')).toBe('')
  })
})
