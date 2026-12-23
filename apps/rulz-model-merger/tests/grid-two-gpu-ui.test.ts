// "Use both cards" on the Sweep page (0.32.0): the pure logic (check key, ticks, reasons, request part, estimate, labels), the sweep
// store (check, ticks, request, cancel of a start, Reopen and Re-run) and the parts that draw it. The renderer is loaded with
// dynamic imports, as grid-ui.test.ts does, so this file is typechecked like the other node tests.
import { beforeEach, describe, expect, it, vi } from 'vitest'
import { GRID_START_CANCELLED, type GridCard, type GridCell, type GridJob, type GridLane, type GridRequest, type GridTwoGpuCheck } from '../src/shared/grid'
import { DEFAULT_RECIPE, type MergeRecipe } from '../src/shared/merge'
import { referenceRenderProblem, type PureARender } from '../src/shared/scores'
import { buildBlockState, estimateSweep, estimateText, gridBlockReason, gridQueueReason, twoGpuFormFromRequest, twoGpuKeyOfForm } from '../src/renderer/src/lib/grid'
import { entrySummary } from '../src/renderer/src/lib/history'
import { cellWhereText } from '../src/renderer/src/lib/results'
import { referenceOptions, scoreAction, serverNote } from '../src/renderer/src/lib/scores'
import {
  buildTwoGpus,
  cardLabel,
  cardText,
  confirmedCodes,
  issueKey,
  keepTwoTicks,
  laneText,
  memoryText,
  pageCardText,
  pageListText,
  parallelImages,
  progressOfRow,
  referenceCardsText,
  rowCardText,
  setTick,
  splitText,
  twoGpuBusyReason,
  twoGpuReason,
  twoGpuSummary,
  unticked
} from '../src/renderer/src/lib/twoGpu'

const GIB = 1024 ** 3
const C1: GridCard = { index: 0, name: 'NVIDIA GeForce RTX 4060 Ti' }
const C2: GridCard = { index: 1, name: 'NVIDIA GeForce RTX 5060 Ti' }
const C3: GridCard = { index: 2, name: 'NVIDIA GeForce RTX 3090' }
const MEMORY_CODE = 'second-server-memory'

const recipe = (over: Partial<MergeRecipe> = {}): MergeRecipe => ({ ...DEFAULT_RECIPE, a: 'a.safetensors', b: 'b.safetensors', ...over })
const check = (over: Partial<GridTwoGpuCheck> = {}): GridTwoGpuCheck => ({
  possible: true,
  reason: null,
  first: C1,
  second: C2,
  choices: [C2],
  pages: { first: [0], second: [1] },
  issues: [],
  memory: { needBytes: 12 * GIB, freeBytes: 32 * GIB },
  ...over
})
const memoryIssue = { level: 'confirm' as const, code: MEMORY_CODE, message: 'The second server may need about 40.0 GiB of memory and only 30.0 GiB is free.' }
const portIssue = { level: 'confirm' as const, code: 'gpu-in-use', message: 'Another ComfyUI uses this card.' }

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

const lanes = (over: Array<Partial<GridLane>> = []): GridLane[] => [
  { card: C1, pages: [0], status: 'running', phase: 'cells', progress: { node: '5', value: 3, max: 20 }, error: null, ...over[0] },
  { card: C2, pages: [1], status: 'running', phase: 'cells', progress: { node: '5', value: 10, max: 20 }, error: null, ...over[1] }
]

function request(over: Partial<GridRequest> = {}): GridRequest {
  return { recipe: recipe(), axis: { kind: 'ratio', loraIndex: null, values: [0, 1] }, prompts: ['one', 'two'], seed: 1, templatePath: 'C:\\w\\flow.json', ...over }
}

function twoJob(over: Partial<GridJob> = {}): GridJob {
  const cells: GridCell[] = []
  for (let row = 0; row < 2; row++) for (let col = 0; col < 2; col++) cells.push({ col, row, status: col === 0 ? 'done' : 'running', file: col === 0 ? `c${col}_${row}.png` : null, error: null, seconds: col === 0 ? 4 : null })
  return {
    id: 'g1',
    request: request({ twoGpus: { first: C1, second: C2, confirmed: [], references: true } }),
    templateName: 'flow.json',
    status: 'running',
    serverUrl: 'http://127.0.0.1:8288',
    own: true,
    createdAt: 1000,
    finishedAt: null,
    cells,
    progress: { node: '5', value: 3, max: 20 },
    error: null,
    lanes: lanes(),
    ...over
  }
}

// ---- the pure logic ----

describe('the ticks', () => {
  it('belong to the card and to the warning', () => {
    const c = check({ issues: [memoryIssue] })
    const ticks = setTick([], c, MEMORY_CODE, true)
    expect(ticks).toEqual([issueKey(C2, memoryIssue, c.memory.needBytes)])
    expect(unticked(c, ticks)).toEqual([])
    expect(confirmedCodes(c, ticks)).toEqual([MEMORY_CODE])
    // Another card: the same warning asks again.
    expect(keepTwoTicks(ticks, check({ second: C3, choices: [C2, C3], issues: [memoryIssue] }))).toEqual([])
    // Free memory moves all the time: the memory tick stays while the models need the same, and is dropped when they need more.
    const moved = { ...memoryIssue, message: 'only 20.0 GiB is free' }
    expect(keepTwoTicks(ticks, check({ issues: [moved], memory: { needBytes: 12 * GIB, freeBytes: 20 * GIB } }))).toEqual(ticks)
    expect(keepTwoTicks(ticks, check({ issues: [moved], memory: { needBytes: 24 * GIB, freeBytes: 20 * GIB } }))).toEqual([])
    // Any other warning asks again when its message changes.
    const port = setTick([], check({ issues: [portIssue] }), portIssue.code, true)
    expect(port).toHaveLength(1)
    expect(keepTwoTicks(port, check({ issues: [{ ...portIssue, message: 'Another program uses this card.' }] }))).toEqual([])
    // A warning that is gone drops its tick.
    expect(keepTwoTicks(ticks, check())).toEqual([])
    expect(keepTwoTicks(ticks, null)).toEqual([])
    // The same warning stays ticked.
    expect(keepTwoTicks(ticks, check({ issues: [memoryIssue, portIssue] }))).toEqual(ticks)
  })
  it('each confirm issue needs its own tick, and unticking removes it', () => {
    const c = check({ issues: [memoryIssue, portIssue, { level: 'info', code: 'note', message: 'fyi' }] })
    let ticks = setTick([], c, MEMORY_CODE, true)
    expect(unticked(c, ticks).map((i) => i.code)).toEqual(['gpu-in-use'])
    ticks = setTick(ticks, c, 'gpu-in-use', true)
    expect(unticked(c, ticks)).toEqual([])
    expect(confirmedCodes(c, ticks).sort()).toEqual(['gpu-in-use', MEMORY_CODE])
    ticks = setTick(ticks, c, MEMORY_CODE, false)
    expect(confirmedCodes(c, ticks)).toEqual(['gpu-in-use'])
    // An info issue or an unknown code cannot be ticked.
    expect(setTick(ticks, c, 'note', true)).toEqual(ticks)
    expect(setTick(ticks, c, 'nope', true)).toEqual(ticks)
  })
  it('two warnings with one code (two other servers on the card) are ticked one by one', () => {
    const other = { ...portIssue, message: 'The card is used by the ComfyUI server on port 8189.' }
    const c = check({ issues: [portIssue, other] })
    let ticks = setTick([], c, other.code, true, other.message)
    expect(unticked(c, ticks)).toEqual([portIssue])
    ticks = setTick(ticks, c, portIssue.code, true, portIssue.message)
    expect(unticked(c, ticks)).toEqual([])
    expect(confirmedCodes(c, ticks)).toEqual([portIssue.code])
    ticks = setTick(ticks, c, other.code, false, other.message)
    expect(unticked(c, ticks)).toEqual([other])
  })
})

describe('the reasons that turn Start off', () => {
  const on = { twoGpus: true, twoCheck: check(), twoCheckedKey: 'k', twoCheckError: null, twoTicks: [] as string[], twoState: null }
  it('is quiet while the option is off', () => {
    expect(twoGpuReason({ ...on, twoGpus: false, twoCheck: check({ possible: false, reason: 'no' }) }, 'k')).toBeNull()
    expect(twoGpuReason({}, 'k')).toBeNull()
  })
  it('waits for an answer that fits the form as it is now', () => {
    expect(twoGpuReason(on, 'k')).toBeNull()
    expect(twoGpuReason(on, 'changed')).toBe('Checking the two cards.')
    expect(twoGpuReason({ ...on, twoCheckedKey: null }, 'k')).toBe('Checking the two cards.')
    expect(twoGpuReason({ ...on, twoCheck: null }, 'k')).toBe('Checking the two cards.')
  })
  it('says why it is not possible, and never lets the sweep go to one card', () => {
    expect(twoGpuReason({ ...on, twoCheck: check({ possible: false, reason: 'No second NVIDIA card was found in this PC.' }) }, 'k')).toBe('No second NVIDIA card was found in this PC.')
    expect(twoGpuReason({ ...on, twoCheck: check({ possible: false, reason: null }) }, 'k')).toMatch(/cannot use both cards/)
    expect(twoGpuReason({ ...on, twoCheck: null, twoCheckError: 'The app is closing.' }, 'k')).toBe('The two cards could not be checked: The app is closing.')
  })
  it('needs every warning ticked', () => {
    const c = check({ issues: [memoryIssue, portIssue] })
    expect(twoGpuReason({ ...on, twoCheck: c }, 'k')).toMatch(/Tick each warning/)
    expect(twoGpuReason({ ...on, twoCheck: check({ issues: [memoryIssue] }) }, 'k')).toMatch(/Tick the warning/)
    const ticks = setTick(setTick([], c, MEMORY_CODE, true), c, 'gpu-in-use', true)
    expect(twoGpuReason({ ...on, twoCheck: c, twoTicks: ticks }, 'k')).toBeNull()
  })
  it('stops every new sweep while the second server stops, and says a start is going while it starts', () => {
    expect(twoGpuBusyReason(null)).toBeNull()
    expect(twoGpuBusyReason({ phase: 'stopping', card: C2, message: 'x' })).toMatch(/still stopping/)
    expect(twoGpuBusyReason({ phase: 'starting', card: C2, message: 'x' })).toMatch(/starting/)
    expect(twoGpuBusyReason({ phase: 'checking', card: C2, message: 'x' })).toMatch(/starting/)
  })
})

describe('Start and Add to queue', () => {
  const recipeA = recipe()
  const form = {
    template: template(),
    axisKey: 'ratio',
    valuesText: '0, 1',
    models: [] as string[],
    blockKeys: [] as string[],
    axisYKey: 'none',
    valuesTextY: '',
    blockKeysY: [] as string[],
    rowKind: 'prompts' as const,
    prompts: ['one', 'two'],
    seed: 1,
    seeds: [1, 2],
    grids: [] as GridJob[],
    starting: false
  }
  it('a form without the option is unchanged', () => {
    expect(gridBlockReason(buildBlockState(true, form, recipeA, null))).toBeNull()
  })
  it('turns Start and Add to queue off with the reason when the option is on and not possible', () => {
    const key = twoGpuKeyOfForm(form, recipeA)
    const f = { ...form, twoGpus: true, twoCheckedKey: key, twoCheck: check({ possible: false, reason: 'Each prompt or seed is rendered whole on one card.' }), twoTicks: [] }
    expect(gridBlockReason(buildBlockState(true, f, recipeA, null))).toBe('Each prompt or seed is rendered whole on one card.')
    expect(gridQueueReason(buildBlockState(true, f, recipeA, null))).toBe('Each prompt or seed is rendered whole on one card.')
    const ok = { ...f, twoCheck: check() }
    expect(gridBlockReason(buildBlockState(true, ok, recipeA, null))).toBeNull()
    expect(gridQueueReason(buildBlockState(true, ok, recipeA, null))).toBeNull()
  })
  it('the key follows the prompts, files and second card, not the values', () => {
    const k = twoGpuKeyOfForm(form, recipeA)
    expect(twoGpuKeyOfForm({ ...form, valuesText: '0, 0.5, 1' }, recipeA)).toBe(k)
    expect(twoGpuKeyOfForm({ ...form, seed: 99 }, recipeA)).toBe(k)
    expect(twoGpuKeyOfForm({ ...form, prompts: ['one', 'two', 'three'] }, recipeA)).not.toBe(k)
    expect(twoGpuKeyOfForm({ ...form, prompts: ['one', '  '] }, recipeA)).not.toBe(k)
    expect(twoGpuKeyOfForm(form, recipe({ b: 'c.safetensors' }))).not.toBe(k)
    expect(twoGpuKeyOfForm({ ...form, twoSecond: 2 }, recipeA)).not.toBe(k)
    expect(twoGpuKeyOfForm({ ...form, rowKind: 'seeds', seeds: [1, 2, 3] }, recipeA)).not.toBe(k)
  })
  it('a stopping second server turns Start off for every sweep, but not Add to queue', () => {
    const f = { ...form, twoState: { phase: 'stopping' as const, card: C2, message: 'Stopping.' } }
    expect(gridBlockReason(buildBlockState(true, f, recipeA, null))).toMatch(/still stopping/)
    expect(gridQueueReason(buildBlockState(true, f, recipeA, null))).toBeNull()
  })
  it('the request part is copied from the check', () => {
    const c = check({ issues: [memoryIssue] })
    const ticks = setTick([], c, MEMORY_CODE, true)
    expect(buildTwoGpus(c, ticks, true, false)).toEqual({ first: C1, second: C2, confirmed: [MEMORY_CODE], references: true })
    expect(buildTwoGpus(c, [], false, false)?.confirmed).toEqual([])
    // A Model file sweep has no Model A alone.
    expect(buildTwoGpus(c, ticks, true, true)?.references).toBe(false)
    expect(buildTwoGpus(check({ possible: false }), [], true, false)).toBeNull()
    expect(buildTwoGpus(check({ second: null }), [], true, false)).toBeNull()
    expect(buildTwoGpus(null, [], true, false)).toBeNull()
  })
})

describe('the time estimate', () => {
  const done = (seconds: number): GridJob => {
    const j = twoJob({ status: 'done' })
    j.cells = j.cells.map((c) => ({ ...c, status: 'done', seconds }))
    return j
  }
  it('counts the busiest card, not both cards one after the other', () => {
    const grids = [done(6)]
    // 2 columns x 4 pages: 2 pages per card = 4 images on the busiest one, not 8.
    const pages = { first: [0, 1], second: [2, 3] }
    const busiest = parallelImages(2, 1, pages, false)
    expect(busiest).toBe(4)
    expect(estimateSweep(grids, 8)?.total).toBe(48)
    const two = estimateSweep(grids, 8, busiest)!
    expect(two.total).toBe(24)
    expect(two.cards).toBe(2)
    expect(estimateText(two)).toMatch(/^About 24 s on two cards \(6 s per image/)
    // Model A alone adds one image per page on each card.
    expect(parallelImages(2, 1, pages, true)).toBe(6)
    // An odd split: the card with 2 pages sets the time.
    expect(parallelImages(3, 2, { first: [0, 1], second: [2] }, false)).toBe(12)
  })
  it('keeps the one-card text as it was', () => {
    const e = estimateSweep([done(6)], 10)!
    expect(e.cards).toBeUndefined()
    expect(estimateText(e)).toMatch(/^About 1 min \(6 s per image, from the sweep of /)
  })
})

describe('texts and labels', () => {
  it('names the pages of each card in words', () => {
    expect(pageListText('prompts', [0, 2], [])).toBe('prompts 1 and 3')
    expect(pageListText('prompts', [1], [])).toBe('prompt 2')
    expect(pageListText('seeds', [0, 1, 2], [5, 9, 12])).toBe('seeds 5, 9 and 12')
    expect(pageListText('prompts', [], [])).toBe('nothing')
    expect(splitText(check({ pages: { first: [0, 1], second: [2] } }), 'prompts', [])).toBe(
      'NVIDIA GeForce RTX 4060 Ti (GPU 0) makes prompts 1 and 2. NVIDIA GeForce RTX 5060 Ti (GPU 1) makes prompt 3.'
    )
    expect(splitText(check({ pages: { first: [], second: [] } }), 'prompts', [])).toBeNull()
  })
  it('says the memory need and what is free', () => {
    expect(memoryText({ needBytes: 12 * GIB, freeBytes: 32 * GIB })).toBe('The second server may need about 12.0 GiB of memory. 32.0 GiB is free now.')
    expect(memoryText({ needBytes: null, freeBytes: 8 * GIB })).toMatch(/needs memory for its model files\. 8\.0 GiB is free now\./)
    expect(memoryText({ needBytes: 3 * GIB, freeBytes: null })).toBe('The second server may need about 3.0 GiB of memory.')
    expect(memoryText({ needBytes: null, freeBytes: null })).toBeNull()
  })
  it('a label always has the index, because two cards can share a name', () => {
    expect(cardText(C1)).toBe('NVIDIA GeForce RTX 4060 Ti (GPU 0)')
    expect(cardLabel(C1)).toBe('RTX 4060 Ti, GPU 0')
    expect(cardLabel({ index: 3, name: 'RTX 4060 Ti' })).toBe('RTX 4060 Ti, GPU 3')
    expect(cardLabel(null)).toBeNull()
  })
  it('shows the card per row, per page and per image', () => {
    const j = twoJob()
    expect(rowCardText(j, 0)).toBe('Card: RTX 4060 Ti, GPU 0')
    expect(rowCardText(j, 1)).toBe('Card: RTX 5060 Ti, GPU 1')
    expect(pageCardText(j, 1)).toBe('Card: RTX 5060 Ti, GPU 1')
    expect(cellWhereText(j, { col: 1, row: 1 })).toBe('Column 2 of 2, row 2 of 2. Card: RTX 5060 Ti, GPU 1')
    // One card: nothing is added.
    const one = twoJob({ lanes: undefined, request: request() })
    expect(rowCardText(one, 0)).toBeNull()
    expect(pageCardText(one, 0)).toBeNull()
    expect(cellWhereText(one, { col: 1, row: 1 })).toBe('Column 2 of 2, row 2 of 2')
  })
  it('with a second setting a page is a card, and a row is only of its page', () => {
    const req = request({ axisY: { kind: 'multiplier', loraIndex: null, values: [0.5, 1, 1.5] }, twoGpus: { first: C1, second: C2, confirmed: [], references: false } })
    const j = twoJob({ request: req })
    // Rows 0..2 are page 0, rows 3..5 page 1.
    expect(rowCardText(j, 2)).toBe('Card: RTX 4060 Ti, GPU 0')
    expect(rowCardText(j, 3)).toBe('Card: RTX 5060 Ti, GPU 1')
    expect(cellWhereText(j, { col: 0, row: 4 })).toMatch(/^Page 2 of 2, column 1 of 2, row 2 of 3\. Card: RTX 5060 Ti/)
  })
  it('shows the progress of the card that makes the image', () => {
    const j = twoJob()
    expect(progressOfRow(j, 0)).toEqual({ node: '5', value: 3, max: 20 })
    expect(progressOfRow(j, 1)).toEqual({ node: '5', value: 10, max: 20 })
    expect(progressOfRow(twoJob({ lanes: undefined }), 1)).toEqual(j.progress)
  })
  it('says what each card does', () => {
    const j = twoJob({ lanes: lanes([{}, { phase: 'references' }]) })
    expect(laneText(j, 0)).toBe('NVIDIA GeForce RTX 4060 Ti (GPU 0): prompt 1, 1 of 2 images, working.')
    expect(laneText(j, 1)).toBe('NVIDIA GeForce RTX 5060 Ti (GPU 1): prompt 2, 1 of 2 images, making Model A alone.')
    expect(laneText(twoJob({ lanes: lanes([{ status: 'error' }, { status: 'cancelled' }]) }), 1)).toMatch(/stopped\.$/)
    expect(laneText(twoJob({ lanes: lanes([{ status: 'error' }]) }), 0)).toMatch(/failed\.$/)
    expect(laneText(twoJob({ lanes: lanes([{ status: 'done' }]) }), 0)).toMatch(/finished\.$/)
    expect(laneText(twoJob({ lanes: undefined }), 0)).toBe('')
  })
  it('History and the queue say that a sweep ran on two cards', () => {
    const j = twoJob()
    expect(twoGpuSummary(j.request)).toBe(' On two cards (RTX 4060 Ti, GPU 0 and RTX 5060 Ti, GPU 1), with Model A alone.')
    expect(twoGpuSummary(request())).toBe('')
    expect(entrySummary({ kind: 'grid', job: j })).toMatch(/On two cards \(RTX 4060 Ti, GPU 0 and RTX 5060 Ti, GPU 1\)/)
    expect(entrySummary({ kind: 'grid', job: twoJob({ lanes: undefined, request: request() }) })).not.toMatch(/two cards/)
    const mf = request({ axis: { kind: 'modelFile', loraIndex: null, values: [0, 1], models: ['a.safetensors', 'b.safetensors'] }, twoGpus: { first: C1, second: C2, confirmed: [], references: false } })
    expect(entrySummary({ kind: 'grid', job: twoJob({ request: mf }) })).toMatch(/Model file \(2 files\).*On two cards .*\)\.$/)
  })
})

describe('Reopen', () => {
  it('keeps the option on for a two-card sweep, without its ticks', () => {
    expect(twoGpuFormFromRequest(request({ twoGpus: { first: C1, second: C3, confirmed: [MEMORY_CODE], references: false } }))).toEqual({ twoGpus: true, twoReferences: false, twoSecond: 2 })
    expect(twoGpuFormFromRequest(request())).toEqual({ twoGpus: false, twoReferences: null, twoSecond: null })
    // A Model file sweep never makes Model A alone: reopening it leaves that choice as it is.
    const axis = { kind: 'modelFile' as const, loraIndex: null, values: [0, 1], models: ['a.safetensors', 'b.safetensors'] }
    expect(twoGpuFormFromRequest(request({ axis, twoGpus: { first: C1, second: C2, confirmed: [], references: false } })).twoReferences).toBeNull()
  })
})

describe('Model A alone', () => {
  it('cannot be rendered afterwards for a two-card sweep, with the reason', () => {
    const j = twoJob()
    expect(referenceRenderProblem(j.request)).toMatch(/two cards/)
    const a = scoreAction({ job: j, reference: { kind: 'pureA' }, scores: { entries: [], pureA: null, blocked: null, setupProblem: null, sweepServerVersion: null }, hasEntry: false, busy: false, sweepRunning: false, connected: true })
    expect(a.disabled).toBe(referenceRenderProblem(j.request))
    expect(a.note).toBeNull()
    // Kept images can still be scored, but not rendered again.
    const render: PureARender = { files: ['ref-a-p0.png', 'ref-a-p1.png'], serverUrl: 'u', serverVersion: null, renderedAt: 1, cards: [C1, C2] }
    const kept = scoreAction({ job: j, reference: { kind: 'pureA' }, scores: { entries: [], pureA: render, blocked: null, setupProblem: null, sweepServerVersion: null }, hasEntry: false, busy: false, sweepRunning: false, connected: true })
    expect(kept.disabled).toBeNull()
    expect(kept.canRerender).toBe(true)
    expect(kept.rerenderDisabled).toBe(referenceRenderProblem(j.request))
    expect(referenceOptions(j).map((o) => o.key)).toContain('pureA')
  })
  it('a one-card sweep is as it was', () => {
    const j = twoJob({ lanes: undefined, request: request() })
    const a = scoreAction({ job: j, reference: { kind: 'pureA' }, scores: { entries: [], pureA: null, blocked: null, setupProblem: null, sweepServerVersion: null }, hasEntry: false, busy: false, sweepRunning: false, connected: true })
    expect(a.disabled).toBeNull()
    expect(a.note).toMatch(/connected ComfyUI server/)
  })
  it('names the card of each image, and skips the "other server" note for them', () => {
    const render: PureARender = { files: ['a', 'b'], serverUrl: 'http://127.0.0.1:9999', serverVersion: 'v2', renderedAt: 1, cards: [C1, C2] }
    expect(serverNote(twoJob(), render, 'v1')).toBeNull()
    expect(serverNote(twoJob(), { ...render, cards: undefined }, 'v1')).toMatch(/another server/)
    expect(referenceCardsText(render)).toBe('Each Model A alone image was made on the card of its page: page 1 on RTX 4060 Ti, GPU 0; page 2 on RTX 5060 Ti, GPU 1.')
    expect(referenceCardsText({ ...render, cards: undefined })).toBeNull()
    expect(referenceCardsText(null)).toBeNull()
  })
})

// ---- the store ----

const GRID_STORE = '../src/renderer/src/stores/grid'
const MERGE_STORE = '../src/renderer/src/stores/merge'
const HISTORY_STORE = '../src/renderer/src/stores/history'
const APP_STORE = '../src/renderer/src/stores/app'
const RESULTS_STORE = '../src/renderer/src/stores/results'

describe('the sweep store with Use both cards', () => {
  const invokeMock = vi.fn()
  const toastError = vi.fn()
  const toastInfo = vi.fn()
  const handlers = new Map<string, (p: unknown) => void>()
  let answer: GridTwoGpuCheck
  const calls = (ch: string) => invokeMock.mock.calls.filter((c) => c[0] === ch)

  beforeEach(() => {
    vi.resetModules()
    invokeMock.mockReset()
    toastError.mockReset()
    toastInfo.mockReset()
    handlers.clear()
    vi.doMock('sonner', () => ({ toast: { error: toastError, info: toastInfo, success: vi.fn() } }))
    ;(globalThis as unknown as { window: unknown }).window = {
      rulz: {
        invoke: invokeMock,
        on: (ch: string, h: (p: unknown) => void) => {
          handlers.set(ch, h)
          return () => handlers.delete(ch)
        }
      },
      setTimeout,
      clearTimeout
    }
    answer = check()
  })

  const running = (id = 'new'): GridJob => twoJob({ id })
  const fresh = async () => {
    const { useGrid } = await import(/* @vite-ignore */ GRID_STORE)
    const { useMerge } = await import(/* @vite-ignore */ MERGE_STORE)
    useMerge.setState({ recipe: recipe() } as never)
    invokeMock.mockImplementation(async (ch: string) => {
      if (ch === 'grid:checkTwoGpus') return structuredClone(answer)
      if (ch === 'grid:start') return running()
      if (ch === 'grid:cancelStart') return true
      if (ch === 'queue:add') return { rev: 1, running: false, entries: [] }
      if (ch === 'grid:loadTemplate') return template()
      throw new Error('no mock')
    })
    useGrid.setState({ template: template(), axisKey: 'ratio', valuesText: '0, 1', prompts: ['one', 'two'], seed: 1, rowKind: 'prompts', grids: [], twoGpus: true } as never)
    return { useGrid, useMerge }
  }
  const started = () => calls('grid:start')

  it('a sweep on one card asks nothing about two cards', async () => {
    const { useGrid } = await fresh()
    useGrid.setState({ twoGpus: false } as never)
    await useGrid.getState().start()
    await useGrid.getState().addToQueue()
    expect(calls('grid:checkTwoGpus')).toHaveLength(0)
    expect(started()).toHaveLength(1)
    expect((started()[0][1] as GridRequest).twoGpus).toBeUndefined()
    await useGrid.getState().loadRequest(request())
    expect(calls('grid:checkTwoGpus')).toHaveLength(0)
  })

  it('asks the main process with the request and the chosen second card, and keeps the answer for its key', async () => {
    const { useGrid, useMerge } = await fresh()
    useGrid.setState({ twoSecond: 1 } as never)
    await useGrid.getState().checkTwoNow()
    expect(calls('grid:checkTwoGpus')).toHaveLength(1)
    const [, req, second] = calls('grid:checkTwoGpus')[0]
    expect((req as GridRequest).prompts).toEqual(['one', 'two'])
    expect(second).toBe(1)
    const s = useGrid.getState()
    expect(s.twoCheck?.possible).toBe(true)
    expect(s.twoCheckedKey).toBe(twoGpuKeyOfForm(s, useMerge.getState().recipe))
    expect(s.twoChecking).toBe(false)
  })

  it('works with an unfinished form (no workflow, an empty prompt)', async () => {
    const { useGrid } = await fresh()
    useGrid.setState({ template: null, prompts: ['one', ''], valuesText: 'junk' } as never)
    await useGrid.getState().checkTwoNow()
    expect(calls('grid:checkTwoGpus')).toHaveLength(1)
    expect((calls('grid:checkTwoGpus')[0][1] as GridRequest).prompts).toEqual(['one'])
    expect(useGrid.getState().twoCheck).not.toBeNull()
  })

  it('the newest answer wins when two come in the wrong order', async () => {
    const { useGrid } = await fresh()
    const waiting: Array<(c: GridTwoGpuCheck) => void> = []
    invokeMock.mockImplementation(async (ch: string) => {
      if (ch !== 'grid:checkTwoGpus') throw new Error('no mock')
      return new Promise<GridTwoGpuCheck>((resolve) => waiting.push(resolve))
    })
    const first = useGrid.getState().checkTwoNow()
    useGrid.setState({ prompts: ['one', 'two', 'three'] } as never)
    const second = useGrid.getState().checkTwoNow()
    expect(waiting).toHaveLength(2)
    waiting[1](check({ reason: 'new', pages: { first: [0, 1], second: [2] } }))
    await second
    waiting[0](check({ reason: 'old', pages: { first: [0], second: [1] } }))
    await first
    expect(useGrid.getState().twoCheck?.reason).toBe('new')
    expect(useGrid.getState().twoCheck?.pages.first).toEqual([0, 1])
  })

  it('an answer about the server as it was before a change is asked again, never used', async () => {
    const { useGrid } = await fresh()
    const waiting: Array<(c: GridTwoGpuCheck) => void> = []
    invokeMock.mockImplementation(async (ch: string) => {
      if (ch !== 'grid:checkTwoGpus') throw new Error('no mock')
      return new Promise<GridTwoGpuCheck>((resolve) => waiting.push(resolve))
    })
    const first = useGrid.getState().checkTwoNow()
    useGrid.getState().scheduleTwoCheck(true)
    waiting[0](check({ reason: 'old' }))
    await vi.waitFor(() => expect(waiting).toHaveLength(2))
    expect(useGrid.getState().twoCheckedKey).toBeNull()
    waiting[1](check({ reason: 'new' }))
    await first
    expect(useGrid.getState().twoCheck?.reason).toBe('new')
    expect(waiting).toHaveLength(2)
  })

  it('turning the option off while Start or Add to queue checks sends nothing: never quietly on one card', async () => {
    const { useGrid } = await fresh()
    for (const press of [() => useGrid.getState().start(), () => useGrid.getState().addToQueue()]) {
      useGrid.setState({ twoGpus: true } as never)
      const before = invokeMock.mock.calls.length
      const done = press()
      useGrid.getState().setTwoGpus(false)
      await done
      expect(invokeMock.mock.calls.slice(before).map((c) => c[0])).toEqual(['grid:checkTwoGpus'])
      expect(toastError.mock.calls.at(-1)?.[0]).toMatch(/was turned off while the cards were checked/)
    }
  })

  it('an error of the check is kept as the answer for that form', async () => {
    const { useGrid } = await fresh()
    invokeMock.mockImplementation(async () => {
      throw new Error("Error invoking remote method 'grid:checkTwoGpus': Error: The app is closing.")
    })
    await useGrid.getState().checkTwoNow()
    expect(useGrid.getState().twoCheck).toBeNull()
    expect(useGrid.getState().twoCheckError).toBe('The app is closing.')
    expect(useGrid.getState().twoCheckedKey).not.toBeNull()
  })

  it('drops the ticks of a warning that is gone, and of a card that changed', async () => {
    const { useGrid } = await fresh()
    answer = check({ issues: [memoryIssue] })
    await useGrid.getState().checkTwoNow()
    useGrid.getState().toggleTwoTick(MEMORY_CODE, true)
    expect(useGrid.getState().twoTicks).toHaveLength(1)
    await useGrid.getState().checkTwoNow()
    expect(useGrid.getState().twoTicks).toHaveLength(1)
    // The same warning on another card.
    answer = check({ second: C3, choices: [C2, C3], issues: [memoryIssue] })
    await useGrid.getState().checkTwoNow()
    expect(useGrid.getState().twoTicks).toEqual([])
    useGrid.getState().toggleTwoTick(MEMORY_CODE, true)
    // The warning is gone.
    answer = check({ second: C3, choices: [C2, C3] })
    await useGrid.getState().checkTwoNow()
    expect(useGrid.getState().twoTicks).toEqual([])
    // Picking the card by hand also asks for the ticks again.
    useGrid.setState({ twoTicks: ['x'] } as never)
    useGrid.getState().setTwoSecond(2)
    expect(useGrid.getState().twoTicks).toEqual([])
  })

  it('Start checks again, and sends the cards, the ticked codes and the Model A alone choice', async () => {
    const { useGrid } = await fresh()
    answer = check({ issues: [memoryIssue] })
    useGrid.setState({ twoReferences: true } as never)
    await useGrid.getState().checkTwoNow()
    // A warning without its tick: nothing starts and the user is told why.
    await useGrid.getState().start()
    expect(started()).toHaveLength(0)
    expect(toastError.mock.calls[0][0]).toMatch(/did not start: Tick the warning/)
    useGrid.getState().toggleTwoTick(MEMORY_CODE, true)
    const checks = calls('grid:checkTwoGpus').length
    await useGrid.getState().start()
    expect(calls('grid:checkTwoGpus').length).toBe(checks + 1)
    expect(started()).toHaveLength(1)
    const req = started()[0][1] as GridRequest
    expect(req.twoGpus).toEqual({ first: C1, second: C2, confirmed: [MEMORY_CODE], references: true })
    expect(useGrid.getState().starting).toBe(false)
    expect(useGrid.getState().selectedId).toBe('new')
  })

  it('Start with the option on and not possible sends nothing: never quietly on one card', async () => {
    const { useGrid } = await fresh()
    answer = check({ possible: false, reason: 'No second NVIDIA card was found in this PC.', second: null, choices: [] })
    await useGrid.getState().start()
    await useGrid.getState().addToQueue()
    expect(started()).toHaveLength(0)
    expect(calls('queue:add')).toHaveLength(0)
    expect(toastError.mock.calls.map((c) => c[0])).toEqual([
      'The sweep did not start: No second NVIDIA card was found in this PC.',
      'The sweep was not added: No second NVIDIA card was found in this PC.'
    ])
  })

  it('Add to queue sends the same request part, and a Model file sweep leaves Model A alone out', async () => {
    const { useGrid } = await fresh()
    await useGrid.getState().addToQueue()
    expect(calls('queue:add')).toHaveLength(1)
    const q = calls('queue:add')[0][1] as { kind: string; recipe: GridRequest }
    expect(q.kind).toBe('grid')
    expect(q.recipe.twoGpus).toEqual({ first: C1, second: C2, confirmed: [], references: true })
    useGrid.setState({ axisKey: 'modelFile', models: ['a.safetensors', 'b.safetensors'], valuesText: '0, 1' } as never)
    await useGrid.getState().start()
    expect((started()[0][1] as GridRequest).twoGpus?.references).toBe(false)
  })

  it('a big sweep waits for the yes with the time of the busiest card', async () => {
    const { useGrid, useMerge } = await fresh()
    const { useApp } = await import(/* @vite-ignore */ APP_STORE)
    useApp.setState({ status: { url: null, reachable: true, own: true, version: null, devices: [], sharedQueueAccepted: false, error: null } } as never)
    useMerge.setState({ recipe: recipe({ loras: [{ name: 'x/my_lora.safetensors', strength: 1, clipStrength: 1 }] }) } as never)
    const done = twoJob({ status: 'done' })
    done.cells = done.cells.map((c) => ({ ...c, status: 'done', seconds: 10 }))
    const big = '0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7'
    // 8 x 8 x 4 prompts = 256 images; two pages on each card.
    answer = check({ pages: { first: [0, 1], second: [2, 3] } })
    useGrid.setState({ valuesText: big, axisYKey: 'lora:0', valuesTextY: big, prompts: ['a', 'b', 'c', 'd'], grids: [done], twoReferences: false } as never)
    await useGrid.getState().start()
    const p = useGrid.getState().pendingStart
    expect(p?.cells).toBe(256)
    // 8 x 8 images for each of the 2 pages of the busiest card = 128 images at 10 s, not 256.
    expect(p?.estimate?.total).toBe(1280)
    expect(p?.estimate?.cards).toBe(2)
    expect(started()).toHaveLength(0)
    await useGrid.getState().confirmStart()
    expect(started()).toHaveLength(1)
    expect((started()[0][1] as GridRequest).twoGpus?.references).toBe(false)
  })

  it('a start that was cancelled is not an error, and Cancel asks the main process', async () => {
    const { useGrid } = await fresh()
    invokeMock.mockImplementation(async (ch: string) => {
      if (ch === 'grid:checkTwoGpus') return structuredClone(answer)
      if (ch === 'grid:start') throw new Error(`Error invoking remote method 'grid:start': Error: ${GRID_START_CANCELLED}`)
      if (ch === 'grid:cancelStart') return true
      throw new Error('no mock')
    })
    await useGrid.getState().start()
    expect(started()).toHaveLength(1)
    expect(toastError).not.toHaveBeenCalled()
    expect(useGrid.getState().starting).toBe(false)
    expect(await useGrid.getState().cancelTwoGpuStart()).toBe(true)
    expect(calls('grid:cancelStart')).toHaveLength(1)
    // Any other failure is shown.
    invokeMock.mockImplementation(async (ch: string) => {
      if (ch === 'grid:checkTwoGpus') return structuredClone(answer)
      throw new Error("Error invoking remote method 'grid:start': Error: The second server did not start.")
    })
    await useGrid.getState().start()
    expect(toastError).toHaveBeenCalledWith('The second server did not start.')
  })

  it('Cancel of a start that is not there answers false', async () => {
    const { useGrid } = await fresh()
    invokeMock.mockImplementation(async () => false)
    expect(await useGrid.getState().cancelTwoGpuStart()).toBe(false)
  })

  it('a Cancel that could not stop the first card shows the message and answers false, so the button stays usable', async () => {
    const { useGrid } = await fresh()
    invokeMock.mockImplementation(async () => {
      throw new Error("Error invoking remote method 'grid:cancel': Error: The first card could not be stopped. Press Cancel again.")
    })
    expect(await useGrid.getState().cancel('g1')).toBe(false)
    expect(toastError).toHaveBeenCalledWith('The first card could not be stopped. Press Cancel again.')
  })

  it('Reopen keeps the option on for a two-card sweep and clears every tick; a one-card sweep turns it off', async () => {
    const { useGrid } = await fresh()
    useGrid.setState({ twoTicks: ['old'], twoCheck: check(), twoCheckedKey: 'x', twoGpus: false, twoReferences: true } as never)
    await useGrid.getState().loadRequest(request({ twoGpus: { first: C1, second: C3, confirmed: [MEMORY_CODE], references: false } }))
    const s = useGrid.getState()
    expect(s).toMatchObject({ twoGpus: true, twoReferences: false, twoSecond: 2, twoTicks: [], twoCheck: null, twoCheckedKey: null })
    await useGrid.getState().loadRequest(request())
    expect(useGrid.getState()).toMatchObject({ twoGpus: false, twoReferences: false, twoSecond: null })
  })

  it('Re-run of a two-card sweep checks again and stops at a warning that was not ticked', async () => {
    const { useGrid, useMerge } = await fresh()
    const { useHistory } = await import(/* @vite-ignore */ HISTORY_STORE)
    const { useApp } = await import(/* @vite-ignore */ APP_STORE)
    useApp.setState({ status: { url: null, reachable: true, own: true, version: null, devices: [], sharedQueueAccepted: false, error: null } } as never)
    useMerge.setState({ checking: false } as never)
    useGrid.setState({ loadList: async () => undefined } as never)
    answer = check({ issues: [memoryIssue] })
    const entry = { kind: 'grid', job: twoJob({ status: 'done' }) } as never
    await useHistory.getState().rerun(entry)
    expect(calls('grid:checkTwoGpus').length).toBeGreaterThan(0)
    expect(started()).toHaveLength(0)
    expect(toastError.mock.calls.some((c) => /Tick the warning/.test(String(c[0])))).toBe(true)
    // Without a warning it goes, with the cards of the new check.
    answer = check({ second: C3, choices: [C2, C3] })
    toastError.mockReset()
    await useHistory.getState().rerun(entry)
    expect(started()).toHaveLength(1)
    expect((started()[0][1] as GridRequest).twoGpus).toEqual({ first: C1, second: C3, confirmed: [], references: true })
  })

  it('remembers the choice and Model A alone', async () => {
    const store: Record<string, string> = {}
    ;(globalThis as unknown as { localStorage: unknown }).localStorage = { getItem: (k: string) => store[k] ?? null, setItem: (k: string, v: string) => (store[k] = v), removeItem: (k: string) => delete store[k] }
    try {
      const { useGrid } = await fresh()
      expect(useGrid.getState().twoReferences).toBe(true)
      useGrid.getState().setTwoGpus(true)
      useGrid.getState().setTwoReferences(false)
      expect(store).toEqual({ 'rulz-merger.grid.twoGpus': '1', 'rulz-merger.grid.twoGpuReferences': '0' })
      vi.resetModules()
      const again = await import(/* @vite-ignore */ GRID_STORE)
      expect(again.useGrid.getState()).toMatchObject({ twoGpus: true, twoReferences: false })
    } finally {
      delete (globalThis as unknown as { localStorage?: unknown }).localStorage
    }
  })

  it('follows the second server through events and reads its state when the page opens', async () => {
    const { useGrid } = await fresh()
    invokeMock.mockImplementation(async (ch: string) => {
      if (ch === 'grid:twoGpuState') return { phase: 'starting', card: C2, message: 'Starting the second server.' }
      if (ch === 'server2:state') return { status: 'starting', port: null, url: null, pid: null, device: null, startedAt: null, error: null }
      throw new Error('no mock')
    })
    const off = useGrid.getState().init()
    await new Promise((r) => setTimeout(r, 0))
    expect(useGrid.getState().twoState?.phase).toBe('starting')
    expect(useGrid.getState().server2State?.status).toBe('starting')
    handlers.get('grid:twoGpuState')?.({ phase: 'stopping', card: C2, message: 'Stopping.' })
    expect(useGrid.getState().twoState?.phase).toBe('stopping')
    handlers.get('grid:twoGpuState')?.(null)
    expect(useGrid.getState().twoState).toBeNull()
    handlers.get('server2:state')?.({ status: 'error', port: null, url: null, pid: null, device: null, startedAt: null, error: 'It did not stop.' })
    expect(useGrid.getState().server2State?.error).toBe('It did not stop.')
    // Its log can still be read after it stopped.
    handlers.get('server2:state')?.({ status: 'stopped', port: null, url: null, pid: null, device: null, startedAt: null, error: null })
    expect(useGrid.getState().server2Seen).toBe(true)
    off()
  })

  it('a second server that never ran this time has no log to show', async () => {
    const { useGrid } = await fresh()
    const stopped = { status: 'stopped', port: null, url: null, pid: null, device: null, startedAt: null, error: null }
    invokeMock.mockImplementation(async (ch: string) => (ch === 'server2:state' ? stopped : null))
    const off = useGrid.getState().init()
    await new Promise((r) => setTimeout(r, 0))
    handlers.get('server2:state')?.(stopped)
    expect(useGrid.getState().server2State?.status).toBe('stopped')
    expect(useGrid.getState().server2Seen).toBe(false)
    off()
  })

  it('an older main process without these channels does not break the page', async () => {
    const { useGrid } = await fresh()
    invokeMock.mockImplementation(async () => {
      throw new Error('No handler registered')
    })
    const off = useGrid.getState().init()
    await new Promise((r) => setTimeout(r, 0))
    expect(useGrid.getState().twoState).toBeNull()
    off()
  })

  it('an event that comes before the first read is not overwritten by it', async () => {
    const { useGrid } = await fresh()
    let release: (v: unknown) => void = () => undefined
    invokeMock.mockImplementation(async (ch: string) => {
      if (ch === 'grid:twoGpuState') return new Promise((r) => (release = r))
      throw new Error('no mock')
    })
    const off = useGrid.getState().init()
    handlers.get('grid:twoGpuState')?.({ phase: 'stopping', card: C2, message: 'Stopping.' })
    release(null)
    await new Promise((r) => setTimeout(r, 0))
    expect(useGrid.getState().twoState?.phase).toBe('stopping')
    off()
  })
})

// ---- the parts that draw it ----

describe('the pieces on the Sweep and Results pages', () => {
  const invokeMock = vi.fn()
  beforeEach(() => {
    vi.resetModules()
    invokeMock.mockReset()
    invokeMock.mockImplementation(async () => {
      throw new Error('no mock')
    })
    ;(globalThis as unknown as { window: unknown }).window = { rulz: { invoke: invokeMock, on: () => () => undefined }, setTimeout, clearTimeout }
  })
  // A server render reads zustand's INITIAL state, so the state a test wants is put there as well as in the store.
  const seed = (store: { setState: (p: never) => void; getInitialState: () => object }, patch: Record<string, unknown>): void => {
    Object.assign(store.getInitialState(), patch)
    store.setState(patch as never)
  }
  const html = async (path: string, name: string, props: Record<string, unknown> = {}): Promise<string> => {
    const { createElement } = await import('react')
    const { renderToStaticMarkup } = await import('react-dom/server')
    const mod = await import(/* @vite-ignore */ path)
    const ui = await import(/* @vite-ignore */ UI)
    return renderToStaticMarkup(createElement(ui.TooltipProvider, null, createElement(mod[name], props)))
  }
  const state = async (patch: Record<string, unknown>) => {
    const { useGrid } = await import(/* @vite-ignore */ GRID_STORE)
    const { useMerge } = await import(/* @vite-ignore */ MERGE_STORE)
    seed(useMerge, { recipe: recipe() })
    seed(useGrid, { template: template(), prompts: ['one', 'two'], rowKind: 'prompts', ...patch })
    seed(useGrid, { twoCheckedKey: twoGpuKeyOfForm(useGrid.getState(), recipe()) })
    return useGrid
  }
  const CARD = '../src/renderer/src/components/grid/TwoGpuCard'
  const UI = '../src/renderer/src/components/ui'
  const switchTag = (out: string): string => /<button[^>]*role="switch"[^>]*>/.exec(out)?.[0] ?? ''

  it('the option is off by default, and says why when it cannot be used', async () => {
    await state({ twoGpus: false, twoCheck: check({ possible: false, reason: 'No second NVIDIA card was found in this PC.', second: null, choices: [] }) })
    const out = await html(CARD, 'TwoGpuCard')
    expect(out).toContain('Use both cards')
    expect(out).toContain('No second NVIDIA card was found in this PC.')
    expect(out).toContain('at least 2 prompts or seeds')
    expect(switchTag(out)).toContain('aria-checked="false"')
    expect(switchTag(out)).toMatch(/\sdisabled(=|\s|>)/)
  })

  it('names both cards, the pages of each, the memory and the Model A alone tick, when it is on', async () => {
    await state({ twoGpus: true, twoCheck: check({ pages: { first: [0], second: [1] } }), twoReferences: true, twoTicks: [] })
    const out = await html(CARD, 'TwoGpuCard')
    expect(out).toContain('NVIDIA GeForce RTX 4060 Ti (GPU 0)')
    expect(out).toContain('NVIDIA GeForce RTX 5060 Ti (GPU 1)')
    expect(out).toContain('makes prompt 1.')
    expect(out).toContain('makes prompt 2.')
    expect(out).toContain('comparing them is fair')
    expect(out).toContain('may need about 12.0 GiB of memory. 32.0 GiB is free now.')
    expect(out).toContain('Also make Model A alone (one extra image per prompt or seed)')
    expect(out).toContain('It cannot be added later for a two-card sweep.')
    expect(out).toContain('less than half')
    expect(switchTag(out)).toContain('aria-checked="true"')
    expect(switchTag(out)).not.toMatch(/\sdisabled(=|\s|>)/)
  })

  it('hides Model A alone for a Model file sweep and shows a picker only with more than one choice', async () => {
    await state({ twoGpus: true, axisKey: 'modelFile', twoCheck: check({ choices: [C2, C3] }) })
    const out = await html(CARD, 'TwoGpuCard')
    expect(out).not.toContain('Also make Model A alone')
    expect(out).toContain('aria-label="Second card"')
    await state({ twoGpus: true, axisKey: 'ratio', twoCheck: check() })
    const single = await html(CARD, 'TwoGpuCard')
    expect(single).not.toContain('aria-label="Second card"')
    // A card that is busy now can still be swapped for a free one.
    await state({ twoGpus: true, axisKey: 'ratio', twoCheck: check({ choices: [C2, C3], possible: false, reason: 'That card is busy.' }) })
    const busy = await html(CARD, 'TwoGpuCard')
    expect(busy).toContain('That card is busy.')
    expect(busy).toContain('aria-label="Second card"')
    await state({ twoGpus: true, axisKey: 'ratio', twoCheck: check() })
    expect(single).toContain('Also make Model A alone')
  })

  it('shows each warning with its own tick', async () => {
    const c = check({ issues: [memoryIssue, portIssue] })
    await state({ twoGpus: true, twoCheck: c, twoReferences: false, twoTicks: [issueKey(C2, memoryIssue, c.memory.needBytes)] })
    const out = await html(CARD, 'TwoGpuCard')
    expect(out).toContain(memoryIssue.message)
    expect(out).toContain(portIssue.message)
    expect((out.match(/I understand/g) ?? []).length).toBe(2)
    expect((out.match(/accent-accent" checked=""/g) ?? []).length).toBe(1)
  })

  it('shows the message and Cancel while a start goes, only the message while it stops, and the second server\'s error', async () => {
    const { useGrid } = await import(/* @vite-ignore */ GRID_STORE)
    seed(useGrid, { twoState: { phase: 'starting', card: C2, message: 'Starting the second server on RTX 5060 Ti.' } })
    const starting = await html(CARD, 'TwoGpuStatus')
    expect(starting).toContain('Starting the second server on RTX 5060 Ti.')
    expect(starting).toContain('Cancel')
    seed(useGrid, { twoState: { phase: 'stopping', card: C2, message: 'Stopping the second server.' } })
    const stopping = await html(CARD, 'TwoGpuStatus')
    expect(stopping).toContain('Stopping the second server.')
    expect(stopping).not.toContain('Cancel')
    seed(useGrid, { twoState: null, server2State: { status: 'error', port: null, url: null, pid: null, device: null, startedAt: null, error: 'The second server did not stop.' } })
    const error = await html(CARD, 'TwoGpuStatus')
    expect(error).toContain('The second server: The second server did not stop.')
    expect(error).toContain('aria-expanded="false"')
    expect(error).not.toContain('aria-label="Second server log"')
    seed(useGrid, { twoState: null, server2State: null })
    expect(await html(CARD, 'TwoGpuStatus')).toBe('')
    // After a failed sweep the server is stopped, and the error sends the user to its log: it is still there while the option is on.
    const stopped = { status: 'stopped', port: null, url: null, pid: null, device: null, startedAt: null, error: null }
    seed(useGrid, { twoState: null, server2State: stopped, server2Seen: true, twoGpus: true })
    expect(await html(CARD, 'TwoGpuStatus')).toContain('Log of the second server')
    seed(useGrid, { twoGpus: false })
    expect(await html(CARD, 'TwoGpuStatus')).toBe('')
    seed(useGrid, { server2Seen: false, server2State: null, twoGpus: true })
    expect(await html(CARD, 'TwoGpuStatus')).toBe('')
  })

  it('shows both cards while they work, and why Model A alone is missing', async () => {
    const LANES = '../src/renderer/src/components/grid/LanesPanel'
    const out = await html(LANES, 'LanesPanel', { job: twoJob({ referencesError: 'The second server was lost.' }) })
    expect(out).toContain('NVIDIA GeForce RTX 4060 Ti (GPU 0): prompt 1')
    expect(out).toContain('NVIDIA GeForce RTX 5060 Ti (GPU 1): prompt 2')
    expect((out.match(/role="progressbar"/g) ?? []).length).toBe(2)
    expect(out).toContain('Model A alone is missing: The second server was lost.')
    expect(await html(LANES, 'LanesPanel', { job: twoJob({ lanes: undefined }) })).toBe('')
    const lost = await html(LANES, 'LanesPanel', { job: twoJob({ lanes: lanes([{}, { status: 'error', error: 'Its server was lost.' }]) }) })
    expect(lost).toContain('Its server was lost.')
    expect((lost.match(/role="progressbar"/g) ?? []).length).toBe(1)
  })

  it('the sweep grid names the card of each row, and each running image shows its own card\'s progress', async () => {
    const { useGrid } = await import(/* @vite-ignore */ GRID_STORE)
    const job = twoJob()
    seed(useGrid, { grids: [job], selectedId: job.id, images: {} })
    const out = await html('../src/renderer/src/components/grid/ResultCards', 'GridResultCard')
    expect(out).toContain('Card: RTX 4060 Ti, GPU 0')
    expect(out).toContain('Card: RTX 5060 Ti, GPU 1')
    expect(out).toContain('3 / 20')
    expect(out).toContain('10 / 20')
  })

  it('Results names the card per row and in the starred list', async () => {
    const { useResults } = await import(/* @vite-ignore */ RESULTS_STORE)
    const job = twoJob({ status: 'done', favourites: [{ col: 0, row: 1 }] })
    useResults.setState({ selection: [], open: null } as never)
    const grid = await html('../src/renderer/src/components/results/ResultsGrid', 'ResultsGrid', { job, starredOnly: false })
    expect(grid).toContain('Card: RTX 4060 Ti, GPU 0')
    expect(grid).toContain('Card: RTX 5060 Ti, GPU 1')
    const stars = await html('../src/renderer/src/components/results/ResultsGrid', 'ResultsGrid', { job, starredOnly: true })
    expect(stars).toContain('Card: RTX 5060 Ti, GPU 1')
    const one = await html('../src/renderer/src/components/results/ResultsGrid', 'ResultsGrid', { job: twoJob({ lanes: undefined, request: request() }), starredOnly: false })
    expect(one).not.toContain('Card:')
  })

  it('a page with a second setting names the card of the page shown', async () => {
    const req = request({ axisY: { kind: 'multiplier', loraIndex: null, values: [0.5, 1] }, twoGpus: { first: C1, second: C2, confirmed: [], references: false } })
    const job = twoJob({ request: req })
    const out = await html('../src/renderer/src/components/grid/PageSwitch', 'PageSwitch', { job, page: 1, onPage: () => undefined })
    expect(out).toContain('Page 2 of 2.')
    expect(out).toContain('Card: RTX 5060 Ti, GPU 1')
  })
})
