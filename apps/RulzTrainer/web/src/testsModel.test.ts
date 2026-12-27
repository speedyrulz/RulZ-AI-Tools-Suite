import { describe, expect, it } from 'vitest'
import { ApiError } from './api'
import { parseRoute } from './route'
import {
  Debounce, GridColumn, OptFile, OptRun, StartAttempt, TestOptions, TestView, Timers, ViewResults,
  addExtra, addFile, addPrompt, addSoup, assignSlots, bestLine, blindDefaults, blindProblem, cellScores, colKey, columnMark, contactText,
  defaultPrompts, downloadPct, draftOf, draftSig, driverLines, fileText, gridPages, groupsOf, initialState, interpretStart,
  interpretStartError, numbersText, orderColumns, parseNumbers, parseTestPath, pickBlocked, pickNote, pickPlan, pollDelay, progressPct, removeRow, removeSoup,
  restoreState, rowTitle, scoreText, setFile, stateLook, strengthText, testHref, toggleDevice, toggleTick, whereLabel, winnerLine, headerNotes, PickInfo,
  COPY_TRIES, COPY_TRIES_AFTER_ERROR, gaveUpText, cellMarks, colLabel, colName, columnMarks, framingText, suggestionLines, toggleBase, GridCell,
  MAX_COMPANIONS, PanelState, addCompanion, companionLine, removeCompanion, setCompanion
} from './testsModel'

const file = (name: string, step: number | null, over: Partial<OptFile> = {}): OptFile => ({ key: `run:r1::${name}`, label: step == null ? 'final' : String(step).padStart(6, '0'), name, step, size: 150 * 1024 ** 2, unavailable: null, ...over })

const run = (id: string, _key: string, files: OptFile[], over: Partial<OptRun> = {}): OptRun => ({ id, run_id: id.replace('history:', ''), label: `Run ${id}`, ok: true, reason: null, files, default: files[0]?.key ?? null, ...over })

function options(over: Partial<TestOptions> = {}): TestOptions {
  const a = [file('a_000500.safetensors', 500, { key: 'run:a::a_000500.safetensors' }), file('a_000900.safetensors', 900, { key: 'run:a::a_000900.safetensors' }), file('a.safetensors', null, { key: 'run:a::a.safetensors' })]
  const b = [file('b_000500.safetensors', 500, { key: 'run:b::b_000500.safetensors' }), file('b.safetensors', null, { key: 'run:b::b.safetensors', unavailable: 'missing' })]
  return {
    target: 'pc', targets: [{ id: 'pc', label: 'This PC' }, { id: '4242', label: 'Instance 4242' }],
    runs: [run('history:a', 'a', a, { default: a[1].key }), run('history:b', 'b', b), run('history:c', 'c', [], { ok: false, reason: 'No LoRA files of this run on this PC.' })],
    others: [{ key: 'run:z', label: 'Old run', run_id: 'z', reason: null, files: [file('z.safetensors', null, { key: 'run:z::z.safetensors' })] }],
    presets: [
      { key: 'f1', label: 'Face 1', kind: 'face', text: 'a face of ohwx' }, { key: 'f2', label: 'Face 2', kind: 'face', text: 'second face' },
      { key: 'b1', label: 'Body 1', kind: 'body', text: 'a body of ohwx' }
    ],
    trigger_found: true, defaults: { name: 'LoRA test', seeds: [1, 2], strengths: [0.8, 1.0, 1.2], devices: ['cuda:0'] },
    gpus: [{ id: 'cuda:0', label: 'GPU 0', busy: null }, { id: 'cuda:1', label: 'GPU 1', busy: 'training' }],
    live: null, contact: null, on_instance: false, ...over
  }
}

describe('addresses', () => {
  it('writes and reads the results address', () => {
    expect(testHref('pc', 't2026-1', '?runs=history%3Aa:1')).toBe('/app/compare/test/pc/t2026-1?runs=history%3Aa:1')
    expect(parseTestPath('/app/compare/test/pc/t20261130-060000-1')).toEqual({ where: 'pc', id: 't20261130-060000-1' })
    expect(parseTestPath('/app/compare/test/4242/t20261130-060000-4242')).toEqual({ where: '4242', id: 't20261130-060000-4242' })
    expect(parseTestPath('/app/compare/test/nope/x1')).toBeNull()
    expect(parseTestPath('/app/compare/test/pc/..%2Fx')).toBeNull()
    expect(parseTestPath('/app/compare/test/pc')).toBeNull()
    expect(parseTestPath('/app/compare')).toBeNull()
    expect(whereLabel('pc')).toBe('This PC')
    expect(whereLabel('4242')).toBe('Instance 4242')
  })
  it('routes the results address to the Compare page with the test, and leaves Compare alone', () => {
    expect(parseRoute('/app/compare/test/pc/abc-1')).toEqual({ page: 'compare', test: { where: 'pc', id: 'abc-1' } })
    expect(parseRoute('/app/compare/test/7/abc-1')).toEqual({ page: 'compare', test: { where: '7', id: 'abc-1' } })
    expect(parseRoute('/app/compare')).toEqual({ page: 'compare' })
  })
  it('says "No such test" for an address under compare/test that is no test, instead of showing Compare', () => {
    expect(parseRoute('/app/compare/test/pc/BAD%20ID')).toEqual({ page: 'compare', badTest: true })
    expect(parseRoute('/app/compare/test/nope/x1')).toEqual({ page: 'compare', badTest: true })
    expect(parseRoute('/app/compare/test')).toEqual({ page: 'compare', badTest: true })
    expect(parseRoute('/app/compare/tests')).toEqual({ page: 'compare' })
  })
  it('reads the ids the server makes (new_test_id: t + UTC date + time + 4 hex)', () => {
    expect(parseTestPath('/app/compare/test/pc/t20261122-153012-a3f9')).toEqual({ where: 'pc', id: 't20261122-153012-a3f9' })
    expect(parseTestPath('/app/compare/test/12345/t20261122-153012-a3f9')).toEqual({ where: '12345', id: 't20261122-153012-a3f9' })
  })
})

describe('seeds and strengths', () => {
  it('reads commas, semicolons and spaces', () => {
    expect(parseNumbers('1, 2 3;4', 'Seeds', true)).toEqual({ values: [1, 2, 3, 4], error: null })
    expect(parseNumbers('  0.8;1  1.2,', 'Strengths', false)).toEqual({ values: [0.8, 1, 1.2], error: null })
    expect(parseNumbers('', 'Seeds', true)).toEqual({ values: [], error: null })
  })
  it('names the word that is no number, as the classic does', () => {
    expect(parseNumbers('1, x', 'Seeds', true).error).toBe("Seeds: 'x' is not a whole number")
    expect(parseNumbers('1.5', 'Seeds', true).error).toBe("Seeds: '1.5' is not a whole number")
    expect(parseNumbers('0.8 big', 'Strengths', false).error).toBe("Strengths: 'big' is not a number")
  })
  it('shows strengths and scores', () => {
    expect([1, 0.8, 1.25, 1.2].map(strengthText)).toEqual(['1.0', '0.8', '1.25', '1.2'])
    expect([72.44, null, undefined, 3].map(scoreText)).toEqual(['72.4', '-', '-', '3.0'])
    expect(numbersText([0.8, 1, 1.2])).toBe('0.8, 1, 1.2')
  })
})

describe('the panel defaults', () => {
  it('starts with every available run at its default file, the face and body presets, and the server defaults', () => {
    const o = options()
    const s = initialState(o)
    expect(s.rows.map((r) => r.key)).toEqual(['run:a::a_000900.safetensors', 'run:b::b_000500.safetensors'])
    expect(s.prompts.map((p) => [p.kind, p.text])).toEqual([['face', 'a face of ohwx'], ['body', 'a body of ohwx']])
    expect([s.name, s.seeds, s.strengths, s.devices]).toEqual(['LoRA test', '1, 2', '0.8, 1, 1.2', ['cuda:0']])
    expect(defaultPrompts({ ...o, presets: [] }, 1).prompts).toEqual([])
  })
  it('is ready to start with no click on the form: the draft the check and Start both send', () => {
    const { draft, problems } = draftOf(initialState(options()))
    expect(problems).toEqual([])
    expect(draft).toEqual({
      target: 'pc', name: 'LoRA test', picks: [{ key: 'run:a::a_000900.safetensors' }, { key: 'run:b::b_000500.safetensors' }], soups: [],
      prompts: [{ text: 'a face of ohwx', kind: 'face' }, { text: 'a body of ohwx', kind: 'body' }], seeds: [1, 2], strengths: [0.8, 1, 1.2], devices: ['cuda:0'], base: true
    })
    expect(draftSig(draft)).toBe(JSON.stringify(draft))
  })
  it('does not take an unavailable file or an unavailable default', () => {
    const o = options()
    o.runs[1].default = 'run:b::b.safetensors'
    expect(initialState(o).rows[1].key).toBe('run:b::b_000500.safetensors')
  })
  it('reports a number problem and leaves empty prompts out', () => {
    let s = initialState(options())
    s = { ...s, seeds: '1, x' }
    s = addPrompt(s, '   ', 'both')
    const r = draftOf(s)
    expect(r.problems).toEqual(["Seeds: 'x' is not a whole number"])
    expect(r.draft.prompts).toHaveLength(2)
  })
  it('lists the Compare runs with their slots, then the extras', () => {
    const o = options()
    const s = addExtra(initialState(o), { id: 'run:z', label: 'Old run', slot: null, ok: true, reason: null, files: o.others[0].files!, extra: true })
    const g = groupsOf(o, s, { 'history:a': 1, 'history:b': 2 })
    expect(g.map((x) => [x.id, x.slot, x.ok])).toEqual([['history:a', 1, true], ['history:b', 2, true], ['history:c', null, false], ['run:z', null, true]])
    expect(s.rows.at(-1)?.key).toBe('run:z::z.safetensors')
  })
})

describe('picks, prompts, soups and GPUs', () => {
  it('changes a file but never to one that is picked on another row', () => {
    const s = initialState(options())
    const a = s.rows[0]
    expect(setFile(s, a.uid, 'run:a::a_000500.safetensors').rows[0].key).toBe('run:a::a_000500.safetensors')
    expect(setFile(s, a.uid, 'run:b::b_000500.safetensors')).toBe(s)
  })
  it('adds more files of a run after its row, never twice, never an unavailable one', () => {
    const o = options()
    let s = initialState(o)
    const g = groupsOf(o, s, {})[0]
    s = addFile(s, g)
    expect(s.rows.map((r) => r.key)).toEqual(['run:a::a_000900.safetensors', 'run:a::a_000500.safetensors', 'run:b::b_000500.safetensors'])
    s = addFile(s, g)
    expect(s.rows).toHaveLength(4)
    expect(addFile(s, g)).toBe(s)
    const gb = groupsOf(o, s, {})[1]
    expect(addFile(s, gb)).toBe(s) // its only other file is unavailable
  })
  it('keeps soups and ticks on the same picks (by row uid) when a file goes in or comes out, and sends indexes in the draft', () => {
    const o = options()
    let s = initialState(o)
    const [u0, u1] = [s.rows[0].uid, s.rows[1].uid]
    s = toggleTick(toggleTick(s, u1), u0)
    expect(s.ticks).toEqual([u1, u0])
    s = addSoup(s)
    expect(s.soups).toEqual([[u0, u1]]) // kept in the rows' order
    expect(s.ticks).toEqual([])
    expect(draftOf(s).draft.soups).toEqual([[0, 1]])
    expect(addSoup(toggleTick(toggleTick(s, u1), u0)).soups).toEqual([[u0, u1]]) // the same soup twice is not added
    expect(addSoup(toggleTick(s, u1))).toEqual(toggleTick(s, u1)) // one tick is no soup
    s = addFile(s, groupsOf(o, s, {})[0]) // a row between pick 0 and pick 1: the soup still names the same two files
    expect(s.soups).toEqual([[u0, u1]])
    expect(draftOf(s).draft.soups).toEqual([[0, 2]])
    s = toggleTick(s, s.rows[1].uid)
    s = removeRow(s, s.rows[1].uid) // a tick on a removed row goes too
    expect(s.ticks).toEqual([])
    expect(draftOf(s).draft.soups).toEqual([[0, 1]])
    s = removeRow(s, u0) // a soup left with one file goes
    expect(s.soups).toEqual([])
    expect(removeSoup({ ...s, soups: [[1, 2], [1, 3]] }, 0).soups).toEqual([[1, 3]])
  })
  it('takes a kept form back for the same options: files that are gone, soups and ticks that named them, and GPUs that are busy now are dropped', () => {
    const o = options()
    let s = initialState(o)
    s = addExtra(s, { id: 'run:z', label: 'Old run', slot: null, ok: true, reason: null, files: o.others[0].files!, extra: true })
    s = { ...s, extras: [...s.extras, { id: 'job:x', label: 'x', slot: null, ok: true, reason: null, files: [], extra: true, loading: true }], devices: ['cuda:0', 'cuda:1'] }
    s = addSoup(toggleTick(toggleTick(s, s.rows[0].uid), s.rows[2].uid))
    s = toggleTick(s, s.rows[1].uid) // a tick left on the row of the run that goes
    const gone = { ...o, runs: o.runs.map((r) => (r.id === 'history:b' ? { ...r, files: [] } : r)), others: [] }
    const back = restoreState(s, gone)
    expect(back.rows.map((r) => r.key)).toEqual(['run:a::a_000900.safetensors', 'run:z::z.safetensors'])
    expect(back.extras.map((e) => e.id)).toEqual(['run:z']) // the group that was still loading is dropped
    expect(back.soups).toEqual([[s.rows[0].uid, s.rows[2].uid]])
    expect(back.ticks).toEqual([]) // the tick named b, which is gone
    expect(back.devices).toEqual(['cuda:0']) // cuda:1 is busy
    expect(back.name).toBe(s.name)
  })
  it('ticks and unticks GPUs', () => {
    const s = initialState(options())
    expect(toggleDevice(s, 'cuda:1').devices).toEqual(['cuda:0', 'cuda:1'])
    expect(toggleDevice(s, 'cuda:0').devices).toEqual([])
  })
  it('says why a file cannot be used and what drives the render', () => {
    expect(fileText(file('x.safetensors', 500))).toBe('000500, 150 MB')
    expect(fileText(file('x.safetensors', 500, { unavailable: 'not on instance 4242' }))).toContain('(not on instance 4242)')
    expect(driverLines({ contestant: 'c1', label: 'Run A', model: 'flux · x.safetensors', render: { width: 1024, height: 1024, steps: 28, cfg: 3.5 }, references: { face: 3, body: 2 }, note: 'The first LoRA decides.' }))
      .toEqual(['Run A: flux · x.safetensors, 1024x1024, 28 steps, cfg 3.5', 'References: 3 face, 2 body', 'The first LoRA decides.'])
    expect(driverLines(null)).toEqual([])
  })
})

describe('the debounced check', () => {
  function fakeTimers() {
    const t = { now: 0, next: 1, jobs: new Map<number, { at: number; fn: () => void }>() }
    const timers: Timers = {
      set: (fn, ms) => { const id = t.next++; t.jobs.set(id, { at: t.now + ms, fn }); return id },
      clear: (h) => { t.jobs.delete(h as number) }
    }
    const advance = (ms: number) => {
      t.now += ms
      for (const [id, j] of [...t.jobs]) if (j.at <= t.now) { t.jobs.delete(id); j.fn() }
    }
    return { timers, advance }
  }
  it('asks once, for the last draft, after the pause', () => {
    const f = fakeTimers()
    const seen: string[] = []
    const d = new Debounce<string>(400, (v) => seen.push(v), f.timers)
    d.push('a')
    f.advance(300)
    d.push('b')
    f.advance(300)
    expect(seen).toEqual([])
    expect(d.pending).toBe(true)
    f.advance(100)
    expect(seen).toEqual(['b'])
    expect(d.pending).toBe(false)
  })
  it('can be cancelled', () => {
    const f = fakeTimers()
    const seen: string[] = []
    const d = new Debounce<string>(400, (v) => seen.push(v), f.timers)
    d.push('a')
    d.cancel()
    f.advance(1000)
    expect(seen).toEqual([])
  })
})

describe('Start', () => {
  it('uses a fresh key per press and the same key again when the reply of the same draft was lost', () => {
    let n = 0
    const a = new StartAttempt(() => `key-number-${++n}`)
    const k1 = a.begin('draft-1')
    a.settle('lost')
    expect(a.begin('draft-1')).toBe(k1) // a retry of a lost reply
    a.settle('busy')
    expect(a.begin('draft-1')).toBe(k1)
    expect(a.begin('draft-2')).not.toBe(k1) // another draft: another key
    a.settle('started')
    const k3 = a.begin('draft-2')
    a.settle('refused')
    expect(a.begin('draft-2')).not.toBe(k3) // an answer ends the attempt
  })
  it('keeps the key after a 502 unknown too (the server keeps its answer per key), and knows a held key', () => {
    let n = 0
    const a = new StartAttempt(() => `key-number-${++n}`)
    const k = a.begin('d')
    expect(a.holds('d')).toBe(true)
    a.settle('unknown')
    expect(a.holds('d')).toBe(true)
    expect(a.begin('d')).toBe(k)
    a.settle('maybe')
    expect(a.holds('d')).toBe(false)
  })
  it('makes keys the server accepts', () => {
    const a = new StartAttempt()
    expect(a.begin('x')).toMatch(/^[A-Za-z0-9_-]{8,80}$/)
  })
  it('reads the 200 answers: started, may have started, launch failed', () => {
    const base = { test_id: 't1', where: 'pc', message: 'Started test t1.', url: '/api/v1/tests/pc/t1', repeat: false }
    expect(interpretStart({ ...base, started: true })).toEqual({ kind: 'started', where: 'pc', id: 't1', message: 'Started test t1.', repeat: false })
    expect(interpretStart({ ...base, started: true, repeat: true })).toMatchObject({ kind: 'started', repeat: true })
    expect(interpretStart({ ...base, where: '4242', started: null, message: 'May have started on instance 4242 as test t1. Check that test before starting again.' }))
      .toEqual({ kind: 'maybe', where: '4242', id: 't1', message: 'May have started on instance 4242 as test t1. Check that test before starting again.' })
    expect(interpretStart({ ...base, started: false, message: 'The test did not launch.' })).toEqual({ kind: 'failed', where: 'pc', id: 't1', message: 'The test did not launch.' })
  })
  it('reads the errors: 409 not started and in progress, 502 unknown, 503 no tester, and no answer at all', () => {
    expect(interpretStartError(new ApiError(409, 'not_started', 'Not started: cuda:0 is busy (training).'))).toEqual({ kind: 'refused', message: 'Not started: cuda:0 is busy (training).' })
    expect(interpretStartError(new ApiError(409, 'in_progress', 'This start is still on its way.')).kind).toBe('busy')
    expect(interpretStartError(new ApiError(502, 'unknown', 'The folder could not be made.'))).toEqual({ kind: 'unknown', message: 'The folder could not be made.', where: null, id: null, started: null })
    // the 502 names the test it may have started (the server keeps this answer for the key)
    expect(interpretStartError(new ApiError(502, 'unknown', 'May have started.', { error: 'unknown', started: null, test_id: 't20261122-153012-a3f9', where: '4242', message: 'May have started.' })))
      .toEqual({ kind: 'unknown', message: 'May have started.', where: '4242', id: 't20261122-153012-a3f9', started: null })
    expect(interpretStartError(new ApiError(502, 'unknown', 'x', { started: true, test_id: '../x', where: 'elsewhere' }))).toMatchObject({ where: null, id: null, started: true })
    expect(interpretStartError(new ApiError(503, 'tester', 'Test LoRAs is not available here.')).kind).toBe('unavailable')
    expect(interpretStartError(new TypeError('Failed to fetch')).kind).toBe('lost')
    expect(interpretStartError(new ApiError(504, '504', 'The server answered 504')).kind).toBe('lost')
    expect(interpretStartError(new ApiError(400, 'bad_request', 'start_key: 8 to 80 letters.')).kind).toBe('error')
  })
})

function column(over: Partial<GridColumn> = {}): GridColumn {
  return { contestant: 'c1', label: 'Run A', kind: 'file', strength: 1, face: 70, body: 60, gold: null, combined: 66.5, n: 4, winner: false, best: false, ...over }
}

function view(over: Partial<TestView> = {}): TestView {
  return {
    id: 't1', where: 'pc', instance: null, url: '/api/v1/tests/pc/t1', name: 'LoRA test', created: '2026-11-30 06:00', state: 'rendering', state_text: 'Rendering',
    active: true, done: 3, total: 12, eta_text: '1:20 left', current: null, error: null, reason: null, can_stop: true,
    spec: { contestants: [{ id: 'c1', label: 'Run A', kind: 'file', run_id: 'a' }, { id: 'c2', label: 'Run B', kind: 'file', run_id: 'b' }, { id: 's1', label: 'soup c1+c2', kind: 'soup', of: ['c1', 'c2'], run_id: null }], prompts: [{ index: 0, text: 'p', kind: 'face' }], seeds: [1], strengths: [1], devices: ['cuda:0'], pictures: 3 },
    results: null, grid: { columns: [], rows: [] }, exports: { grid: [], scores: false, report: false }, ...over
  }
}

describe('the results page', () => {
  it('colours a contestant by its run on the page, and gives the rest the next free slots in order', () => {
    const cs = view().spec.contestants
    expect(assignSlots(cs, [{ id: 'history:b', slot: 3 }])).toEqual({ c1: 1, c2: 3, s1: 2 })
    expect(assignSlots(cs, [])).toEqual({ c1: 1, c2: 2, s1: 3 })
    // two files of one run: the first keeps the run's slot, the second takes a free one; a soup is never a run's
    const two = [{ id: 'c1', run_id: 'a', kind: 'file' }, { id: 'c2', run_id: 'a', kind: 'file' }, { id: 's1', run_id: null, kind: 'soup' }]
    expect(assignSlots(two, [{ id: 'history:a', slot: 2 }])).toEqual({ c1: 2, c2: 1, s1: 3 })
  })
  it('orders the columns by contestant with their slot, marks best and winner, and names rows and cells', () => {
    const cols = [column({ strength: 0.8 }), column({ strength: 1, best: true, winner: true }), column({ contestant: 'c2', label: 'Run B', strength: 0.8, best: true }), column({ contestant: 's1', label: 'soup c1+c2', kind: 'soup', strength: 1 })]
    const ord = orderColumns(cols, { c1: 1, c2: 3, s1: 2 })
    expect(ord.map((o) => [o.col.contestant, o.slot, o.index, o.first])).toEqual([['c1', 1, 0, true], ['c1', 1, 1, false], ['c2', 3, 2, true], ['s1', 2, 3, true]])
    expect(cols.map(columnMark)).toEqual(['', 'Winner', 'Best strength', ''])
    expect(rowTitle({ prompt_index: 1, kind: 'body', seed: 7 })).toBe('Prompt 2, body, seed 7')
    expect(cellScores({ face: 70, body: null, gold: null, combined: 66.54, img: 'x' })).toBe('combined 66.5 | face 70.0')
    expect(cellScores(null)).toBe('')
  })
  it('keeps every column with its own cell when the server order is not grouped by contestant, and sorts the strengths', () => {
    // the server sent c1 0.8, c2 0.8, c1 1.2, c2 1.0, c1 1.0: the cells of a row come in that order
    const cols = [
      column({ strength: 0.8 }), column({ contestant: 'c2', label: 'Run B', strength: 0.8 }), column({ strength: 1.2 }),
      column({ contestant: 'c2', label: 'Run B', strength: 1 }), column({ strength: 1 })
    ]
    const ord = orderColumns(cols, { c1: 1, c2: 2 })
    expect(ord.map((o) => [o.col.contestant, o.col.strength, o.index])).toEqual([['c1', 0.8, 0], ['c1', 1, 4], ['c1', 1.2, 2], ['c2', 0.8, 1], ['c2', 1, 3]])
    expect(ord.map((o) => o.first)).toEqual([true, false, false, true, false])
    const cells = cols.map((c) => `${c.contestant}@${c.strength}`) // what a row's cells hold, by the server's index
    expect(ord.map((o) => cells[o.index])).toEqual(ord.map((o) => `${o.col.contestant}@${o.col.strength}`))
  })
  it('says the winner, the best strengths and the notes', () => {
    const r: ViewResults = { complete: true, scale: 'references', scale_note: 'On the references scale.', best_strength: { c1: 1, c2: 0.8, s1: null }, winner: { contestant: 'c1', strength: 1, combined: 66.54, label: 'Run A' }, render: null }
    const v = view()
    expect(winnerLine(r)).toBe('Winner: Run A at strength 1.0, combined 66.5')
    expect(winnerLine({ ...r, winner: null })).toBe('No winner: nothing was scored.')
    expect(winnerLine(null)).toBeNull()
    expect(bestLine(r, v.spec.contestants)).toBe('Best strength: Run A 1.0 | Run B 0.8')
    expect(bestLine({ ...r, best_strength: {} }, v.spec.contestants)).toBeNull()
  })
  it('shows the progress and the badge', () => {
    expect(progressPct({ done: 3, total: 12 })).toBe(25)
    expect(progressPct({ done: 0, total: 0 })).toBe(0)
    expect(stateLook('done', 'Done').cls).toBe('rz-badge--ok')
    expect(stateLook('failed', 'Failed').cls).toBe('rz-badge--danger')
    expect(stateLook('stopped', 'Stopped').cls).toBe('rz-badge--warn')
    expect(stateLook('rendering', 'Rendering').cls).toBe('rz-badge--accent')
    expect(stateLook('lost', 'Lost on the instance')).toEqual({ cls: 'rz-badge--danger', label: 'Lost on the instance' })
    expect(stateLook('unknown', '')).toEqual({ cls: '', label: 'unknown' })
    // a lost instance test has no copy to wait for
    expect(pollDelay(view({ instance: '4242', active: false, state: 'lost', pulled: false }), 0)).toBeNull()
    expect(headerNotes(view({ instance: '4242', contact: { state: 'ok', last_answer: null, last_try: null, error: null, retry_in: null, pull_error: null, note: 'The instance does not have this test any more.' } })))
      .toEqual(['The instance does not have this test any more.'])
    expect(headerNotes(view({ state: 'failed', error: 'The renderer stopped.', active: false }))).toEqual(['The renderer stopped.'])
    expect(headerNotes(view({ state: 'refused', reason: 'Not enough memory.', active: false }))).toEqual(['Not enough memory.'])
  })
  it('reads again every 2 s while a test of this PC runs, every 5 s while an instance test is not copied here, and then stops', () => {
    expect(pollDelay(null)).toBeNull()
    expect(pollDelay(view())).toBe(2000)
    expect(pollDelay(view({ active: false, state: 'done' }))).toBeNull()
    const inst = view({ instance: '4242', where: '4242', active: false, state: 'done', pulled: true, unconfirmed: false })
    expect(pollDelay(inst)).toBeNull()
    expect(pollDelay({ ...inst, active: true })).toBe(5000)
    expect(pollDelay({ ...inst, pulled: false })).toBe(5000)
    expect(pollDelay({ ...inst, unconfirmed: true })).toBe(5000)
  })
  it('stops asking about a copy that does not arrive, sooner when it has an error, and waits longer while the instance does not answer', () => {
    const inst = view({ instance: '4242', where: '4242', active: false, state: 'done', pulled: false, unconfirmed: false })
    expect(pollDelay(inst, 0)).toBe(5000)
    expect(pollDelay(inst, 5)).toBe(5000)
    expect(pollDelay(inst, 6)).toBe(15000)
    expect(pollDelay(inst, COPY_TRIES - 1)).toBe(15000)
    expect(pollDelay(inst, COPY_TRIES)).toBeNull()
    const bad = { ...inst, contact: { state: 'ok' as const, last_answer: null, last_try: null, error: null, retry_in: null, pull_error: 'A link was in the way.' } }
    expect(pollDelay(bad, COPY_TRIES_AFTER_ERROR - 1)).toBe(5000)
    expect(pollDelay(bad, COPY_TRIES_AFTER_ERROR)).toBeNull()
    expect(gaveUpText(bad)).toContain('A link was in the way.')
    expect(gaveUpText({ ...inst, unconfirmed: true })).toContain('whether the test started on instance 4242')
    // a running test is followed for as long as it runs; a silent instance is asked less often (its own retry_in, at most 2 min)
    const silent = { ...inst, active: true, contact: { state: 'no_answer' as const, last_answer: null, last_try: null, error: null, retry_in: 40, pull_error: null } }
    expect(pollDelay(silent, 99)).toBe(40000)
    expect(pollDelay({ ...silent, contact: { ...silent.contact, retry_in: 900 } })).toBe(120000)
    expect(pollDelay({ ...silent, contact: { ...silent.contact, retry_in: 1 } })).toBe(5000)
  })
  it('says how the instance is doing', () => {
    const at = (h: number, m: number) => new Date(2026, 10, 30, h, m).getTime() / 1000
    const inst = (c: Partial<NonNullable<TestView['contact']>>) => view({ instance: '4242', contact: { state: 'ok', last_answer: null, last_try: null, error: null, retry_in: null, pull_error: null, ...c } })
    expect(contactText(view())).toBeNull()
    expect(contactText(inst({ state: 'checking' }))).toBe('Checking instance 4242')
    expect(contactText(inst({ state: 'waiting' }))).toBe('Waiting to ask instance 4242')
    expect(contactText(inst({ state: 'ok', last_answer: at(12, 5) }))).toBe('Instance 4242 answered at 12:05')
    expect(contactText(inst({ state: 'no_answer', last_answer: at(12, 3), retry_in: 40 }))).toBe('Instance 4242 did not answer since 12:03; trying again in 40 s')
    expect(contactText(inst({ state: 'no_answer', last_try: at(9, 0) }))).toBe('Instance 4242 did not answer since 09:00')
    expect(contactText(view({ instance: '4242', contact: null }))).toBe('Instance 4242')
    expect(headerNotes(inst({ pull_error: 'A link was in the way.' }))).toEqual(['The finished test could not be copied here: A link was in the way.'])
    expect(headerNotes(view({ unconfirmed: true, instance: '4242' }))[0]).toContain('could not tell whether the test started on instance 4242')
  })
})

describe('Pick this file', () => {
  const info = (over: Partial<PickInfo> = {}): PickInfo => ({ run_id: 'mia-1', file: 'mia_000900.safetensors', label: '000900', step: 900, strength: 1, where: 'pc', local: true, instance: null, job: 'mia', fetched: null, ...over })
  it('notes the strength of the column', () => {
    expect(pickNote(column({ strength: 1, best: true }))).toBe('Best strength 1.0')
    expect(pickNote(column({ strength: 1.2 }))).toBe('Strength 1.2')
  })
  it('opens the run on This PC with the exact file', () => {
    expect(pickPlan(info())).toEqual({ mode: 'run', runId: 'history:mia-1', file: 'mia_000900.safetensors' })
  })
  it('offers the download from the instance until the file is here, then Download and Copy to ComfyUI', () => {
    const urls = { download: '/api/v1/tests/fetched/4242/mia/f.safetensors', comfyui: '/api/v1/tests/fetched/4242/mia/f.safetensors/comfyui' }
    expect(pickPlan(info({ instance: '4242', where: '4242', local: false }))).toEqual({ mode: 'download', instance: '4242', job: 'mia', file: 'mia_000900.safetensors' })
    expect(pickPlan(info({ instance: '4242', where: '4242', local: true, fetched: urls }))).toEqual({ mode: 'fetched', instance: '4242', file: 'mia_000900.safetensors', ...urls })
  })
  it('does not offer a soup', () => {
    expect(pickBlocked({ kind: 'soup' })).toContain('soup')
    expect(pickBlocked({ kind: 'file' })).toBeNull()
    expect(pickBlocked({ kind: 'file', run_id: 'a' })).toBeNull()
  })
  it('does not offer a file that is from no run (a loose folder), up front', () => {
    expect(pickBlocked({ kind: 'file', run_id: null })).toContain('not from a run')
    expect(pickBlocked({ kind: 'file', run_id: null, source: 'drive' })).toBeNull()
  })
  it('follows the download to the end', () => {
    expect(downloadPct({ state: 'running', frac: 0.456 })).toBe(46)
    expect(downloadPct({ state: 'running', frac: null })).toBeNull()
    expect(downloadPct({ state: 'done', frac: null })).toBe(100)
  })
})

describe('Blind compare of two columns', () => {
  const cols = [column({ strength: 0.8 }), column({ strength: 1, best: true }), column({ contestant: 'c2', label: 'Run B', strength: 1, best: true, winner: true })]
  it('starts with the winner against the best of another LoRA', () => {
    expect(blindDefaults(cols)).toEqual([{ contestant: 'c2', strength: 1 }, { contestant: 'c1', strength: 1 }])
    expect(blindDefaults([cols[0], cols[1]])).toEqual([{ contestant: 'c1', strength: 1 }, { contestant: 'c1', strength: 0.8 }])
    expect(blindDefaults([cols[0]])).toBeNull()
  })
  it('refuses the same column twice and a column the test does not have', () => {
    const a = { contestant: 'c1', strength: 0.8 }
    expect(blindProblem(a, a, cols)).toBe('Pick two different columns.')
    expect(blindProblem(a, { contestant: 'c1', strength: 1 }, cols)).toBeNull()
    expect(blindProblem(a, { contestant: 'c9', strength: 1 }, cols)).toBe('Pick two columns of this test.')
    expect(blindProblem(null, a, cols)).toBe('Pick two columns of this test.')
    expect(colKey({ contestant: 'c1', strength: 1 })).toBe('c1@1')
    // two strengths that read the same to two decimals are still two columns
    const close = [column({ strength: 0.801 }), column({ strength: 0.804 })]
    expect(colKey(close[0])).not.toBe(colKey(close[1]))
    expect(blindProblem(close[0], close[1], close)).toBeNull()
  })
  it('lists the grid picture pages', () => {
    expect(gridPages('pc', 't1', 1)).toEqual(['/api/v1/tests/pc/t1/file/grid'])
    expect(gridPages('4242', 't1', 3)).toEqual(['/api/v1/tests/4242/t1/file/grid', '/api/v1/tests/4242/t1/file/grid?page=2', '/api/v1/tests/4242/t1/file/grid?page=3'])
  })
})

describe('framing, clarity, copies and the suggestion', () => {
  const results = (over: Partial<ViewResults> = {}): ViewResults => ({
    complete: true, scale: 'run', scale_note: null, best_strength: { c1: 1 }, winner: null, render: null,
    measures: { clarity: { ok: true, note: null }, framing: { ok: true, note: null }, copy: { ok: false, note: 'The copy check is off.' } },
    suggested: { contestant: 'c1', strength: 0.8, label: 'Run A', why: 'Framing kept 7 of 8, not soft.', not_checked: ['copies'] }, ...over
  })
  it('asks for the render without the LoRA by default, also for a form kept from before the box existed', () => {
    const s = initialState(options())
    expect(s.base).toBe(true)
    expect(draftOf(toggleBase(s)).draft.base).toBe(false)
    const { base: _, ...kept } = s
    expect(restoreState(kept as typeof s, options()).base).toBe(true)
    expect(restoreState(toggleBase(s), options()).base).toBe(false)
  })
  it('says the suggestion is advice, what was not checked and why a measure is missing', () => {
    expect(suggestionLines(results())).toEqual([
      'Suggested (advice): Run A at strength 0.8. Framing kept 7 of 8, not soft.', 'Not checked: copies.', 'The copy check is off.'
    ])
    expect(suggestionLines(results({ suggested: { contestant: null, strength: null, why: 'Nothing passed.', not_checked: [] }, measures: null }))).toEqual(['No suggestion: Nothing passed.'])
    expect(suggestionLines(results({ suggested: null }))).toEqual([])
    expect(suggestionLines({ complete: true, scale: 'run', scale_note: null, best_strength: {}, winner: null, render: null })).toEqual([]) // an old test
  })
  it('names the strength 0 column as no LoRA and never calls it a save', () => {
    expect(colName(column({ strength: 0 }))).toBe('No LoRA')
    expect(colLabel(column({ strength: 0 }))).toBe('No LoRA')
    const winner = { contestant: 'c1', strength: 0, combined: 70, label: 'Run A' }
    expect(winnerLine(results({ winner }))).toBe('Winner: no LoRA (strength 0), combined 70.0. No save scored higher.')
    expect(bestLine(results({ best_strength: { c1: 0 } }), [{ id: 'c1', label: 'Run A', kind: 'file', run_id: 'a' }])).toBe('Best strength: Run A none (no LoRA scored highest)')
  })
  it('claims nothing about the saves of a stopped test, which may never have been rendered', () => {
    const winner = { contestant: 'c1', strength: 0, combined: 70, label: 'Run A' }
    const stopped = results({ complete: false, winner, best_strength: { c1: 0 } })
    expect(winnerLine(stopped)).toBe('Winner: no LoRA (strength 0), combined 70.0')
    expect(bestLine(stopped, [{ id: 'c1', label: 'Run A', kind: 'file', run_id: 'a' }])).toBe('Best strength: Run A none')
  })
  it('marks a lost framing, a soft column and copies in words', () => {
    const col = column({ soft: true, copied: 2, copy_limit: 0.5 })
    const cell: GridCell = { face: null, body: null, gold: null, combined: 60, img: '/x', clarity: 12, kept: false, copy: 0.9, copy_of: 'a.png' }
    expect(columnMarks(col)).toEqual(['Soft', '2 copies'])
    expect(cellMarks(cell, col)).toEqual(['framing lost', 'copy'])
    expect(cellMarks({ ...cell, kept: null, copy: 0.4 }, col)).toEqual([])
    expect(framingText({ kept: 7, counted: 8, base_miss: 0 })).toBe('7 of 8')
    expect(framingText(null)).toBe('-')
    expect(cellScores(cell)).toBe('combined 60.0 | clarity 12.0 | framing lost | closest photo 0.90 (a.png)')
  })
})

describe('Also load', () => {
  it('starts empty, holds up to four rows, and a form kept from before it has none', () => {
    let s = initialState(options())
    expect(s.companions).toEqual([])
    for (let i = 0; i < 6; i++) s = addCompanion(s)
    expect(s.companions).toHaveLength(MAX_COMPANIONS)
    expect(removeCompanion(s, s.companions[0].uid).companions).toHaveLength(MAX_COMPANIONS - 1)
    const old = { ...initialState(options()) } as Record<string, unknown>
    delete old.companions
    expect(restoreState(old as unknown as PanelState, options()).companions).toEqual([])
  })

  it('goes into the draft with number strengths; rows without a file are left out, and a word as strength is a problem', () => {
    let s = addCompanion(addCompanion(initialState(options())))
    expect(draftOf(s).draft).not.toHaveProperty('companions')
    s = setCompanion(s, s.companions[0].uid, { path: '  loras/detail.safetensors ', strength: '0.6' })
    expect(draftOf(s).draft.companions).toEqual([{ path: 'loras/detail.safetensors', strength: 0.6 }])
    s = setCompanion(s, s.companions[0].uid, { strength: '' })
    expect(draftOf(s).problems).toEqual(["Also load: '' is not a number"])
  })

  it('names strength 0 as no tested LoRA, says how much matched, and shows the warnings while the test runs', () => {
    expect(colName({ label: 'x', strength: 0 }, true)).toBe('No tested LoRA')
    expect(colLabel({ label: 'x', strength: 0 }, true)).toBe('No tested LoRA')
    expect(colName({ label: 'x', strength: 1 }, true)).toBe('x')
    const r = { complete: true, winner: { contestant: 'c1', strength: 0, combined: 50, label: 'x' }, best_strength: { c1: 0 }, companions: [{ name: 'd', strength: 1 }] } as unknown as ViewResults
    expect(winnerLine(r)).toContain('no tested LoRA (strength 0)')
    expect(bestLine(r, [{ id: 'c1', label: 'x', kind: 'file', run_id: null }])).toContain('no tested LoRA scored highest')
    expect(companionLine({ name: 'd.safetensors', strength: 0.6, matched: 120, missed: 4 })).toBe('d.safetensors at strength 0.60: 120 of 124 layers matched.')
    expect(companionLine({ name: 'd', strength: 1, matched: null, missed: null })).toContain('was not recorded')
    expect(headerNotes(view({ active: true, notes: ['partial'] }))).toContain('Warning: partial')
    expect(headerNotes(view({ active: false, notes: ['partial'] }))).not.toContain('Warning: partial')
  })
})
