import type { LikenessRecord, LikenessResult, Person, PictureScore } from '@shared/likeness'
import type { TestRun, TestStatus } from '@shared/types'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { FAKE_RECIPES, sampleSettings } from '@renderer/dev/fakeStudio'
import { GRID_CELL_MAX, GRID_METRICS, GRID_SIDE_MAX, SCORE_MIN_CELL_W, cellX, cellY, layoutGrid, rowY } from '@renderer/lib/grid'
import { renderGridPng } from '@renderer/lib/gridDraw'
import { startEvents } from '@renderer/stores/events'
import { setGridRenderer, useTests } from '@renderer/stores/tests'
import { boot, teardown, type Harness } from './helpers'

const PNG = new Uint8Array([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a, 0, 0, 0, 13, 0x49, 0x48, 0x44, 0x52, 0, 0, 4, 0, 0, 0, 2, 0])
const ANNA: Person = { id: 'p1', name: 'Anna', photos: ['C:\\a'], bodyPhotos: [] }

// ---------------------------------------------------------------------------------------------
// Layout
// ---------------------------------------------------------------------------------------------
describe('the grid layout without scores is what it always was', () => {
  it('has the same numbers, and no score line', () => {
    const l = layoutGrid({ cols: 3, rows: 2, cellW: 256, cellH: 256, detailLines: 2 })
    // header 24 + 42 + 2 x 28 + 12 = 134, column labels 2 x 24 + 12 = 60, bottom pad 24
    expect(l).toMatchObject({ width: 48 + 240 + 3 * 256 + 2 * 8, height: 134 + 60 + 24 + 2 * 256 + 8, colLabelH: 60, rowH: 256, scoreH: 0, avgH: 0 })
    expect(cellY(l, 1)).toBe(rowY(l, 1))
  })

  it('an explicit scores: false is the same layout', () => {
    const a = layoutGrid({ cols: 5, rows: 7, cellW: 1024, cellH: 1536, detailLines: 3 })
    expect(layoutGrid({ cols: 5, rows: 7, cellW: 1024, cellH: 1536, detailLines: 3, scores: false })).toEqual(a)
  })
})

describe('the grid layout with scores', () => {
  it('adds a line under each picture and one under each column label', () => {
    const l = layoutGrid({ cols: 3, rows: 2, cellW: 256, cellH: 256, detailLines: 3, scores: true })
    expect(l).toMatchObject({ scoreH: GRID_METRICS.scoreLine, avgH: GRID_METRICS.avgLine, cellW: 256, cellH: 256, rowH: 256 + GRID_METRICS.scoreLine })
    expect(l.colLabelH).toBe(60 + GRID_METRICS.avgLine)
    expect(l.height).toBe(l.headerH + l.colLabelH + GRID_METRICS.pad + 2 * l.rowH + GRID_METRICS.gap)
  })

  const cases = [
    { cols: 3, rows: 2, cellW: 256, cellH: 256 },
    { cols: 4, rows: 4, cellW: 1024, cellH: 1536 },
    { cols: 10, rows: 40, cellW: 1024, cellH: 1024 },
    { cols: 2, rows: 400, cellW: 512, cellH: 512 },
    { cols: 400, rows: 2, cellW: 512, cellH: 512 },
    { cols: 12, rows: 300, cellW: 1024, cellH: 1536 },
    { cols: 3, rows: 3, cellW: 100, cellH: 80 }
  ]
  for (const c of cases) {
    it(`keeps the score line inside its row and the picture inside the side limit: ${c.cols} x ${c.rows} at ${c.cellW} x ${c.cellH}`, () => {
      const l = layoutGrid({ ...c, detailLines: 3, scores: true })
      expect(l.width).toBeLessThanOrEqual(GRID_SIDE_MAX)
      expect(l.height).toBeLessThanOrEqual(GRID_SIDE_MAX)
      expect(Math.max(l.cellW, l.cellH)).toBeLessThanOrEqual(GRID_CELL_MAX)
      for (const row of [0, c.rows - 1]) {
        // picture and score line stay in the row's own slot, so they never touch the next row
        expect(cellY(l, row)).toBeGreaterThanOrEqual(rowY(l, row))
        expect(cellY(l, row) + l.cellH + l.scoreH).toBeLessThanOrEqual(rowY(l, row) + l.rowH)
      }
      const last = c.rows - 1
      expect(rowY(l, last) + l.rowH + l.pad).toBe(l.height)
      expect(l.originX + (c.cols - 1) * (l.cellW + l.gap) + l.cellW + l.pad).toBe(l.width)
      expect(cellX(l, 0)).toBe(l.originX)
    })
  }

  it('drops the score line, and the average, when the cells come out too small', () => {
    // 400 columns: each cell is far below the width a score needs
    const l = layoutGrid({ cols: 400, rows: 2, cellW: 512, cellH: 512, detailLines: 2, scores: true })
    expect(l.cellW).toBeLessThan(SCORE_MIN_CELL_W)
    expect(l).toMatchObject({ scoreH: 0, avgH: 0 })
    // and then it is exactly the layout without scores
    expect(l).toEqual(layoutGrid({ cols: 400, rows: 2, cellW: 512, cellH: 512, detailLines: 2 }))
  })

  it('keeps crowded rows working with the extra line', () => {
    const l = layoutGrid({ cols: 2, rows: 400, cellW: 512, cellH: 512, detailLines: 2, scores: true })
    expect(l.height).toBeLessThanOrEqual(GRID_SIDE_MAX)
    expect(l.rowLabelLines).toBeGreaterThanOrEqual(1)
    expect(l.rowH).toBeGreaterThanOrEqual(l.cellH + l.scoreH)
  })
})

// ---------------------------------------------------------------------------------------------
// Drawing
// ---------------------------------------------------------------------------------------------
interface Drawn {
  texts: string[]
  size: { width: number; height: number } | null
}
let drawn: Drawn

class RecordingCanvas {
  constructor(
    readonly width: number,
    readonly height: number
  ) {
    drawn.size = { width, height }
  }
  getContext(): unknown {
    const store: Record<string | symbol, unknown> = {}
    return new Proxy(store, {
      get: (t, k) => {
        if (k === 'measureText') return (s: string) => ({ width: s.length * 8 })
        if (k === 'fillText') return (text: string) => drawn.texts.push(text)
        return k in t ? t[k] : () => undefined
      },
      set: (t, k, v) => {
        t[k] = v
        return true
      }
    })
  }
  async convertToBlob(): Promise<Blob> {
    return new Blob([PNG])
  }
}

function gridStatus(cols = 2, rows = 2, states: TestStatus['cells'][number]['state'][] = []): TestStatus {
  const base = sampleSettings(FAKE_RECIPES[0], 1, 'a lighthouse', [])
  const cells: TestRun['cells'] = []
  for (let row = 0; row < rows; row++) for (let col = 0; col < cols; col++) cells.push({ col, row, jobId: `j${row}-${col}` })
  const run: TestRun = {
    id: 't1',
    createdAt: 0,
    spec: { name: 'Draw', base, x: { kind: 'steps', values: Array.from({ length: cols }, (_c, i) => i + 1) }, seeds: [1, 2].slice(0, rows), gpu: 'both' },
    cols: Array.from({ length: cols }, (_c, i) => `${i + 1} steps`),
    rows: Array.from({ length: rows }, (_r, i) => `seed ${i + 1}`),
    cells
  }
  return { run, needsGrid: true, cells: cells.map((_c, i) => ({ state: states[i] ?? 'done', itemId: `item${i}` })) }
}

function scoresFor(status: TestStatus, overall: number[]): LikenessResult {
  const cells: PictureScore[] = status.run.cells.map((c) => ({ face: overall[c.col] + 3, secondFace: null, body: 70, overall: overall[c.col], overallSecond: null }))
  return {
    at: 5,
    trainerVersion: '4.117.0',
    secondFace: false,
    cells,
    columns: status.run.cols.map((_c, i) => ({ face: overall[i], secondFace: null, body: 70, overall: overall[i], overallSecond: null, pictures: 2, withFace: 2, min: overall[i], max: overall[i], baseline: false })),
    zeroPoint: 'default',
    references: { faceUsed: 8, faceFound: 8, bodyUsed: 0, bodyFound: 0 },
    scale: { face: [0, 100], secondFace: null, body: null },
    signature: 's',
    notes: []
  }
}

describe('renderGridPng with and without scores', () => {
  beforeEach(() => {
    drawn = { texts: [], size: null }
    vi.stubGlobal('OffscreenCanvas', RecordingCanvas)
    vi.stubGlobal('createImageBitmap', async () => ({ width: 8, height: 8, close: () => undefined }))
    vi.stubGlobal('fetch', async () => ({ ok: true, status: 200, blob: async () => new Blob(['x']) }))
  })
  afterEach(() => vi.unstubAllGlobals())
  const opts = { recipeLabel: 'Test', mediaUrl: (id: string) => `studio-media://item/${id}`, retryDelayMs: 0 }

  it('draws as it always did without scores: same size, no score text', async () => {
    const status = gridStatus()
    await renderGridPng(status, opts)
    const expected = layoutGrid({ cols: 2, rows: 2, cellW: Number(status.run.spec.base.values.width) || 1024, cellH: Number(status.run.spec.base.values.height) || 1024, detailLines: 2 })
    expect(drawn.size).toEqual({ width: expected.width, height: expected.height })
    expect(drawn.texts.some((t) => /average|avg|face|Best|Too close/.test(t))).toBe(false)
    expect(drawn.texts).toEqual(expect.arrayContaining(['Draw', '1 steps', '2 steps', 'seed 1']))
  })

  it('draws the answer, the averages and a score line under each picture', async () => {
    const status = gridStatus(2, 2)
    drawn.texts = []
    await renderGridPng(status, { ...opts, scores: scoresFor(status, [60, 70]) })
    expect(drawn.texts).toEqual(expect.arrayContaining(['Best: 2 steps, by 10.0 points. Weak result: too few pictures to rely on.']))
    expect(drawn.texts).toEqual(expect.arrayContaining(['average 60.0', 'average 70.0']))
    expect(drawn.texts.filter((t) => t === '60.0  face 63  body 70')).toHaveLength(2)
    expect(drawn.texts.filter((t) => t === '70.0  face 73  body 70')).toHaveLength(2)
  })

  it('draws the faces alone when the body scores are near 0 everywhere', async () => {
    const status = gridStatus(2, 2)
    drawn.texts = []
    const made = scoresFor(status, [40, 50])
    const raw = {
      ...made,
      cells: made.cells.map((s) => s && { ...s, body: 1 }),
      columns: made.columns.map((c, i) => ({ ...c, face: [57, 71][i], body: 1 }))
    }
    await renderGridPng(status, { ...opts, scores: raw })
    expect(drawn.texts).toEqual(expect.arrayContaining(['average 57.0', 'average 71.0']))
    expect(drawn.texts.some((t) => t.includes('Faces only'))).toBe(true)
    expect(drawn.texts.some((t) => t.includes('body'))).toBe(false)
  })

  it('is taller by the score lines and one header line, and still draws the labels', async () => {
    const status = gridStatus(2, 2)
    await renderGridPng(status, opts)
    const plain = drawn.size!
    drawn.texts = []
    await renderGridPng(status, { ...opts, scores: scoresFor(status, [60, 70]) })
    const withScores = drawn.size!
    // one detail line (28), the average line (24) and a score line per row (2 x 24)
    expect(withScores.height - plain.height).toBe(GRID_METRICS.detailLine + GRID_METRICS.avgLine + 2 * GRID_METRICS.scoreLine)
    expect(withScores.width).toBe(plain.width)
    expect(drawn.texts).toEqual(expect.arrayContaining(['Draw', '1 steps', '2 steps', 'seed 1', 'seed 2']))
  })

  it('writes no face instead of a number', async () => {
    const status = gridStatus(2, 1)
    const r = scoresFor(status, [60, 70])
    r.cells[1] = { face: null, secondFace: null, body: 70, overall: null, overallSecond: null, faceNote: 'no face' }
    await renderGridPng(status, { ...opts, scores: r })
    expect(drawn.texts).toEqual(expect.arrayContaining(['no face  body 70']))
  })

  it('skips the score of a cell that has no picture', async () => {
    const status = gridStatus(2, 1, ['done', 'failed'])
    const r = scoresFor(status, [60, 70])
    r.cells[1] = null as never
    await renderGridPng(status, { ...opts, scores: r })
    expect(drawn.texts.filter((t) => t.startsWith('70.0'))).toHaveLength(0)
  })

  it('draws no score line under a cell that has no picture any more, even with a score for it', async () => {
    const status = gridStatus(2, 1, ['done', 'gone'])
    status.cells[1] = { state: 'gone' }
    await renderGridPng(status, { ...opts, scores: scoresFor(status, [60, 70]) })
    expect(drawn.texts.filter((t) => t.startsWith('60.0'))).toHaveLength(1)
    expect(drawn.texts.filter((t) => t.startsWith('70.0'))).toHaveLength(0)
  })

  it('leaves the scores out when they do not belong to this test', async () => {
    const status = gridStatus(2, 2)
    const other = scoresFor(gridStatus(3, 2), [1, 2, 3])
    await renderGridPng(status, { ...opts, scores: other })
    expect(drawn.texts.some((t) => /average|Best/.test(t))).toBe(false)
  })

  it('shortens the score text in a narrow cell', async () => {
    // a wide test: 40 columns make each cell about 100 px, too narrow for the whole line (8 px per character here)
    const status = gridStatus(40, 1)
    const r = scoresFor(status, Array.from({ length: 40 }, (_c, i) => 50 + i * 0.5))
    await renderGridPng(status, { ...opts, scores: r })
    const lines = drawn.texts.filter((t) => /^\d\d\.\d/.test(t))
    expect(lines.length).toBeGreaterThan(0)
    expect(lines.every((t) => t.length * 8 <= layoutGrid({ cols: 40, rows: 1, cellW: 1024, cellH: 1024, detailLines: 3, scores: true }).cellW)).toBe(true)
  })
})

// ---------------------------------------------------------------------------------------------
// The store asks for the scores right before drawing
// ---------------------------------------------------------------------------------------------
let h: Harness
let stop: () => void

describe('drawGrid and the likeness scores', () => {
  beforeEach(async () => {
    h = await boot()
    stop = startEvents()
  })
  afterEach(() => {
    stop()
    teardown()
  })

  async function startTest(): Promise<string> {
    useTests.getState().takeFromCreate()
    const s = useTests.getState()
    await s.run({ name: 'Scored', base: s.base!, x: { kind: 'steps', values: [4, 8] }, seeds: [1], gpu: 'both' })
    return useTests.getState().tests[0].run.id
  }
  async function finish(): Promise<void> {
    while (h.fake.fake.advanceTests()) await Promise.resolve()
  }
  function record(testId: string, at = 9, phase: LikenessRecord['phase'] = 'done'): LikenessRecord {
    const status = useTests.getState().tests.find((t) => t.run.id === testId)!
    const rec: LikenessRecord = { testId, person: ANNA, phase, result: scoresFor(status, [60, 70]) }
    rec.result!.at = at
    return rec
  }

  it('draws without scores when the test has no record, and saves without scoresAt', async () => {
    const render = vi.fn(async (_s: TestStatus, _o: { scores?: LikenessResult }) => PNG)
    setGridRenderer(render)
    const id = await startTest()
    await finish()
    await vi.waitFor(() => expect(h.fake.fake.state.savedGrids[id]).toEqual(PNG))
    expect(h.fake.fake.state.calls).toContain(`likeness.get:${id}`)
    expect(render.mock.calls[0][1]).not.toHaveProperty('scores')
    expect(h.fake.fake.state.likeness.savedScoresAt[id]).toBeUndefined()
  })

  it('passes the record result to the drawing and its time to saveGrid', async () => {
    const render = vi.fn(async (_s: TestStatus, _o: { scores?: LikenessResult }) => PNG)
    setGridRenderer(render)
    const id = await startTest()
    h.fake.fake.state.likeness.records = [record(id, 1234)]
    await finish()
    await vi.waitFor(() => expect(h.fake.fake.state.savedGrids[id]).toEqual(PNG))
    expect(render.mock.calls[0][1].scores).toEqual(record(id, 1234).result)
    expect(h.fake.fake.state.likeness.savedScoresAt[id]).toBe(1234)
  })

  it('draws without scores when the scores cannot be read, and tells nobody', async () => {
    const render = vi.fn(async (_s: TestStatus, _o: { scores?: LikenessResult }) => PNG)
    setGridRenderer(render)
    const id = await startTest()
    h.fake.fake.state.likeness.records = [record(id)]
    h.fake.fake.state.likeness.failGet = true
    await finish()
    await vi.waitFor(() => expect(h.fake.fake.state.savedGrids[id]).toEqual(PNG))
    expect(render.mock.calls[0][1]).not.toHaveProperty('scores')
    expect(h.errors).toEqual([])
  })

  it('does not use the scores of a test that is being scored again', async () => {
    const render = vi.fn(async (_s: TestStatus, _o: { scores?: LikenessResult }) => PNG)
    setGridRenderer(render)
    const id = await startTest()
    h.fake.fake.state.likeness.records = [record(id, 9, 'scoring')]
    await finish()
    await vi.waitFor(() => expect(render).toHaveBeenCalledTimes(1))
    expect(render.mock.calls[0][1]).not.toHaveProperty('scores')
  })

  /** The list as main sends it while scoring holds the grid back (or after it): the same test, with needsGrid set. */
  function listWith(needsGrid: boolean): TestStatus[] {
    return structuredClone(h.fake.fake.state.tests).map((t) => ({ ...t, needsGrid }))
  }

  it('throws a drawing away when scoring began while it was rendered, and draws again with the new scores', async () => {
    let release: (png: Uint8Array) => void = () => undefined
    const render = vi.fn((_s: TestStatus, _o: { scores?: LikenessResult }) =>
      render.mock.calls.length === 1 ? new Promise<Uint8Array>((r) => (release = r)) : Promise.resolve(PNG)
    )
    setGridRenderer(render)
    const id = await startTest()
    await finish()
    await vi.waitFor(() => expect(render).toHaveBeenCalledTimes(1))
    // scoring begins (the grid is held back), makes its scores, and the grid is needed again: all before the first render ends
    useTests.getState().setTests(listWith(false))
    h.fake.fake.state.likeness.records = [record(id, 88)]
    useTests.getState().setTests(listWith(true))
    release(PNG)
    await vi.waitFor(() => expect(render).toHaveBeenCalledTimes(2))
    await vi.waitFor(() => expect(h.fake.fake.state.likeness.savedScoresAt[id]).toBe(88))
    expect(render.mock.calls[1][1].scores?.at).toBe(88)
    expect(h.errors).toEqual([])
    expect(Object.keys(useTests.getState().gridErrors)).toEqual([])
  })

  it('throws the drawing away without a word when scoring is under way at the end of the render', async () => {
    let release: (png: Uint8Array) => void = () => undefined
    const render = vi.fn(() => new Promise<Uint8Array>((r) => (release = r)))
    setGridRenderer(render)
    const id = await startTest()
    await finish()
    await vi.waitFor(() => expect(render).toHaveBeenCalledTimes(1))
    useTests.getState().setTests(listWith(false))
    release(PNG)
    await new Promise((r) => setTimeout(r, 10))
    expect(h.fake.fake.state.savedGrids[id]).toBeUndefined()
    expect(h.errors).toEqual([])
    expect(useTests.getState().gridDrawing).toEqual({})
    expect(render).toHaveBeenCalledTimes(1)
  })

  it('treats a saveGrid that is refused during scoring like a thrown-away drawing', async () => {
    const render = vi.fn(async (_s: TestStatus, _o: { scores?: LikenessResult }) => PNG)
    setGridRenderer(render)
    h.fake.tests.saveGrid = async () => {
      useTests.getState().setTests(listWith(false))
      throw new Error('Scores are being made')
    }
    const id = await startTest()
    await finish()
    await vi.waitFor(() => expect(render).toHaveBeenCalledTimes(1))
    await vi.waitFor(() => expect(useTests.getState().gridDrawing).toEqual({}))
    expect(h.errors).toEqual([])
    expect(useTests.getState().gridErrors[id]).toBeUndefined()
  })

  it('draws again after a failed drawing when scoring held the grid back and released it', async () => {
    const render = vi.fn(async (_s: TestStatus, _o: { scores?: LikenessResult }) => {
      if (render.mock.calls.length === 1) throw new Error('canvas failed')
      return PNG
    })
    setGridRenderer(render)
    const id = await startTest()
    await finish()
    await vi.waitFor(() => expect(useTests.getState().gridErrors[id]).toBeDefined())
    expect(h.errors).toHaveLength(1)
    // Score this test: needsGrid goes false, the error goes, and the row must not stay "drawing"
    useTests.getState().setTests(listWith(false))
    expect(useTests.getState().gridErrors[id]).toBeUndefined()
    h.fake.fake.state.likeness.records = [record(id, 66)]
    useTests.getState().setTests(listWith(true))
    await vi.waitFor(() => expect(h.fake.fake.state.likeness.savedScoresAt[id]).toBe(66))
    expect(render).toHaveBeenCalledTimes(2)
    // and exactly once for that period
    useTests.getState().setTests(listWith(true))
    await new Promise((r) => setTimeout(r, 10))
    expect(render).toHaveBeenCalledTimes(2)
  })

  /** What main does for likeness.redrawGrid: the saved grid goes to the Recycle Bin and the test needs one again. */
  function trashGrid(id: string): void {
    const t = h.fake.fake.state.tests.find((x) => x.run.id === id)!
    h.fake.fake.state.items = h.fake.fake.state.items.filter((i) => i.id !== t.run.gridItemId)
    delete t.run.gridItemId
    t.needsGrid = true
    delete h.fake.fake.state.savedGrids[id]
    h.fake.fake.emitTests()
  }

  it('draws a grid again once after it was trashed for new scores, with the new scores', async () => {
    const render = vi.fn(async (_s: TestStatus, _o: { scores?: LikenessResult }) => PNG)
    setGridRenderer(render)
    const id = await startTest()
    await finish()
    await vi.waitFor(() => expect(h.fake.fake.state.savedGrids[id]).toEqual(PNG))
    expect(render).toHaveBeenCalledTimes(1)
    // scored later; the page draws the grid with the scores
    h.fake.fake.state.likeness.records = [record(id, 77)]
    await useTests.getState().tests.length
    trashGrid(id)
    await vi.waitFor(() => expect(render).toHaveBeenCalledTimes(2))
    await vi.waitFor(() => expect(h.fake.fake.state.likeness.savedScoresAt[id]).toBe(77))
    // more tests events must not draw it a third time
    h.fake.fake.emitTests()
    h.fake.fake.emitTests()
    await new Promise((r) => setTimeout(r, 10))
    expect(render).toHaveBeenCalledTimes(2)
    expect(render.mock.calls[1][1].scores?.at).toBe(77)
  })

  it('draws a grid again, once, when it was saved in an earlier session', async () => {
    const render = vi.fn(async (_s: TestStatus, _o: { scores?: LikenessResult }) => PNG)
    setGridRenderer(render)
    const id = await startTest()
    await finish()
    // the grid exists from before this session: nothing remembers having drawn it
    await vi.waitFor(() => expect(h.fake.fake.state.savedGrids[id]).toEqual(PNG))
    render.mockClear()
    const { resetTestsModule } = await import('@renderer/stores/tests')
    resetTestsModule()
    setGridRenderer(render)
    h.fake.fake.state.likeness.records = [record(id, 55)]
    useTests.getState().setTests(structuredClone(h.fake.fake.state.tests))
    await new Promise((r) => setTimeout(r, 10))
    expect(render).not.toHaveBeenCalled()
    trashGrid(id)
    await vi.waitFor(() => expect(render).toHaveBeenCalledTimes(1))
    await vi.waitFor(() => expect(h.fake.fake.state.likeness.savedScoresAt[id]).toBe(55))
    h.fake.fake.emitTests()
    await new Promise((r) => setTimeout(r, 10))
    expect(render).toHaveBeenCalledTimes(1)
  })

  it('passes the person to tests.run only when one is given', async () => {
    useTests.getState().takeFromCreate()
    const s = useTests.getState()
    const spec = { name: 'A', base: s.base!, x: { kind: 'steps' as const, values: [4, 8] }, seeds: [1], gpu: 'both' }
    await s.run(spec)
    await useTests.getState().run({ ...spec, name: 'B' }, 'p1')
    expect(h.fake.fake.state.likeness.runWith).toEqual([undefined, 'p1'])
  })
})
