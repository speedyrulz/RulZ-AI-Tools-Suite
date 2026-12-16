import type { Job, TestStatus } from '@shared/types'
import { createElement } from 'react'
import { renderToString } from 'react-dom/server'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { RunPanel, buildSpecCached, measuredSpeedCached, specKeyOf, type SpecDeps } from '@renderer/components/test/RunPanel'
import { TooltipProvider } from '@renderer/components/ui'
import { GRID_METRICS, GRID_SIDE_MAX, cellY, layoutGrid, rowY } from '@renderer/lib/grid'
import { fitSize, loadBitmap, pngSize } from '@renderer/lib/gridDraw'
import * as spec from '@renderer/lib/test-spec'
import { useCatalog } from '@renderer/stores/catalog'
import { useCreate } from '@renderer/stores/create'
import { startEvents } from '@renderer/stores/events'
import { setGridRenderer, useTests } from '@renderer/stores/tests'
import { boot, teardown, type Harness } from './helpers'

// Same trick as test-page.test.tsx: renderToString reads each store's current state.
vi.mock('zustand', async (importOriginal) => {
  const z = await importOriginal<typeof import('zustand')>()
  return {
    ...z,
    create: () => (init: never) => {
      const api = z.createStore(init)
      const live = { ...api, getInitialState: api.getState }
      const hook = (selector: (s: unknown) => unknown) => z.useStore(live as never, selector as never)
      return Object.assign(hook, api)
    }
  }
})

// The two expensive functions of the Run panel are counted (they still do their real work).
vi.mock('@renderer/lib/test-spec', async (importOriginal) => {
  const real = await importOriginal<typeof import('@renderer/lib/test-spec')>()
  return { ...real, buildSpec: vi.fn(real.buildSpec), measuredSecondsPerPicture: vi.fn(real.measuredSecondsPerPicture) }
})

const PNG = new Uint8Array([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a, 0, 0, 0, 13, 0x49, 0x48, 0x44, 0x52, 0, 0, 4, 0, 0, 0, 2, 0])
const tests = () => useTests.getState()

let h: Harness
let stop: () => void
beforeEach(async () => {
  h = await boot()
  stop = startEvents()
})
afterEach(() => {
  stop()
  teardown()
  vi.unstubAllGlobals()
})

async function finishAll(): Promise<void> {
  while (h.fake.fake.advanceTests()) await Promise.resolve()
  await new Promise((r) => setTimeout(r, 0))
}

/** A base on the Create page and a strength sweep spec from it. */
function sweepSpec(name: string, values: number[]) {
  useCreate.getState().addLora(useCatalog.getState().loras.find((l) => l.file.includes('example_person'))!)
  expect(tests().takeFromCreate()).toBe(true)
  const s = useTests.getState()
  const r = spec.buildSpec({
    mode: 'strength',
    base: s.base,
    strength: { slot: 0, values },
    checkpoints: { slot: 0, files: [], includeNone: false },
    xy: { x: null, y: null },
    prompts: [],
    seeds: s.seeds,
    gpu: 'launcher:test-5060',
    name,
    loras: useCatalog.getState().loras,
    recipes: useCatalog.getState().recipes
  })
  if (!('spec' in r)) throw new Error(r.error)
  return r.spec
}

/** Three finished tests that are waiting for their grid, as after a restart (no events reached the store). */
async function threeUnsavedTests(): Promise<TestStatus[]> {
  stop()
  for (const n of ['One', 'Two', 'Three']) await h.fake.tests.run(sweepSpec(n, [0, 1]))
  await finishAll()
  const list = structuredClone(h.fake.fake.state.tests)
  expect(list).toHaveLength(3)
  expect(new Set(list.map((t) => t.run.id)).size).toBe(3)
  expect(list.every((t) => t.needsGrid)).toBe(true)
  return list
}

describe('B1: grids are drawn one at a time', () => {
  it('never draws two grids at once, and draws every test once', async () => {
    const list = await threeUnsavedTests()
    let active = 0
    let overlap = 0
    const drawn: string[] = []
    setGridRenderer(async (status) => {
      active++
      overlap = Math.max(overlap, active)
      drawn.push(status.run.id)
      await new Promise((r) => setTimeout(r, 5))
      active--
      return PNG
    })
    tests().setTests(list)
    // a list that arrives again while they wait or draw queues nothing twice
    tests().setTests(structuredClone(list))
    await vi.waitFor(() => expect(Object.keys(h.fake.fake.state.savedGrids)).toHaveLength(3))
    expect(overlap).toBe(1)
    expect([...drawn].sort()).toEqual(list.map((t) => t.run.id).sort())
    expect(tests().gridDrawing).toEqual({})
    stop = startEvents()
  })

  it('goes on with the next test when one drawing fails', async () => {
    const list = await threeUnsavedTests()
    const drawn: string[] = []
    setGridRenderer(async (status) => {
      drawn.push(status.run.id)
      if (drawn.length === 1) throw new Error('no canvas')
      return PNG
    })
    tests().setTests(list)
    await vi.waitFor(() => expect(Object.keys(h.fake.fake.state.savedGrids)).toHaveLength(2))
    expect(drawn).toHaveLength(3)
    expect(h.errors).toHaveLength(1)
    expect(Object.keys(tests().gridErrors)).toEqual([drawn[0]])
    expect(tests().gridDrawing).toEqual({})
    stop = startEvents()
  })

  it('shows a waiting test as drawing, and skips one that was removed while it waited', async () => {
    const list = await threeUnsavedTests()
    const release: Array<() => void> = []
    const drawn: string[] = []
    setGridRenderer(
      (status) =>
        new Promise<Uint8Array>((resolve) => {
          drawn.push(status.run.id)
          release.push(() => resolve(PNG))
        })
    )
    tests().setTests(list)
    expect(Object.keys(tests().gridDrawing)).toHaveLength(3)
    // the first drawing starts after the scores of its test were asked for
    await vi.waitFor(() => expect(drawn).toEqual([list[0].run.id]))
    // the third test is removed while the first draws
    tests().setTests(list.slice(0, 2))
    release[0]()
    await vi.waitFor(() => expect(drawn).toHaveLength(2))
    release[1]()
    await vi.waitFor(() => expect(tests().gridDrawing).toEqual({}))
    expect(drawn).toEqual([list[0].run.id, list[1].run.id])
    stop = startEvents()
  })

  it('a test skipped in the queue (grid no longer needed) is drawn when it needs a grid again', async () => {
    const list = await threeUnsavedTests()
    const release: Array<() => void> = []
    const drawn: string[] = []
    setGridRenderer(
      (status) =>
        new Promise<Uint8Array>((resolve) => {
          drawn.push(status.run.id)
          release.push(() => resolve(PNG))
        })
    )
    tests().setTests(list)
    await vi.waitFor(() => expect(drawn).toHaveLength(1))
    // while the first draws, the third gets its grid from elsewhere: its queued draw is skipped
    tests().setTests([list[0], list[1], { ...list[2], needsGrid: false }])
    release[0]()
    await vi.waitFor(() => expect(drawn).toHaveLength(2))
    release[1]()
    await vi.waitFor(() => expect(tests().gridDrawing).toEqual({}))
    expect(drawn).toEqual([list[0].run.id, list[1].run.id])
    // later its grid picture is trashed: it needs a grid again and is drawn (the other two have theirs now)
    tests().setTests([{ ...list[0], needsGrid: false }, { ...list[1], needsGrid: false }, list[2]])
    await vi.waitFor(() => expect(drawn).toEqual([list[0].run.id, list[1].run.id, list[2].run.id]))
    release[2]()
    await vi.waitFor(() => expect(tests().gridDrawing).toEqual({}))
    stop = startEvents()
  })
})

describe('B2: cell pictures are decoded at the size they are drawn at', () => {
  function pngBytes(w: number, h: number): Uint8Array {
    const b = new Uint8Array(33)
    const v = new DataView(b.buffer)
    b.set([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a], 0)
    v.setUint32(8, 13)
    b.set([0x49, 0x48, 0x44, 0x52], 12)
    v.setUint32(16, w)
    v.setUint32(20, h)
    return b
  }
  function stubs(bytes: Uint8Array, refuseOptions = false) {
    vi.stubGlobal('fetch', async () => ({ ok: true, status: 200, blob: async () => new Blob([bytes as BlobPart]) }))
    const calls: unknown[][] = []
    vi.stubGlobal('createImageBitmap', async (...args: unknown[]) => {
      calls.push(args)
      if (refuseOptions && args.length > 1) throw new TypeError('options not supported')
      return { width: 1, height: 1, close() {} }
    })
    return calls
  }

  it('reads the size of a PNG from its header only', async () => {
    expect(await pngSize(new Blob([pngBytes(2048, 1024) as BlobPart]))).toEqual({ w: 2048, h: 1024 })
    expect(await pngSize(new Blob([new Uint8Array(40) as BlobPart]))).toBeNull()
    expect(await pngSize(new Blob([]))).toBeNull()
    expect(fitSize(2048, 1024, 512, 512)).toEqual({ w: 512, h: 256 })
    expect(fitSize(1000, 3000, 512, 512)).toEqual({ w: 171, h: 512 })
  })

  it('asks for a bitmap of the drawn size, keeping the picture shape', async () => {
    const calls = stubs(pngBytes(2048, 1024))
    await loadBitmap('x://a', { w: 512, h: 512 })
    expect(calls).toHaveLength(1)
    expect(calls[0][1]).toEqual({ resizeWidth: 512, resizeHeight: 256, resizeQuality: 'high' })
  })

  it('falls back to a full decode when the options throw', async () => {
    const calls = stubs(pngBytes(2048, 1024), true)
    const bmp = await loadBitmap('x://a', { w: 512, h: 512 })
    expect(bmp.width).toBe(1)
    expect(calls).toHaveLength(2)
    expect(calls[1]).toHaveLength(1)
  })

  it('decodes in full when the format is unknown or the picture is not bigger than its cell', async () => {
    let calls = stubs(new Uint8Array(64))
    await loadBitmap('x://a', { w: 512, h: 512 })
    expect(calls).toHaveLength(1)
    expect(calls[0]).toHaveLength(1)
    calls = stubs(pngBytes(256, 256))
    await loadBitmap('x://a', { w: 512, h: 512 })
    expect(calls[0]).toHaveLength(1)
  })
})

describe('B3: row labels never run into each other', () => {
  /** The layout as it was before: rows are as tall as the cells. */
  function oldLayout(cols: number, rows: number, w: number, hgt: number, detailLines: number) {
    const m = GRID_METRICS
    const headerH = m.pad + m.titleLine + detailLines * m.detailLine + Math.round(m.pad / 2)
    const colLabelH = m.colLabelLines * m.labelLine + 12
    const fixedW = m.pad * 2 + m.rowLabelW
    const fixedH = headerH + colLabelH + m.pad
    let k = Math.min(1, 512 / Math.max(w, hgt))
    k = Math.min(k, (GRID_SIDE_MAX - fixedW - (cols - 1) * m.gap) / cols / w, (GRID_SIDE_MAX - fixedH - (rows - 1) * m.gap) / rows / hgt)
    const cellW = Math.max(4, Math.floor(w * k))
    const cellH = Math.max(4, Math.floor(hgt * k))
    return { width: fixedW + cols * cellW + (cols - 1) * m.gap, height: fixedH + rows * cellH + (rows - 1) * m.gap, cellW, cellH, originY: headerH + colLabelH }
  }

  function expectNoOverlap(l: ReturnType<typeof layoutGrid>, rows: number): void {
    expect(l.height).toBeLessThanOrEqual(GRID_SIDE_MAX)
    expect(l.rowLabelLines).toBeGreaterThanOrEqual(1)
    // a label block (what is drawn: at most rowLabelLines lines) fits in its row slot
    expect(l.rowLabelLines * l.rowLabelLine).toBeLessThanOrEqual(l.rowH)
    for (let r = 0; r < rows; r++) {
      expect(cellY(l, r)).toBeGreaterThanOrEqual(rowY(l, r))
      expect(cellY(l, r) + l.cellH).toBeLessThanOrEqual(rowY(l, r) + l.rowH)
      if (r + 1 < rows) expect(rowY(l, r) + l.rowH).toBeLessThanOrEqual(rowY(l, r + 1))
    }
  }

  it('400 rows: each label has its own row, with fewer lines and a smaller font when it must', () => {
    const l = layoutGrid({ cols: 1, rows: 400, cellW: 512, cellH: 512, detailLines: 4 })
    expectNoOverlap(l, 400)
    expect(l.rowLabelLines).toBe(1)
    expect(l.rowLabelSize).toBeLessThanOrEqual(GRID_METRICS.labelSize)
    const crowded = layoutGrid({ cols: 1, rows: 400, cellW: 64, cellH: 64, detailLines: 4 })
    expectNoOverlap(crowded, 400)
  })

  it('2 rows of small cells get a row as tall as the label block', () => {
    const l = layoutGrid({ cols: 3, rows: 2, cellW: 48, cellH: 48, detailLines: 2 })
    expectNoOverlap(l, 2)
    expect(l.cellH).toBe(48)
    expect(l.rowH).toBe(GRID_METRICS.rowLabelLines * GRID_METRICS.labelLine)
    expect(l.rowLabelLines).toBe(GRID_METRICS.rowLabelLines)
    expect(l.rowLabelSize).toBe(GRID_METRICS.labelSize)
  })

  it('layouts of normal tests are the same as before', () => {
    for (const [cols, rows, w, hgt, d] of [
      [3, 2, 256, 256, 2],
      [4, 4, 1024, 1536, 3],
      [3, 3, 100, 80, 1],
      [20, 20, 1024, 1024, 3],
      [50, 8, 1024, 1024, 3],
      [6, 12, 832, 1216, 3],
      [2, 40, 1024, 1024, 4]
    ]) {
      const n = layoutGrid({ cols, rows, cellW: w, cellH: hgt, detailLines: d })
      const o = oldLayout(cols, rows, w, hgt, d)
      expect({ width: n.width, height: n.height, cellW: n.cellW, cellH: n.cellH, originY: n.originY }).toEqual(o)
      expect(n.rowH).toBe(n.cellH)
      expect(n.rowLabelLines).toBe(GRID_METRICS.rowLabelLines)
      for (let r = 0; r < rows; r++) expect(cellY(n, r)).toBe(o.originY + r * (o.cellH + GRID_METRICS.gap))
    }
  })
})

describe('B4: the Run panel does not redo its work for events that change none of its inputs', () => {
  function deps(extra: Partial<SpecDeps> = {}): SpecDeps {
    sweepSpec('Panel', [0, 1])
    const s = useTests.getState()
    return {
      mode: s.mode,
      base: s.base,
      strengthSlot: s.strengthSlot,
      strengthValues: s.strengthValues,
      ckptSlot: s.ckptSlot,
      ckptFiles: s.ckptFiles,
      ckptNone: s.ckptNone,
      x: s.x,
      y: s.y,
      promptSets: s.promptSets,
      promptSetId: s.promptSetId,
      seeds: s.seeds,
      gpu: 'launcher:test-5060',
      name: s.name,
      loras: useCatalog.getState().loras,
      recipes: useCatalog.getState().recipes,
      day: spec.dateStamp(new Date()),
      ...extra
    }
  }
  const job = (id: string, state: Job['state'], startedAt?: number, finishedAt?: number) => ({ id, state, startedAt, finishedAt }) as Job

  it('builds the spec once for the same inputs and again when one changes', () => {
    const d = deps()
    vi.mocked(spec.buildSpec).mockClear()
    const first = buildSpecCached({ ...d })
    for (let i = 0; i < 20; i++) expect(buildSpecCached({ ...d })).toBe(first)
    expect(spec.buildSpec).toHaveBeenCalledTimes(1)
    const named = buildSpecCached({ ...d, name: 'Other' })
    expect(named).not.toBe(first)
    expect(spec.buildSpec).toHaveBeenCalledTimes(2)
  })

  it('makes the spec text once per spec', () => {
    const d = deps({ name: 'Keyed' })
    const { result } = buildSpecCached({ ...d })
    const stringify = vi.spyOn(JSON, 'stringify')
    const a = specKeyOf(result)
    for (let i = 0; i < 10; i++) expect(specKeyOf(result)).toBe(a)
    expect(stringify).toHaveBeenCalledTimes(1)
    stringify.mockRestore()
    expect(a).toContain('Keyed')
  })

  it('sorts the jobs again only when a job finished or was removed', () => {
    const done = [job('a', 'done', 1000, 3000), job('b', 'done', 2000, 6000)]
    const fn = vi.mocked(spec.measuredSecondsPerPicture)
    fn.mockClear()
    expect(measuredSpeedCached([...done])).toBe(3)
    // job events (a new queued job, progress, another state) give new arrays but the same speed
    for (let i = 0; i < 20; i++) expect(measuredSpeedCached([job(`q${i}`, 'running', 5000), ...done])).toBe(3)
    expect(fn).toHaveBeenCalledTimes(1)
    expect(measuredSpeedCached([...done, job('c', 'done', 0, 9000)])).toBe(5)
    expect(fn).toHaveBeenCalledTimes(2)
    expect(measuredSpeedCached([done[0]])).toBe(2)
    expect(fn).toHaveBeenCalledTimes(3)
  })

  it('still renders the panel from the stores', () => {
    sweepSpec('Panel', [0, 1])
    const out = renderToString(createElement(TooltipProvider, null, createElement(RunPanel))).replaceAll('<!-- -->', '')
    expect(out).toContain('Run test')
    expect(out).toContain('Test name')
  })
})
