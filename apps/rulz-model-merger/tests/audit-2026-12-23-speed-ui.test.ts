// Regression tests of the speed audit of the pages. Pure helpers are imported directly; the stores are loaded by path at run
// time (this file is typechecked without DOM types) with a mocked window.rulz.
import { afterEach, describe, expect, it, vi } from 'vitest'
import type { GridJob } from '../src/shared/grid'
import type { HistoryEntry } from '../src/shared/history'
import { DEFAULT_RECIPE } from '../src/shared/merge'
import { DEFAULT_SETTINGS } from '../src/shared/types'
import { IMAGE_CACHE_MAX_CHARS, capImages, cellsToFetch, doneImageKeys, missingImages, pageCells } from '../src/renderer/src/lib/grid'
import { entryRowKeys, filterEntries } from '../src/renderer/src/lib/history'

vi.setConfig({ testTimeout: 30000 })

const toast = vi.hoisted(() => ({ error: vi.fn(), info: vi.fn(), success: vi.fn() }))
vi.mock('sonner', () => ({ toast }))
const composed = vi.hoisted(() => ({ images: [] as string[][] }))
vi.mock('../src/renderer/src/components/grid/compose', () => ({
  composeGridPng: async (_job: unknown, images: Record<string, string>) => {
    composed.images.push(Object.keys(images))
    return 'data:grid'
  }
}))

const RENDERER = '../src/renderer/src'
const invoke = vi.fn()
const handlers = new Map<string, (payload: unknown) => void>()

async function load(path: string): Promise<any> {
  return import(/* @vite-ignore */ `${RENDERER}/${path}`)
}

async function fresh(): Promise<void> {
  vi.resetModules()
  invoke.mockReset()
  handlers.clear()
  composed.images = []
  ;(globalThis as { window?: unknown }).window = {
    rulz: {
      invoke,
      on: (ch: string, h: (payload: unknown) => void) => {
        handlers.set(ch, h)
        return () => handlers.delete(ch)
      }
    },
    // Through the global ones at call time, so fake timers work.
    setTimeout: (fn: () => void, ms?: number) => setTimeout(fn, ms),
    clearTimeout: (t: ReturnType<typeof setTimeout>) => clearTimeout(t)
  }
}

const flush = () => new Promise((r) => setTimeout(r, 0))

afterEach(() => {
  vi.useRealTimers()
})

// ---- the image cache of the sweeps ----

/** A sweep of 8 columns x 8 rows x 4 pages, all done. */
const bigGrid = (id: string): GridJob =>
  ({
    id,
    status: 'done',
    createdAt: 1,
    templateName: 't.json',
    favourites: [],
    request: {
      recipe: { ...DEFAULT_RECIPE, a: 'a', b: 'b' },
      axis: { kind: 'ratio', loraIndex: null, values: [0, 1, 2, 3, 4, 5, 6, 7] },
      axisY: { kind: 'multiplier', loraIndex: null, values: [0, 1, 2, 3, 4, 5, 6, 7] },
      prompts: ['p1', 'p2', 'p3', 'p4'],
      seed: 1,
      templatePath: 't'
    },
    cells: Array.from({ length: 256 }, (_, i) => ({ col: i % 8, row: Math.floor(i / 8), status: 'done', file: `${i}.png`, error: null, seconds: 1 }))
  }) as unknown as GridJob

/** 4 million characters: 100 of them are the cap, 64 (a page) fit. */
const PNG = 'A'.repeat(4_000_000)
const total = (images: Record<string, string>): number => Object.values(images).reduce((n, v) => n + v.length, 0)
const imageCalls = (): number => invoke.mock.calls.filter((c) => c[0] === 'grid:image').length

async function gridStore(...jobs: GridJob[]): Promise<{ useGrid: any; protectImages: (keys: Iterable<string>) => () => void }> {
  await fresh()
  invoke.mockImplementation(async (ch: string) => (ch === 'grid:image' ? PNG : ch === 'grid:saveImage' ? 'C:\\x.png' : undefined))
  const m = await load('stores/grid.ts')
  m.useGrid.setState({ grids: jobs, images: {}, failedImages: {}, selectedId: jobs[0].id })
  return m
}

/** What the effects of the page do for `cells`; `redraw` runs the fetch effect again, as every change of the images does. */
function screen(m: Awaited<ReturnType<typeof gridStore>>, job: GridJob, cells: Parameters<typeof doneImageKeys>[1]): { close: () => void; redraw: () => number } {
  const close = m.protectImages(doneImageKeys(job, cells))
  const redraw = (): number => {
    const files = missingImages(job, m.useGrid.getState().images, cells)
    for (const f of files) void m.useGrid.getState().ensureImage(job.id, f)
    return files.length
  }
  return { close, redraw }
}

async function settle(redraw: () => number): Promise<void> {
  for (let i = 0; i < 20 && redraw() > 0; i++) for (let j = 0; j < 40; j++) await flush()
}

describe('renderer-grid-image-cache', () => {
  it('drops the oldest images over the cap, and never one in use', () => {
    const images = { 'g/1': 'aaaa', 'g/2': 'bbbb', 'g/3': 'cccc' }
    expect(capImages(images, () => false, 12)).toBe(images)
    expect(Object.keys(capImages(images, () => false, 11))).toEqual(['g/2', 'g/3'])
    expect(Object.keys(capImages(images, (k) => k === 'g/1', 8))).toEqual(['g/1', 'g/3'])
    expect(capImages(images, () => true, 1)).toBe(images)
  })

  it('stays under the cap while every page is looked at, and keeps the page shown', async () => {
    const job = bigGrid('g1')
    const m = await gridStore(job)
    for (let page = 0; page < 4; page++) {
      const cells = pageCells(job.request, page)
      const s = screen(m, job, cells)
      await settle(s.redraw)
      const images = m.useGrid.getState().images
      expect(missingImages(job, images, cells)).toEqual([])
      expect(total(images)).toBeLessThanOrEqual(IMAGE_CACHE_MAX_CHARS)
      s.close()
    }
    // Every page was loaded once: nothing shown was dropped and loaded again.
    expect(imageCalls()).toBe(256)
    // The first page went first.
    expect(missingImages(job, m.useGrid.getState().images, pageCells(job.request, 0))).toHaveLength(64)
  })

  it('keeps all of a screen bigger than the cap without loading in a loop, and shrinks when it closes', async () => {
    const job = bigGrid('g1')
    const m = await gridStore(job)
    const all = job.cells.map(({ col, row }) => ({ col, row }))
    const s = screen(m, job, all)
    await settle(s.redraw)
    expect(Object.keys(m.useGrid.getState().images)).toHaveLength(256)
    expect(imageCalls()).toBe(256)
    // The page redraws: it lets go of its list and hands in the same one at once. Nothing is dropped.
    s.close()
    const again = screen(m, job, all)
    await flush()
    expect(again.redraw()).toBe(0)
    again.close()
    again.close()
    await flush()
    expect(total(m.useGrid.getState().images)).toBeLessThanOrEqual(IMAGE_CACHE_MAX_CHARS)
  })

  it('keeps the picked and the open cell of other pages', async () => {
    const job = bigGrid('g1')
    const m = await gridStore(job)
    const first = screen(m, job, pageCells(job.request, 0))
    await settle(first.redraw)
    first.close()
    // Picked on page 1 (A), on page 4 (B), open on page 2, while page 3 is shown.
    const picks = [{ col: 0, row: 0 }, { col: 7, row: 31 }]
    const open = { col: 3, row: 9 }
    const cells = cellsToFetch(job.request, { page: 2, picks, open })
    const s = screen(m, job, cells)
    await settle(s.redraw)
    expect(s.redraw()).toBe(0)
    for (const c of [...picks, open]) expect(m.useGrid.getState().images[doneImageKeys(job, [c])[0]]).toBe(PNG)
    s.close()
  })

  it('keeps a shown grid that is not selected when other grids load, and forgets a deleted one', async () => {
    const jobs = ['g1', 'g2', 'g3', 'g4', 'g5'].map(bigGrid)
    const m = await gridStore(...jobs)
    m.useGrid.setState({ selectedId: null })
    const cells = [{ col: 0, row: 0 }]
    const s = screen(m, jobs[0], cells)
    await settle(s.redraw)
    for (const g of jobs.slice(1)) await m.useGrid.getState().fetchImageNow(g.id, '0.png')
    expect(s.redraw()).toBe(0)
    await m.useGrid.getState().remove('g1')
    expect(Object.keys(m.useGrid.getState().images).some((k) => k.startsWith('g1/'))).toBe(false)
    s.close()
  })

  it('Save grid image has the whole page while another page is shown', async () => {
    const job = bigGrid('g1')
    const m = await gridStore(job)
    const { saveGridImage } = await load('components/results/actions.ts')
    const s = screen(m, job, pageCells(job.request, 1))
    await settle(s.redraw)
    await saveGridImage(job, 0)
    expect(toast.error).not.toHaveBeenCalled()
    expect(composed.images).toHaveLength(1)
    expect(composed.images[0]).toEqual(expect.arrayContaining(doneImageKeys(job, pageCells(job.request, 0))))
    await settle(s.redraw)
    s.close()
    await flush()
    expect(total(m.useGrid.getState().images)).toBeLessThanOrEqual(IMAGE_CACHE_MAX_CHARS)
  })
})

// ---- History ----

describe('renderer-history-background-refresh', () => {
  it('reads the history after a finished job only while the History page is shown', async () => {
    await fresh()
    const { useHistory } = await load('stores/history.ts')
    const { useApp } = await load('stores/app.ts')
    invoke.mockResolvedValue([])
    vi.useFakeTimers()
    const off = useHistory.getState().init()
    const reads = (): number => invoke.mock.calls.filter((c) => c[0] === 'history:list').length
    useApp.setState({ page: 'merge' })
    handlers.get('history:changed')?.(undefined)
    handlers.get('grid:job')?.({ id: 'g', status: 'done' })
    await vi.advanceTimersByTimeAsync(1000)
    expect(reads()).toBe(0)
    useApp.setState({ page: 'history' })
    handlers.get('grid:job')?.({ id: 'g', status: 'done' })
    await vi.advanceTimersByTimeAsync(1000)
    expect(reads()).toBe(1)
    // The page was left before the delay ended.
    handlers.get('history:changed')?.(undefined)
    useApp.setState({ page: 'merge' })
    await vi.advanceTimersByTimeAsync(1000)
    expect(reads()).toBe(1)
    off()
  })
})

describe('renderer-history-row-rerender', () => {
  const entry = (id: string, outputName: string): HistoryEntry => ({ kind: 'merge', job: { id, createdAt: 1, status: 'done', recipe: { ...DEFAULT_RECIPE, a: 'a', b: 'b', outputName } } }) as unknown as HistoryEntry

  it('gives a row the same key before and after filtering', () => {
    const list = [entry('1', 'cat'), entry('2', 'dog'), entry('3', 'dog two')]
    const shown = filterEntries(list, 'all', 'dog')
    expect(shown).toHaveLength(2)
    expect(entryRowKeys(shown)).toEqual(entryRowKeys(list).slice(1))
  })

  it('never gives two rows one key', () => {
    const keys = entryRowKeys([entry('1', 'a'), entry('1', 'b'), entry('2', 'c'), {} as HistoryEntry, null as unknown as HistoryEntry])
    expect(new Set(keys).size).toBe(5)
  })

  it('the row is memoised', async () => {
    await fresh()
    const { HistoryRow } = await load('components/history/HistoryRow.tsx')
    expect(HistoryRow.$$typeof).toBe(Symbol.for('react.memo'))
  })
})

// ---- Quantize ----

describe('renderer-probe-overlap', () => {
  it('a page that opens again does not start a second check, unless the ComfyUI changed', async () => {
    await fresh()
    const { useQuant } = await load('stores/quant.ts')
    const { useApp } = await load('stores/app.ts')
    const answers: Array<(v: unknown) => void> = []
    invoke.mockImplementation((ch: string) => (ch === 'quant:probe' ? new Promise((r) => answers.push(r)) : Promise.resolve(undefined)))
    useApp.setState({ settings: structuredClone(DEFAULT_SETTINGS) })
    void useQuant.getState().probeOnOpen()
    void useQuant.getState().probeOnOpen()
    expect(answers).toHaveLength(1)
    // Other settings do not matter, the folder and the Python do.
    const own = DEFAULT_SETTINGS.ownServer
    useApp.setState({ settings: { ...DEFAULT_SETTINGS, theme: 'light', ownServer: { ...own, portStart: 9000 } } })
    void useQuant.getState().probeOnOpen()
    expect(answers).toHaveLength(1)
    useApp.setState({ settings: { ...DEFAULT_SETTINGS, ownServer: { ...own, comfyDir: 'D:\\other' } } })
    void useQuant.getState().probeOnOpen()
    expect(answers).toHaveLength(2)
    useApp.setState({ settings: { ...DEFAULT_SETTINGS, ownServer: { ...own, comfyDir: 'D:\\other', python: 'py.exe' } } })
    void useQuant.getState().probeOnOpen()
    expect(answers).toHaveLength(3)
    // The answer about the old folder is not shown; the newest one is.
    answers[0]({ ok: false, python: 'old' })
    await flush()
    expect(useQuant.getState().probing).toBe(true)
    answers[2]({ ok: false, python: 'new' })
    await flush()
    expect(useQuant.getState().probe.python).toBe('new')
    // Nothing runs any more: opening the page checks again, and so does the button while a check runs.
    void useQuant.getState().probeOnOpen()
    expect(answers).toHaveLength(4)
    void useQuant.getState().runProbe()
    expect(answers).toHaveLength(5)
  })
})

describe('the spend-cap tick (cover moved from the deleted capTickAfterOptionChange)', () => {
  it('editing the cap or a rental option clears the tick', async () => {
    await fresh()
    invoke.mockResolvedValue(undefined)
    vi.useFakeTimers()
    const { useQuant } = await load('stores/quant.ts')
    const { useMeasure } = await load('stores/quantMeasure.ts')
    useQuant.setState({ source: 'm.safetensors' })
    const form = () => useMeasure.getState().form
    useMeasure.getState().patchForm({ target: 'vast', workflowPath: 'C:\\w.json', prompts: ['p'] })
    const edits: Array<[string, () => Record<string, unknown>]> = [
      ['cap', () => ({ vast: { ...form().vast, maxTotalUsd: form().vast.maxTotalUsd + 1 } })],
      ['gpu', () => ({ vast: { ...form().vast, gpuNames: ['RTX 3090'] } })],
      ['countries', () => ({ countriesText: 'CN, RU' })]
    ]
    for (const [name, edit] of edits) {
      useMeasure.getState().setCapTick(true)
      expect(useMeasure.getState().confirmedCapUsd, name).toBe(form().vast.maxTotalUsd)
      useMeasure.getState().patchForm(edit())
      expect(useMeasure.getState().confirmedCapUsd, name).toBeNull()
      expect(useMeasure.getState().confirmedFor, name).toBeNull()
    }
    // An edit that changes nothing keeps it.
    useMeasure.getState().setCapTick(true)
    useMeasure.getState().patchForm({ vast: { ...form().vast } })
    expect(useMeasure.getState().confirmedCapUsd).toBe(form().vast.maxTotalUsd)
  })
})
