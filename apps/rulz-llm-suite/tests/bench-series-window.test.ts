/// <reference lib="dom" />
// Several models in one benchmark, window side: the one "benchmark active" check (also between two models), starting and
// repeating a queue, what the form asks for each model, and the comparison table.
import { createElement, type ComponentType, type ReactNode } from 'react'
import { renderToStaticMarkup } from 'react-dom/server'
import { beforeEach, describe, expect, it, vi } from 'vitest'
import { compareRows, rowStatus, unfinishedModels, type BenchActive, type BenchCompareRow, type BenchmarkRequest, type BenchmarkRun, type BenchResult } from '../src/shared/benchmark'
import { DEFAULT_LOAD_CONFIG } from '../src/shared/defaults'
import type { LoadConfig, ModelEntry } from '../src/shared/types'

const h = vi.hoisted(() => ({
  toast: Object.assign(vi.fn(), { error: vi.fn(), message: vi.fn(), success: vi.fn(), warning: vi.fn() }),
  invoke: vi.fn(),
  listeners: new Map<string, (p: unknown) => void>()
}))
vi.mock('sonner', () => ({ toast: h.toast }))
vi.mock('../src/renderer/src/lib/api', () => ({
  invoke: (...a: unknown[]) => h.invoke(...a),
  on: (channel: string, fn: (p: unknown) => void) => {
    h.listeners.set(channel, fn)
    return () => undefined
  },
  errorMessage: (e: unknown) => (e instanceof Error ? e.message : String(e))
}))

// The stores read window and localStorage when they load.
;(globalThis as unknown as { window: unknown }).window = { rulz: { invoke: async () => undefined, on: () => () => undefined }, addEventListener: () => undefined, matchMedia: () => ({ matches: true, addEventListener: () => undefined }) }
;(globalThis as unknown as { localStorage: unknown }).localStorage = { getItem: () => null, setItem: () => undefined, removeItem: () => undefined }

const { benchActive, useBench } = await import('../src/renderer/src/stores/bench')
const { chatBenchRefusal, useChat } = await import('../src/renderer/src/stores/chat')
const { aiBusyReason } = await import('../src/renderer/src/lib/aiBusy')
const { availableAxes, buildQueue, defaultBenchForm, nextCompareSort, queueCandidates, queueProblem, queueSizeNote, seriesOfModel, sortCompareRows } = await import('../src/renderer/src/lib/bench')
// Loaded by a computed path: the node tsconfig has no JSX setting, so it cannot type-check a .tsx import.
const load = async <T,>(name: string): Promise<T> => (await import(/* @vite-ignore */ `../src/renderer/src/components/${name}.tsx`)) as T

const ids = ['a', 'b', 'c']
const between: BenchActive = { seriesId: 's', modelIds: ids, index: 1 }
const result = (genTps: number, extra: Partial<BenchResult> = {}): BenchResult => ({ combo: {}, status: 'ok', genTps, promptTps: 500, ttftMs: 120, loadMs: 2000, contextLength: 8192, peakVramMiB: 2048, kinds: { prose: { genTps: { median: genTps, min: genTps, max: genTps }, draftAcceptance: null } }, ...extra })
const run = (id: string, modelId: string, startedAt: number, extra: Partial<BenchmarkRun> = {}): BenchmarkRun => ({
  id,
  modelId,
  modelName: `Model ${modelId}`,
  modelSize: 4 * 1024 ** 3,
  label: '',
  startedAt,
  status: 'done',
  base: { ...DEFAULT_LOAD_CONFIG },
  axes: [],
  prompt: { promptTokens: 512, genTokens: 16, repeats: 1, kinds: ['prose'] },
  skipLikelyOom: false,
  results: [result(10)],
  series: { id: 's', index: ids.indexOf(modelId), modelIds: ids },
  ...extra
})
const req = (modelId: string): BenchmarkRequest => ({ modelId }) as BenchmarkRequest

beforeEach(() => {
  h.toast.mockClear()
  h.toast.error.mockClear()
  h.invoke.mockReset()
  h.invoke.mockResolvedValue(undefined)
  useBench.setState({ runs: [], starting: false, active: null, queued: {} })
})

describe('the one "benchmark active" check, between two models', () => {
  it('is true with no run in progress, and every place that asks refuses', async () => {
    // The first model is done and the second has no run yet.
    useBench.setState({ runs: [run('1', 'a', 1)], active: between })
    expect(benchActive(useBench.getState())).toBe(true)
    expect(chatBenchRefusal('local.gguf')).toBe('A hardware benchmark is running.')
    expect(chatBenchRefusal('openrouter/openai/gpt-4o')).toBeNull()
    expect(aiBusyReason()).toBe('A hardware benchmark is running.')
    const { reloadBlockReason } = await load<{ reloadBlockReason: () => string | null }>('models/ModeReloadBar')
    expect(reloadBlockReason()).toBe('A hardware benchmark is running.')
    h.invoke.mockClear()
    await useChat.getState().send('hello', [])
    expect(h.toast).toHaveBeenCalledWith('A hardware benchmark is running.')
    expect(await useBench.getState().start(req('c'))).toBeNull()
    expect(await useBench.getState().startSeries([req('c')])).toBeNull()
    expect(h.invoke).not.toHaveBeenCalled()

    useBench.setState({ active: null })
    expect(benchActive(useBench.getState())).toBe(false)
    expect(chatBenchRefusal('local.gguf')).toBeNull()
    expect(aiBusyReason()).toBeNull()
  })

  it('follows main: asked once at the start, then by events, and an event beats a late answer', async () => {
    let answer!: (a: BenchActive | null) => void
    h.invoke.mockImplementation((channel: string) => (channel === 'bench:active' ? new Promise((r) => (answer = r)) : Promise.resolve([])))
    await useBench.getState().init()
    h.listeners.get('bench:activeChanged')!(between)
    expect(useBench.getState().active).toEqual(between)
    h.listeners.get('bench:activeChanged')!(null)
    answer(between)
    await Promise.resolve()
    await Promise.resolve()
    expect(useBench.getState().active).toBeNull()
  })
})

describe('starting a queue', () => {
  it('sends every request, and repeats chosen models with the same requests in the same queue', async () => {
    const all = ids.map(req)
    h.invoke.mockResolvedValue(run('1', 'a', 1))
    expect(await useBench.getState().startSeries(all)).toMatchObject({ id: '1' })
    expect(h.invoke).toHaveBeenCalledWith('bench:startSeries', { requests: all })
    expect(useBench.getState().queued.s).toBe(all)
    h.invoke.mockResolvedValue(run('2', 'b', 2))
    await useBench.getState().rerun('s', ['b', 'c'])
    expect(h.invoke).toHaveBeenLastCalledWith('bench:startSeries', { requests: [all[1], all[2]], series: { id: 's', modelIds: ids } })
    expect(useBench.getState().queued.s).toBe(all)
    expect(await useBench.getState().rerun('unknown', ['b'])).toBeNull()
  })

  it('shows why main refused it', async () => {
    h.invoke.mockRejectedValue(new Error('Model b: Model not found.'))
    expect(await useBench.getState().startSeries(ids.map(req))).toBeNull()
    expect(h.toast.error).toHaveBeenCalledWith('Model b: Model not found.')
    expect(benchActive(useBench.getState())).toBe(false)
  })
})

const entry = (id: string, extra: Partial<ModelEntry> = {}): ModelEntry => ({ id, name: `Model ${id}`, folder: '', path: id, files: [], sizeBytes: 1, modifiedAt: 1, info: { architecture: 'llama', hasChatTemplate: true }, ...extra }) as ModelEntry
const moe = entry('moe', { info: { architecture: 'qwen3moe', hasChatTemplate: true, expertCount: 8 } as never })

describe('what the form asks for each model', () => {
  it('offers local models that can be read, not the page’s own', () => {
    const list = [entry('a'), entry('b'), entry('r', { remote: true }), entry('o', { cloud: {} as never }), entry('e', { error: 'bad' }), entry('n', { info: null })]
    expect(queueCandidates(list, 'a').map((m) => m.id)).toEqual(['b'])
  })

  it('starts each from its own settings, and leaves out and lists what a model cannot use', () => {
    const form = defaultBenchForm()
    form.axes.cpuMoe.vary = true
    form.axes.cacheType.vary = true
    const offered = availableAxes({ moe: true, hasDraft: false })
    const own: LoadConfig = { ...DEFAULT_LOAD_CONFIG, contextLength: 4096 }
    const q = buildQueue(form, [moe, entry('b')], { moe: DEFAULT_LOAD_CONFIG, b: own }, offered, [], {})
    expect(q.map((e) => e.request?.axes.map((a) => a.key))).toEqual([['cpuMoe', 'cacheType'], ['cacheType']])
    expect(q.map((e) => e.request?.base.contextLength)).toEqual([DEFAULT_LOAD_CONFIG.contextLength, 4096])
    expect(q.map((e) => e.leftOut)).toEqual([[], ['cpuMoe']])
    expect(queueProblem(q)).toBeNull()
    expect(queueSizeNote(q, 2, 3)).toBe('2 models, 6 combinations, each 6 timed requests (2 for each of the 3 kinds of text) after a warm-up')
  })

  it('does not vary a setting the page does not show', () => {
    const form = defaultBenchForm()
    form.axes.cpuMoe.vary = true
    const q = buildQueue(form, [entry('a'), moe], { a: DEFAULT_LOAD_CONFIG, moe: DEFAULT_LOAD_CONFIG }, availableAxes({ moe: false, hasDraft: false }), [], {})
    expect(q.map((e) => e.request?.axes)).toEqual([[], []])
  })

  it('names the model with a problem, and waits for settings that are still being read', () => {
    const form = defaultBenchForm()
    const q = buildQueue(form, [entry('a'), entry('b'), entry('c')], { a: DEFAULT_LOAD_CONFIG, c: 'file locked' }, availableAxes({ moe: false, hasDraft: false }), [], {})
    expect(q[1]).toMatchObject({ base: null, request: null, problem: null })
    expect(queueProblem(q)).toBe('Model c: Could not read its load settings: file locked')
  })
})

describe('the comparison', () => {
  const failed = run('2', 'b', 2, { status: 'failed', error: 'Model not found.', results: [{ combo: {}, status: 'stopped' }] })

  it('has one row per model in queue order, with the newest run of each', () => {
    const rows = compareRows([run('4', 'b', 9, { results: [result(20)] }), failed, run('1', 'a', 1), run('x', 'c', 5, { series: { id: 'other', index: 2, modelIds: ids } }), run('y', 'c', 6, { series: undefined })], 's')
    expect(rows.map((r) => [r.modelId, r.run?.id, r.best?.genTps])).toEqual([['a', '1', 10], ['b', '4', 20], ['c', undefined, undefined]])
    expect(unfinishedModels(rows, 's')).toEqual(['c'])
  })

  it('says where each model stands, and which are worth running again', () => {
    const status = (extra: Partial<BenchmarkRun> | null, active: BenchActive | null = null, modelId = 'b'): string => {
      const r = extra && run('r', modelId, 1, extra)
      return rowStatus({ modelId, run: r, best: r && (r.results.find((x) => x.status === 'ok') ?? null) } as BenchCompareRow, 's', active)
    }
    expect(status({})).toBe('done')
    expect(status({ results: [{ combo: {}, status: 'failed' }] })).toBe('failed')
    expect(status({ results: [{ combo: {}, status: 'skipped' }] })).toBe('skipped')
    expect(status({ status: 'stopped' })).toBe('stopped')
    expect(status(null)).toBe('none')
    // The queue is at b: b without a run is being prepared, c waits even when an older run of it failed.
    expect(status(null, between)).toBe('waiting')
    expect(status({ status: 'running' }, between)).toBe('running')
    expect(status({ status: 'failed' }, between, 'c')).toBe('waiting')
    expect(status({}, between, 'a')).toBe('done')
    expect(status(null, { ...between, seriesId: 'other' })).toBe('none')
    expect(unfinishedModels(compareRows([run('1', 'a', 1), failed, run('3', 'c', 3, { results: [{ combo: {}, status: 'skipped' }] })], 's'), 's')).toEqual(['b'])
  })

  it('sorts by a column with its best first, then the other way, and keeps models without a figure last', () => {
    const rows = compareRows([run('1', 'a', 1), run('2', 'c', 2, { results: [result(30, { ttftMs: 300 })] })], 's')
    const text = (r: BenchCompareRow): { name: string; status: string } => ({ name: r.modelId, status: 'x' })
    const order = (sort: Parameters<typeof sortCompareRows>[1]): string => sortCompareRows(rows, sort, text).map((r) => r.modelId).join('')
    expect(order(null)).toBe('abc')
    const speed = nextCompareSort(null, 'prose')
    expect(speed).toEqual({ key: 'prose', dir: 'desc' })
    expect(order(speed)).toBe('cab')
    expect(order(nextCompareSort(speed, 'prose'))).toBe('acb')
    expect(nextCompareSort(speed, 'ttft')).toEqual({ key: 'ttft', dir: 'asc' })
    expect(order({ key: 'ttft', dir: 'asc' })).toBe('acb')
    expect(order({ key: 'model', dir: 'desc' })).toBe('cba')
  })

  it('lists the queues a model was part of, newest first', () => {
    const other = { id: 't', index: 0, modelIds: ['a', 'z'] }
    const runs = [run('1', 'a', 1), run('2', 'b', 2), run('3', 'a', 5, { series: other }), run('4', 'a', 7, { series: undefined })]
    expect(seriesOfModel(runs, 'a').map((r) => r.id)).toEqual(['3', '2'])
    expect(seriesOfModel(runs, 'c').map((r) => r.id)).toEqual(['2'])
  })

  describe('on the page', () => {
    const page = async (node: ReactNode): Promise<string> => {
      const { TooltipProvider } = await load<{ TooltipProvider: ComponentType<{ children: ReactNode }> }>('ui')
      return renderToStaticMarkup(createElement(TooltipProvider, null, node))
    }

    it('names every figure with its unit, sorts from buttons, and says the status in words', async () => {
      const { BenchCompareTable } = await load<{ BenchCompareTable: ComponentType<{ rows: BenchCompareRow[]; seriesId: string; active: BenchActive | null; nameOf: (id: string) => string }> }>('models/BenchCompare')
      const html = await page(createElement(BenchCompareTable, { rows: compareRows([run('1', 'a', 1), failed], 's'), seriesId: 's', active: null, nameOf: (id) => `Library ${id}` }))
      const heads = [...html.matchAll(/<th [^>]*aria-sort="none"[^>]*><button type="button"[^>]*>(.*?)<\/button><\/th>/g)].map((m) => m[1])
      expect(heads).toEqual(['Model', 'Status', 'File size', 'Gen t/s', 'Prose t/s', 'Prompt t/s', 'First token', 'Peak VRAM', 'Context (tokens)', 'Load time'])
      const cells = [...html.split('<tbody>')[1].matchAll(/<tr[^>]*>(.*?)<\/tr>/g)].map((m) => [...m[1].matchAll(/<td[^>]*>(.*?)<\/td>/g)].map((c) => c[1].replace(/<[^>]+>/g, '')))
      expect(cells[0]).toEqual(['Model a', 'Done', '4.0 GB', '10.0', '10.0', '500.0', '120 ms', '2.0 GB', '8,192', '2.00 s', 'Base settings'])
      expect(cells[1].slice(0, 2)).toEqual(['Model b', 'Failed'])
      expect(cells[2]).toEqual(['Model not found.'])
      expect(cells[3].slice(0, 2)).toEqual(['Library c', 'No result'])
    })

    it('says the context is one request’s share, so models with other Parallel slots are not misread', async () => {
      const { BenchCompare } = await load<{ BenchCompare: ComponentType<{ seriesId: string }> }>('models/BenchCompare')
      const text = (await page(createElement(BenchCompare, { seriesId: 's' }))).replace(/<[^>]+>/g, '|')
      expect(text).toContain('The context is what one request can use.')
      expect(text).toMatch(/can differ between models when it is set to Auto, or when their Parallel slots differ\./)
    })

    it('lists the models to tick, what one leaves out, and closes the list at eight', async () => {
      const { BenchQueuePicker } = await load<{ BenchQueuePicker: ComponentType<Record<string, unknown>> }>('models/BenchQueuePicker')
      const others = ['1', '2', '3', '4', '5', '6', '7', '8'].map((id) => entry(id))
      const html = async (picked: string[]): Promise<string> =>
        page(createElement(BenchQueuePicker, { page: entry('p'), others, picked, queue: [{ model: others[0], base: DEFAULT_LOAD_CONFIG, request: null, problem: null, leftOut: ['cpuMoe'] }], onToggle: () => undefined }))
      const boxes = (s: string): string[] => [...s.matchAll(/<input type="checkbox"[^>]*>/g)].map((m) => `${/checked/.test(m[0]) ? 'on' : 'off'}${/disabled/.test(m[0]) ? ' fixed' : ''}`)
      const one = await html(['1'])
      expect(boxes(one)).toEqual(['on fixed', 'on', ...Array(7).fill('off')])
      expect(one).toContain('MoE offload')
      expect(one).toContain('Chat and other jobs wait until the whole queue is done.')
      expect(boxes(await html(['1', '2', '3', '4', '5', '6', '7'])).at(-1)).toBe('off fixed')
      expect(await html([])).not.toContain('Chat and other jobs')
    })

    it('shows a Stop button between two models', async () => {
      const { BenchBetween } = await load<{ BenchBetween: ComponentType<{ queue: { at: number; total: number }; onStop: () => void }> }>('models/BenchResults')
      const html = await page(createElement(BenchBetween, { queue: { at: 2, total: 3 }, onStop: () => undefined }))
      expect(html.replace(/<svg.*?<\/svg>/g, '').replace(/<[^>]+>/g, '|')).toMatch(/Benchmark of 3 models: preparing model 2\|.*Stop the queue/)
    })
  })
})
