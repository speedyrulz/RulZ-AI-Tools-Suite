/// <reference lib="dom" />
// Optimization audit of 2026-12-28, the window: the request log of the Developer page, a start that does not wait for
// nvidia-smi, opening a long adventure, and the log boxes. Counts of what is drawn, no wall-clock times.
import { act, createElement, Fragment, Profiler, useLayoutEffect, useState, type ComponentType, type ReactNode } from 'react'
import type { Root } from 'react-dom/client'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import type { Adventure } from '@shared/adventure'
import { DEFAULT_SETTINGS } from '@shared/defaults'
import type { EngineLogLine, EngineUpdateStatus } from '@shared/engineUpdate'
import type { ApiRequestLog, ApiServerStatus, HardwareSnapshot } from '@shared/types'
import { miniDom, MiniNode } from './helpers/miniDom'

type Props = Record<string, any>
const h = vi.hoisted(() => ({ calls: [] as [string, ...unknown[]][], answers: {} as Record<string, (...args: any[]) => unknown>, listeners: new Map<string, Set<(payload: any) => void>>() }))

// The small DOM of these tests has no layout and no portals, so the Radix parts are drawn in place.
const plain = (tag: string) => ({ children }: Props): ReactNode => createElement(tag, null, children)
const passed = ({ children }: Props): ReactNode => createElement(Fragment, null, children)
/** Radix draws the content of a dialog one step after the dialog itself, so an effect for the opening finds no content yet. */
const later = ({ children }: Props): ReactNode => {
  const [mounted, setMounted] = useState(false)
  useLayoutEffect(() => setMounted(true), [])
  return mounted ? createElement(Fragment, null, children) : null
}
vi.mock('@radix-ui/react-dialog', () => ({
  Root: (p: Props) => (p.open ? createElement(Fragment, null, p.children) : null),
  Portal: later,
  Overlay: () => null,
  Content: plain('section'),
  Title: plain('h2'),
  Description: plain('p'),
  Close: () => null
}))
vi.mock('@radix-ui/react-tooltip', () => ({ Root: passed, Trigger: passed, Portal: () => null, Content: () => null, Provider: passed }))
vi.mock('@radix-ui/react-dropdown-menu', () => ({ Root: passed, Trigger: passed, Portal: () => null, Content: () => null, Item: () => null, Separator: () => null }))
vi.mock('@radix-ui/react-switch', () => ({ Root: () => null, Thumb: () => null }))
vi.mock('sonner', () => ({ toast: Object.assign(vi.fn(), { error: vi.fn(), success: vi.fn(), message: vi.fn(), warning: vi.fn() }) }))

vi.stubGlobal('IS_REACT_ACT_ENVIRONMENT', true)
vi.stubGlobal('localStorage', { getItem: () => null, setItem: () => undefined, removeItem: () => undefined })
vi.stubGlobal('window', {
  addEventListener: () => undefined,
  removeEventListener: () => undefined,
  matchMedia: () => ({ matches: false, addEventListener: () => undefined }),
  rulz: {
    invoke: async (channel: string, ...args: unknown[]) => {
      h.calls.push([channel, ...args])
      return h.answers[channel]?.(...args) ?? null
    },
    on: (channel: string, fn: (payload: any) => void) => {
      if (!h.listeners.has(channel)) h.listeners.set(channel, new Set())
      h.listeners.get(channel)!.add(fn)
      return () => h.listeners.get(channel)!.delete(fn)
    }
  }
})

// Loaded by a computed path: the node tsconfig has no JSX setting, so it cannot type-check a .tsx import.
const load = async <T = Record<string, ComponentType<any>>,>(path: string): Promise<T> => (await import(/* @vite-ignore */ `../src/renderer/src/${path}`)) as T
const emit = (channel: string, payload: unknown): void => [...(h.listeners.get(channel) ?? [])].forEach((fn) => fn(payload))
/** Each event on its own, as they come from the main process: React can not take several together. */
const emitEach = async (channel: string, payloads: unknown[]): Promise<void> => {
  for (const p of payloads) await act(async () => emit(channel, p))
}

let box: MiniNode
let root: Root
/** How often React drew something. */
let drawn = 0
const show = (ui: ReactNode): Promise<void> => act(async () => root.render(createElement(Profiler, { id: 'page', onRender: () => drawn++ }, ui)))
const pass = (ms: number): Promise<void> => act(async () => void (await vi.advanceTimersByTimeAsync(ms)))
/** `ms` again and again, each on its own: React would take what happens in one `act` together. */
const passEach = async (ms: number, times: number): Promise<void> => {
  for (let i = 0; i < times; i++) await pass(ms)
}
const props = (n: MiniNode): Props => (n as unknown as Props)[Object.keys(n).find((k) => k.startsWith('__reactProps$'))!] ?? {}
const drawnDuring = async (fn: () => Promise<void>): Promise<number> => {
  const before = drawn
  await fn()
  return drawn - before
}

beforeEach(async () => {
  vi.resetModules()
  vi.useFakeTimers()
  h.calls.length = 0
  h.answers = {}
  h.listeners.clear()
  drawn = 0
  Object.assign(MiniNode.prototype, { scrollIntoView: () => undefined })
  box = miniDom()
  root = (await import('react-dom/client')).createRoot(box as unknown as Element)
  const { useApp } = await import('../src/renderer/src/stores/app')
  useApp.setState({ settings: structuredClone(DEFAULT_SETTINGS) })
})
afterEach(async () => {
  await act(async () => root.unmount())
  delete (MiniNode.prototype as Props).scrollIntoView
  vi.useRealTimers()
})

describe('the Developer page', () => {
  /** How often a row of the log was drawn, and how often the page around it. */
  const count = { rows: 0, page: 0 }
  const entry = (i: number, over: Partial<ApiRequestLog> = {}): ApiRequestLog => {
    const e = { id: `e${i}`, at: 1.7e12 + i * 1000, method: 'POST', path: `/v1/chat/${i}`, phase: 'done', status: 200, durationMs: 1200, ...over } as ApiRequestLog
    const { method } = e
    return Object.defineProperty(e, 'method', { enumerable: true, get: () => (count.rows++, method) })
  }
  const rows = (): MiniNode[] => box.all((n) => n.getAttribute('aria-controls') === 'request-detail')

  beforeEach(async () => {
    const { useServer } = await import('../src/renderer/src/stores/server')
    const status = { running: true, host: '127.0.0.1', port: 1234, requestCount: 0 } as ApiServerStatus
    h.answers = {
      'server:status': () => Object.defineProperty(status, 'jitInstances', { get: () => (count.page++, []) }),
      'server:log': () => Array.from({ length: 300 }, (_, i) => entry(i))
    }
    await useServer.getState().init()
    await show(createElement((await load('pages/DeveloperPage.tsx')).DeveloperPage))
  })

  it('draws only the request that changed, not the page and the 300 others', async () => {
    expect(rows()).toHaveLength(300)
    Object.assign(count, { rows: 0, page: 0 })
    const requests = [entry(300, { phase: 'running', status: undefined }), entry(300), entry(301, { phase: 'loading', status: undefined }), entry(301, { status: 404 })]
    await emitEach('server:request', requests)
    expect(count).toEqual({ rows: requests.length, page: 0 })
    // The newest 300 are shown, each with its own state.
    expect(rows()).toHaveLength(300)
    expect(rows()[0].textContent).toContain('/v1/chat/2')
    expect(rows().at(-2)!.textContent).toMatch(/200POST \/v1\/chat\/300/)
    expect(rows().at(-1)!.textContent).toMatch(/404POST \/v1\/chat\/301/)
  })

  it('shows the same time as before, and opens and closes a request', async () => {
    const e = entry(7)
    expect(rows()[7].childNodes[0].textContent).toBe(new Date(e.at).toLocaleTimeString([], { hour12: false }))
    count.rows = 0
    const isOpen = (i: number): string | null => rows()[i].getAttribute('aria-expanded')
    await act(async () => rows()[7].click())
    expect([isOpen(7), isOpen(8)]).toEqual(['true', 'false'])
    expect(box.textContent).toContain('Status 200')
    await act(async () => rows()[8].click())
    expect([isOpen(7), isOpen(8)]).toEqual(['false', 'true'])
    await act(async () => rows()[8].click())
    expect(isOpen(8)).toBe('false')
    expect(box.textContent).not.toContain('Status 200')
    // Two rows change at most, and the details name the request once.
    expect(count.rows).toBeLessThanOrEqual(8)
  })

  it('empties the log', async () => {
    await act(async () => box.button('Clear')!.click())
    expect(h.calls.at(-1)).toEqual(['server:clearLog'])
    expect(rows()).toEqual([])
    expect(box.textContent).toContain('No requests yet.')
  })
})

describe('the start', () => {
  const reading = (at: number): HardwareSnapshot => ({ gpus: [], ramUsedBytes: at, ramTotalBytes: 100, at })
  const start = async (hardware: () => unknown) => {
    h.answers = { 'models:list': () => [{ id: 'm' }], 'instances:list': () => [{ instanceId: 'i' }], 'hardware:snapshot': hardware }
    const { useModels } = await import('../src/renderer/src/stores/models')
    let state = 'waiting'
    void useModels.getState().init().then(
      () => (state = 'ready'),
      () => (state = 'failed')
    )
    await vi.advanceTimersByTimeAsync(0)
    return { state: () => state, get: useModels.getState }
  }

  it('does not wait for nvidia-smi, and takes its answer when it comes', async () => {
    let answer = (_: HardwareSnapshot): void => undefined
    const s = await start(() => new Promise<HardwareSnapshot>((r) => (answer = r)))
    expect(s.state()).toBe('ready')
    expect(s.get()).toMatchObject({ models: [{ id: 'm' }], instances: [{ instanceId: 'i' }], hardware: null })
    answer(reading(5))
    await vi.advanceTimersByTimeAsync(0)
    expect(s.get().hardware).toEqual(reading(5))
  })

  it('keeps a newer reading that arrived first', async () => {
    let answer = (_: HardwareSnapshot): void => undefined
    const s = await start(() => new Promise<HardwareSnapshot>((r) => (answer = r)))
    emit('hardware:update', reading(9))
    answer(reading(5))
    await vi.advanceTimersByTimeAsync(0)
    expect(s.get().hardware).toEqual(reading(9))
  })

  it('has the models when the reading fails', async () => {
    const s = await start(() => Promise.reject(new Error('no')))
    expect(s.state()).toBe('ready')
    expect(s.get()).toMatchObject({ models: [{ id: 'm' }], hardware: null })
    emit('hardware:update', reading(9))
    expect(s.get().hardware).toEqual(reading(9))
  })
})

describe('opening a long adventure', () => {
  const COUNT = 60
  const passages = (): string[] => box.all((n) => n.getAttribute('aria-label') === 'Passage tools').map((n) => /Passage (\d+)\./.exec(n.parentNode!.textContent)![1])
  const all = Array.from({ length: COUNT }, (_, i) => `${i}`)
  let jumps = 0
  let scroller: MiniNode & { scrollTop: number }

  beforeEach(async () => {
    jumps = 0
    // 100 px for each passage.
    Object.defineProperty(MiniNode.prototype, 'scrollHeight', { configurable: true, get: () => passages().length * 100 })
    Object.assign(MiniNode.prototype, { scrollIntoView: () => jumps++ })
    const node = (i: number) => ({ id: `n${i}`, parentId: i ? `n${i - 1}` : null, input: i ? { kind: 'action', text: `step to ${i}` } : { kind: 'start' }, text: `Passage ${i}.`, choices: [], ended: false, state: { inventory: [], flags: [], stats: {} }, edited: false, rev: 1, createdAt: i })
    const adv = { id: 'v', setup: { title: 'Quest', modelId: null }, nodes: Object.fromEntries(all.map((_, i) => [`n${i}`, node(i)])), rootId: 'n0', rev: 1 } as unknown as Adventure
    const { useAdventure } = await import('../src/renderer/src/stores/adventure')
    useAdventure.setState({ adv, position: `n${COUNT - 1}`, job: null, panelOpen: false })
    await show(createElement((await load('components/adventure/PlayView.tsx')).PlayView))
    scroller = box.all((n) => 'onScroll' in props(n))[0] as typeof scroller
  })
  afterEach(() => {
    delete (MiniNode.prototype as Props).scrollHeight
  })
  /** The next older passages. */
  const step = (): Promise<void> => act(async () => void (await vi.advanceTimersToNextTimerAsync()))
  const scroll = (scrollTop: number): Promise<void> => act(async () => props(scroller).onScroll({ currentTarget: Object.assign(scroller, { scrollTop, clientHeight: 300 }) }))

  it('draws the newest passages at once and the older ones in short steps', async () => {
    expect(passages()).toEqual(all.slice(-8))
    const steps: number[] = []
    for (let had = 8; had < COUNT && steps.length < COUNT; had = passages().length) {
      await step()
      steps.push(passages().length - had)
    }
    // At most 32 in one go, however long the story is, and in the end all of them, with what led to each.
    expect(steps[0]).toBe(2)
    expect(Math.max(...steps)).toBeLessThanOrEqual(32)
    expect(passages()).toEqual(all)
    expect(box.all((n) => n.nodeName === 'P' && n.textContent.includes('step to'))).toHaveLength(COUNT - 1)
  })

  it('stays at the end of the story while the older passages come', async () => {
    scroller.scrollTop = 500
    for (let i = 0; i < 3; i++) {
      const before = jumps
      await step()
      // To the end marker, as after every other change; the box itself is not moved below it.
      expect(jumps).toBe(before + 1)
    }
    expect(passages().length).toBeGreaterThan(8)
    expect(scroller.scrollTop).toBe(500)
  })

  it('lets a reader go who scrolls up while the older passages come', async () => {
    const end = (): number => passages().length * 100 - 300
    Object.assign(MiniNode.prototype, { scrollIntoView: () => (jumps++, (scroller.scrollTop = end())) })
    await scroll(end())
    const before = end()
    for (let i = 0; i < 3; i++) await step()
    // The browser tells of the longer page and of the reader's first move in one event: further down the page than the end
    // was before, but a move up all the same.
    const top = end() - 120
    expect(top).toBeGreaterThan(before)
    await scroll(top)
    const had = jumps
    await step()
    expect([jumps, scroller.scrollTop]).toEqual([had, top])
  })

  it('leaves a reader who scrolled up where they are', async () => {
    await scroll(400)
    await scroll(100)
    const before = jumps
    await step()
    expect(passages().length).toBeGreaterThan(8)
    expect([jumps, scroller.scrollTop]).toEqual([before, 100])
    // At the very top the browser keeps nothing in place: the text that was there must not move down.
    await scroll(0)
    const had = passages().length
    await step()
    expect(passages().length).toBeGreaterThan(had)
    expect([jumps, scroller.scrollTop]).toEqual([before, (passages().length - had) * 100])
  })
})

describe('the log of a rental', () => {
  const lines = (n: number): string[] => Array.from({ length: n }, (_, i) => `step ${i}`)
  let log: MiniNode & { scrollTop: number; scrollHeight: number; clientHeight: number }
  let shown: string[]
  const scroll = (scrollTop: number): Promise<void> => act(async () => props(log).onScroll?.({ currentTarget: Object.assign(log, { scrollTop }) }))

  beforeEach(async () => {
    shown = lines(3)
    h.answers = { 'remote:log': () => [...shown] }
    const { RentalLogDialog } = await load('components/remote/RentalDialogs.tsx')
    await show(createElement(RentalLogDialog, { rental: { id: 'r1', gpuName: 'RTX 4090', numGpus: 1 }, onClose: () => undefined }))
    log = Object.assign(box.querySelector('pre')!, { scrollTop: 0, scrollHeight: 5000, clientHeight: 500 })
    expect(log.textContent).toBe('step 0\nstep 1\nstep 2')
  })

  it('stays where the reader scrolled to, with and without new lines', async () => {
    await scroll(1000)
    await pass(3000)
    expect(log.scrollTop).toBe(1000)
    shown = lines(4)
    await pass(3000)
    expect(log.textContent).toBe('step 0\nstep 1\nstep 2\nstep 3')
    expect(log.scrollTop).toBe(1000)
  })

  it('follows new lines for a reader at the end', async () => {
    await scroll(1000)
    await scroll(4490)
    shown = lines(4)
    await pass(3000)
    expect(log.scrollTop).toBe(5000)
  })

  it('draws nothing when the log did not change', async () => {
    // React looks once more after the first lines before it sees that nothing changes.
    await pass(3000)
    expect(await drawnDuring(() => passEach(3000, 5))).toBe(0)
    expect(h.calls.filter((c) => c[0] === 'remote:log')).toHaveLength(7)
  })
})

describe('the output of a job', () => {
  const log = (): MiniNode => box.all((n) => n.getAttribute('role') === 'log')[0]
  const shown = (): string[] => (log()?.childNodes ?? []).map((n) => n.textContent)
  const line = (i: number): string => `blk.${i}.attn_k.weight`
  const burst = Array.from({ length: 300 }, (_, i) => line(i))
  const colours = (): string[] => log().childNodes.map((n) => props(n).className ?? '')

  it('is drawn once for a burst of lines while quantizing', async () => {
    h.answers = { 'quantize:status': () => ({ quantize: 'q', imatrix: null, perplexity: null, converter: null, python: null, error: null }) }
    await show(createElement((await load('components/models/QuantizeDialog.tsx')).QuantizeDialog, { open: true, modelId: null, onClose: () => undefined }))
    const times = await drawnDuring(async () => {
      await emitEach('quantize:log', burst)
      await pass(100)
    })
    // One for the lines; the job of this test is not started, so nothing else changes.
    expect(times).toBe(1)
    expect(shown()).toEqual(burst)
    await emitEach('quantize:log', ['x.cpp:1: note: declared here', 'warning: old', 'it Failed', 'fine'])
    await pass(100)
    expect(shown()).toEqual([...burst, 'x.cpp:1: note: declared here', 'warning: old', 'it Failed', 'fine'])
    expect(colours().slice(-4)).toEqual(['text-warn', 'text-warn', 'text-danger', ''])
  })

  it('keeps the newest 2000 lines', async () => {
    await show(createElement((await load('components/models/QuantizeDialog.tsx')).QuantizeDialog, { open: true, modelId: null, onClose: () => undefined }))
    await act(async () => Array.from({ length: 1500 }, (_, i) => emit('quantize:log', line(i))))
    await pass(100)
    await act(async () => Array.from({ length: 1000 }, (_, i) => emit('quantize:log', line(1500 + i))))
    await pass(100)
    expect(shown()).toHaveLength(2000)
    expect([shown()[0], shown().at(-1)]).toEqual([line(500), line(2499)])
  })

  it('starts empty for the next conversion, without lines of the last one that were still waiting', async () => {
    h.answers = { 'adapters:converterStatus': () => ({ available: true, python: 'p', script: 's', error: null }), 'adapters:convert': () => new Promise(() => undefined) }
    const { AdapterConvertDialog } = await load('components/models/AdapterConvertDialog.tsx')
    const dialog = (open: boolean): Promise<void> => show(createElement(AdapterConvertDialog, { open, onClose: () => undefined }))
    await dialog(true)
    const input = (placeholder: string): MiniNode => box.all((n) => props(n).placeholder === placeholder)[0]
    await act(async () => props(input('Folder with adapter_config.json')).onChange({ target: { value: 'C:/lora' } }))
    await act(async () => props(input('my-adapter.gguf')).onChange({ target: { value: 'lora.gguf' } }))
    const times = await drawnDuring(async () => {
      await emitEach('adapters:convertLog', burst)
      await pass(100)
    })
    expect(times).toBe(1)
    // A "note:" is not marked here, as before.
    await emitEach('adapters:convertLog', ['note: x', 'last words'])
    await pass(50)
    await act(async () => box.all((n) => n.nodeName === 'BUTTON' && n.textContent.trim() === 'Convert')[0].click())
    await emitEach('adapters:convertLog', ['note: new', 'warn'])
    await pass(1000)
    expect(shown()).toEqual(['note: new', 'warn'])
    expect(colours()).toEqual(['', 'text-warn'])
    // Closed: lines still waiting are not shown at the next opening.
    await emitEach('adapters:convertLog', ['too late'])
    await dialog(false)
    await dialog(true)
    await pass(1000)
    expect(box.textContent).not.toContain('too late')
    expect(h.listeners.get('adapters:convertLog')!.size).toBe(1)
  })

  it('changes the llama.cpp build log once for a burst, and keeps the runs apart', async () => {
    const status = (seq: number, runId: number): EngineUpdateStatus => ({ seq, runId, running: true, step: 'Building' }) as EngineUpdateStatus
    h.answers = { 'engineUpdate:status': () => status(1, 1), 'engineUpdate:log': () => ({ runId: 1, lines: ['one', 'two'], lastIndex: 2 }) }
    const { useEngineUpdate } = await import('../src/renderer/src/stores/engineUpdate')
    const at = (runId: number, index: number, text: string): EngineLogLine => ({ runId, index, line: text })
    const started = useEngineUpdate.getState().init()
    // In the snapshot already, so not shown twice.
    emit('engineUpdate:log', at(1, 2, 'two'))
    await started
    await vi.advanceTimersByTimeAsync(100)
    let changes = 0
    const off = useEngineUpdate.subscribe(() => changes++)
    burst.forEach((l, i) => emit('engineUpdate:log', at(1, i + 3, l)))
    await vi.advanceTimersByTimeAsync(100)
    expect(changes).toBe(1)
    expect(useEngineUpdate.getState().log).toEqual(['one', 'two', ...burst])
    // The next update empties the log; the last line of the one before is not put back.
    emit('engineUpdate:log', at(1, 303, 'late'))
    emit('engineUpdate:changed', status(2, 2))
    await vi.advanceTimersByTimeAsync(100)
    expect(useEngineUpdate.getState().log).toEqual([])
    emit('engineUpdate:log', at(2, 1, 'fresh'))
    await vi.advanceTimersByTimeAsync(100)
    expect(useEngineUpdate.getState().log).toEqual(['fresh'])
    off()
  })

  it('is not drawn again when a server log was read again without new lines', async () => {
    let lines = burst
    h.answers = { 'instances:log': () => [...lines] }
    const { useApp } = await import('../src/renderer/src/stores/app')
    useApp.setState({ logInstanceId: 'i1' })
    await show(createElement((await load('components/models/LogDialog.tsx')).LogDialog))
    await pass(1000)
    expect(await drawnDuring(() => passEach(1000, 5))).toBe(0)
    lines = [...burst.slice(1), 'an error']
    expect(await drawnDuring(() => pass(1000))).toBe(1)
    const rows = box.all((n) => n.nodeName === 'DIV' && 'className' in props(n) && /^(blk|an error)/.test(n.textContent) && n.childNodes.every((c) => c.nodeType === 3))
    expect(rows.map((n) => n.textContent)).toEqual(lines)
    expect(props(rows.at(-1)!).className).toBe('text-danger')
  })

  it('of a server is at its end again when the same log is opened once more', async () => {
    h.answers = { 'instances:log': () => [...burst] }
    const { useApp } = await import('../src/renderer/src/stores/app')
    const open = (logInstanceId: string | null): Promise<void> => act(async () => useApp.setState({ logInstanceId }))
    let jumps = 0
    Object.assign(MiniNode.prototype, { scrollIntoView: () => jumps++ })
    await show(createElement((await load('components/models/LogDialog.tsx')).LogDialog))
    for (let i = 0; i < 2; i++) {
      jumps = 0
      await open('i1')
      await pass(0)
      expect(box.textContent).toContain(burst.at(-1))
      expect(jumps).toBe(1)
      // Nothing new comes: the reader is left alone.
      await pass(3000)
      expect(jumps).toBe(1)
      await open(null)
      expect(box.textContent).toBe('')
    }
  })
})
