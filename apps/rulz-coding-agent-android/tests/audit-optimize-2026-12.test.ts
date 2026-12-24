import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import hljs from 'highlight.js/lib/common'
import { REMOTE_PROTOCOL } from '../src/shared/defaults'
import type { ProjectState, TaskRecord } from '../src/shared/types'
import type { Computer } from '../src/lib/computers'
import { escapeHtml, highlightBlock, highlightKnown } from '../src/lib/highlight'
import type { Observation } from '../src/lib/notifier'
import { createPdfStore, type PdfDeps, type PdfSource } from '../src/lib/pdfUpload'
import { runningTask, samePath } from '../src/lib/projectState'
import { RemoteLink } from '../src/lib/remote'
import { Watcher } from '../src/lib/watchers'

// The optimization audit (December 2026): work, traffic and memory the app spent for nothing.

class Socket {
  static last: Socket
  sent: { t: string; id?: string; channel?: string }[] = []
  readyState = 1
  onopen: (() => void) | null = null
  onmessage: ((e: { data: string }) => void) | null = null
  onclose: (() => void) | null = null
  onerror: (() => void) | null = null
  constructor() {
    Socket.last = this
  }
  send(data: string): void {
    this.sent.push(JSON.parse(data))
  }
  close(): void {
    this.onclose?.()
  }
  reply(msg: object): void {
    this.onmessage?.({ data: JSON.stringify(msg) })
  }
  welcome(): void {
    this.onopen?.()
    this.reply({ t: 'welcome', protocol: REMOTE_PROTOCOL, version: '0.31.0', name: 'pc' })
  }
  answer(channel: string, value: unknown): void {
    const req = this.sent.filter((m) => m.channel === channel).at(-1)!
    this.reply({ t: 'result', id: req.id, ok: true, value })
  }
}
const makeLink = (): RemoteLink => new RemoteLink(() => new Socket() as never)
const pc: Computer = { id: 'b', name: 'pc', host: '100.0.0.1', port: 7420, token: 't', slot: 1 }
const task = (id: string, outcome: TaskRecord['outcome']): TaskRecord => ({ id, title: id, startedAt: 0, outcome, steps: [], files: [] })
const state: ProjectState = {
  project: { path: 'C:\\p', name: 'P', lastOpened: 0 },
  timeline: [{ id: 'a', kind: 'assistant', text: 'Hello', taskId: 'A' }],
  tasks: [task('A', 'running')],
  running: true,
  prompt: { id: 'q', kind: 'question', question: 'Which colour?' },
  runCommand: null,
  memory: '',
  context: null,
  notes: []
}

describe('the connection', () => {
  beforeEach(() => void vi.useFakeTimers())
  afterEach(() => void vi.useRealTimers())

  it('checks that it still works without asking for the computer’s whole model list', async () => {
    const link = makeLink()
    link.connect(pc, 'Pixel')
    Socket.last.welcome()
    await vi.advanceTimersByTimeAsync(40_000)
    expect(Socket.last.sent.filter((m) => m.t === 'invoke').map((m) => m.channel)).toEqual(['app:info'])
    // Without an answer the connection still counts as dead, 10 s later.
    const first = Socket.last
    await vi.advanceTimersByTimeAsync(10_000)
    expect(Socket.last).not.toBe(first)
    link.disconnect()
  })

  it('a watcher lets go of the conversation and the tasks once they were reported, and can still tell of the question', async () => {
    const w = new Watcher(pc, 'Pixel', { changed: () => undefined, denied: () => undefined, observed: () => true }, makeLink)
    w.start()
    Socket.last.welcome()
    Socket.last.answer('projects:current', state)
    await vi.advanceTimersByTimeAsync(0)
    const again: Observation[] = []
    w.replay((o) => again.push(o))
    expect(again).toHaveLength(1)
    expect(again[0].tasks).toBeUndefined()
    expect(again[0].timeline).toBeUndefined()
    expect(again[0]).toMatchObject({ running: true, runningTaskId: 'A', prompt: { id: 'q' } })
    w.stop()
  })

  it('a watcher nobody listened to keeps the whole state for the first who does, then lets go', async () => {
    const w = new Watcher(pc, 'Pixel', { changed: () => undefined, denied: () => undefined, observed: () => false }, makeLink)
    w.start()
    Socket.last.welcome()
    Socket.last.answer('projects:current', state)
    await vi.advanceTimersByTimeAsync(0)
    const seen: Observation[] = []
    w.replay((o) => seen.push(o))
    w.replay((o) => seen.push(o))
    expect(seen[0].tasks).toHaveLength(1)
    expect(seen[0].timeline).toHaveLength(1)
    expect(seen[0].seenRunning).toEqual(['A'])
    expect(seen[1].tasks).toBeUndefined()
    expect(seen[1].prompt).toMatchObject({ id: 'q' })
    w.stop()
  })
})

describe('code colours', () => {
  afterEach(() => void vi.restoreAllMocks())

  it('come out the same as before, first time and from the cache', () => {
    const code = 'const a = "<b>" // ü'
    const js = hljs.highlight(code, { language: 'js', ignoreIllegals: true }).value
    const auto = hljs.highlightAuto(code).value
    for (let i = 0; i < 2; i++) {
      expect(highlightBlock(code, 'js', false)).toBe(js)
      expect(highlightBlock(code, undefined, false)).toBe(auto)
      expect(highlightBlock(code, 'no-such-language', false)).toBe(auto)
    }
    expect(highlightBlock('x < 1 & y', undefined, true)).toBe('x &lt; 1 &amp; y')
    expect(highlightBlock('<'.repeat(4000), undefined, false)).toBe('&lt;'.repeat(4000))
    expect(highlightKnown(code, 'no-such-language')).toBeNull()
    expect(escapeHtml('<&>')).toBe('&lt;&amp;&gt;')
  })

  it('are worked out once for a finished block, and a block still streaming in is not kept', () => {
    const known = vi.spyOn(hljs, 'highlight')
    const auto = vi.spyOn(hljs, 'highlightAuto')
    highlightBlock('let once = 1', 'js', false)
    highlightBlock('let once = 1', 'js', false)
    expect(known).toHaveBeenCalledTimes(1)
    highlightBlock('plain once', undefined, false)
    const n = auto.mock.calls.length
    highlightBlock('plain once', undefined, false)
    expect(auto).toHaveBeenCalledTimes(n)
    known.mockClear()
    highlightBlock('let part = 1', 'js', true)
    highlightBlock('let part = 1', 'js', true)
    expect(known).toHaveBeenCalledTimes(2)
  })

  it('are kept only up to a limit, the least used go first', () => {
    const block = (i: number): string => `// ${i} ${'x'.repeat(50_000)}`
    const known = vi.spyOn(hljs, 'highlight')
    highlightBlock(block(0), 'js', false)
    for (let i = 1; i < 30; i++) {
      highlightBlock(block(i), 'js', false)
      highlightBlock(block(0), 'js', false)
    }
    expect(known).toHaveBeenCalledTimes(30)
    highlightBlock(block(1), 'js', false)
    expect(known).toHaveBeenCalledTimes(31)
    // Too big to keep.
    highlightBlock(`// ${'y'.repeat(150_000)}`, 'js', false)
    highlightBlock(`// ${'y'.repeat(150_000)}`, 'js', false)
    expect(known).toHaveBeenCalledTimes(33)
  })
})

describe('shared PDFs', () => {
  const tick = (): Promise<void> => new Promise((r) => setTimeout(r, 5))
  const pdf = (name: string, released: string[]): PdfSource => ({ name, size: 5, type: 'application/pdf', slice: async (s, e) => new TextEncoder().encode('%PDF-').slice(s, e), release: () => void released.push(name) })
  const store = (over: Partial<PdfDeps> = {}) => {
    const s = createPdfStore({
      begin: async () => ({ uploadId: 'u', chunkBytes: 4 }),
      chunk: async () => undefined,
      end: async () => ({ id: '0000000000000001', name: 'x.pdf', pages: 1, bytes: 4 }),
      remove: async () => undefined,
      ...over
    })
    s.getState().setScope({ computer: 'c', project: 'p' })
    return s
  }

  it('are let go of once uploaded, once', async () => {
    const released: string[] = []
    const s = store()
    s.getState().add([pdf('a.pdf', released)])
    await tick()
    expect(s.getState().chips[0].state).toBe('ready')
    expect(released).toEqual(['a.pdf'])
    await s.getState().remove(s.getState().chips[0].key)
    expect(released).toEqual(['a.pdf'])
  })

  it('stay after a failed upload (Try again needs them), and go when removed or when another project opens', async () => {
    const released: string[] = []
    let fail = true
    const s = store({ chunk: async () => { if (fail) throw new Error('disk full') } })
    s.getState().add([pdf('a.pdf', released), pdf('b.pdf', released), pdf('c.pdf', released)])
    await tick()
    expect(s.getState().chips.map((c) => c.state)).toEqual(['error', 'error', 'error'])
    expect(released).toEqual([])
    fail = false
    s.getState().retry(s.getState().chips[0].key)
    await tick()
    expect(s.getState().chips[0].state).toBe('ready')
    expect(released).toEqual(['a.pdf'])
    await s.getState().remove(s.getState().chips[1].key)
    expect(released).toEqual(['a.pdf', 'b.pdf'])
    s.getState().setScope({ computer: 'c', project: 'other' })
    expect(released).toEqual(['a.pdf', 'b.pdf', 'c.pdf'])
  })
})

describe('the shared project helpers', () => {
  it('compare paths and find the newest running task', () => {
    expect(samePath('C:\\P', 'c:\\p')).toBe(true)
    expect(samePath('C:\\P', 'c:\\q')).toBe(false)
    expect(samePath(null, undefined)).toBe(false)
    expect(samePath('', '')).toBe(false)
    expect(runningTask([task('A', 'running'), task('B', 'running'), task('C', 'done')])?.id).toBe('B')
    expect(runningTask([task('A', 'done')])).toBeUndefined()
  })
})
