import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import hljs from 'highlight.js/lib/common'
import { REMOTE_PROTOCOL } from '../src/shared/defaults'
import type { TimelineItem } from '../src/shared/types'
import { firstShown, olderStart, PAGE } from '../src/lib/chatWindow'
import type { Computer } from '../src/lib/computers'
import { base64Of } from '../src/lib/pdfUpload'
import { link, RemoteLink, RESUME_CHECK_TIMEOUT_MS } from '../src/lib/remote'
import { bytesOfBase64 } from '../src/lib/share'
import { htmlBlocks, keepTail, textBlocks } from '../src/lib/textBlocks'
import { resyncPending, useWorkspace } from '../src/stores/workspace'

// The speed audit (December 2026): long chats and outputs, and the connection.

describe('long text in blocks', () => {
  const text = Array.from({ length: 900 }, (_, i) => (i % 7 ? `line ${i}` : '')).join('\n')
  it('is the same text, cut only after a line break', () => {
    const blocks = textBlocks(text, 500)
    expect(blocks.length).toBeGreaterThan(5)
    expect(blocks.join('')).toBe(text)
    for (const b of blocks.slice(0, -1)) expect(b.endsWith('\n')).toBe(true)
    for (const t of ['', 'a', '\n', '\n\n\n\n', 'x'.repeat(50), 'ab\n'.repeat(9)]) expect(textBlocks(t, 4).join('')).toBe(t)
    expect(textBlocks('x'.repeat(50), 4)).toHaveLength(1)
  })
  it('keeps every block but the last when text is added', () => {
    let before = textBlocks(text.slice(0, 1), 500)
    for (let n = 2; n < text.length; n += 13) {
      const now = textBlocks(text.slice(0, n), 500)
      expect(now.slice(0, before.length - 1)).toEqual(before.slice(0, -1))
      before = now
    }
  })
  it('coloured code keeps its lines, and its colours over a cut', () => {
    const code = `/* one\ntwo\nthree */\nconst a = \`x\n\${b}\ny\`\n`
    const html = hljs.highlight(code, { language: 'js' }).value
    const plain = (h: string): string => h.replace(/<[^>]*>/g, '')
    for (const lines of [1, 2, 3, 100]) {
      const blocks = htmlBlocks(html, lines)
      expect(plain(blocks.join(''))).toBe(plain(html))
      for (const b of blocks) expect(b.match(/<span/g)?.length ?? 0).toBe(b.match(/<\/span>/g)?.length ?? 0)
    }
    expect(htmlBlocks(html, 1)[1]).toBe('<span class="hljs-comment">two\n</span>')
    expect(htmlBlocks('', 5)).toEqual([''])
  })
  it('is cut at the start only now and then', () => {
    expect(keepTail('x'.repeat(125), 100)).toHaveLength(125)
    expect(keepTail('x'.repeat(126) + 'y', 100)).toBe('x'.repeat(99) + 'y')
  })
})

describe('the messages on the page', () => {
  const chat = (n: number): TimelineItem[] => Array.from({ length: n }, (_, i) => ({ id: `m${i}`, kind: 'assistant', text: 'x', taskId: 't' }))
  it('are the newest at first, and stay when new ones come', () => {
    expect(firstShown(chat(100), undefined)).toBe(100 - PAGE)
    expect(firstShown(chat(5), undefined)).toBe(0)
    expect(firstShown(chat(130), 'm80')).toBe(80)
  })
  it('stay where they are when the first one is deleted', () => {
    const all = chat(100)
    expect(firstShown(all.slice(1), 'm0', all)).toBe(0)
    expect(firstShown(all.filter((x) => !['m40', 'm41'].includes(x.id)), 'm40', all)).toBe(40)
  })
  it('go back to the newest when the first one is gone, and reach the very first', () => {
    expect(firstShown(chat(100), 'other')).toBe(100 - PAGE)
    let start = firstShown(chat(100), undefined)
    let steps = 0
    while (start > 0 && steps++ < 50) start = olderStart(start)
    expect(start).toBe(0)
  })
})

describe('base64', () => {
  it('is the same from the WebView and from the app itself', () => {
    const bytes = Uint8Array.from({ length: 30_000 }, (_, i) => (i * 7) % 256)
    const plain = Buffer.from(bytes).toString('base64')
    expect(base64Of(bytes)).toBe(plain)
    expect(Buffer.from(bytesOfBase64(plain)).equals(Buffer.from(bytes))).toBe(true)
    const own = Object.assign(bytes.slice(), { toBase64: () => 'theirs' })
    expect(base64Of(own)).toBe('theirs')
    const ctor = Uint8Array as unknown as { fromBase64?: unknown }
    const had = ctor.fromBase64
    ctor.fromBase64 = () => 'theirs'
    expect(bytesOfBase64(plain)).toBe('theirs')
    if (had) ctor.fromBase64 = had
    else delete ctor.fromBase64
  })
})

class Socket {
  static all: Socket[] = []
  sent: { t: string; id?: string; channel?: string }[] = []
  readyState = 1
  closed = false
  onopen: (() => void) | null = null
  onmessage: ((e: { data: string }) => void) | null = null
  onclose: (() => void) | null = null
  onerror: (() => void) | null = null
  constructor() {
    Socket.all.push(this)
  }
  send(data: string): void {
    this.sent.push(JSON.parse(data))
  }
  close(): void {
    this.closed = true
    this.onclose?.()
  }
  reply(msg: object): void {
    this.onmessage?.({ data: JSON.stringify(msg) })
  }
  welcome(): void {
    this.onopen?.()
    this.reply({ t: 'welcome', protocol: REMOTE_PROTOCOL, version: '0.31.0', name: 'pc' })
  }
  asked(channel: string): number {
    return this.sent.filter((m) => m.channel === channel).length
  }
}
const pc: Computer = { id: 'b', name: 'pc', host: '100.0.0.1', port: 7420, token: 't', slot: 1 }
const last = (): Socket => Socket.all.at(-1)!

describe('the connection', () => {
  beforeEach(() => {
    vi.useFakeTimers()
    Socket.all = []
  })
  afterEach(() => void vi.useRealTimers())
  const connected = (): RemoteLink => {
    const l = new RemoteLink(() => new Socket() as never)
    l.connect(pc, 'Pixel')
    last().welcome()
    return l
  }

  it('is not dropped while a whole project is still coming in, for up to half a minute', async () => {
    const l = connected()
    void l.invoke('projects:current').catch(() => undefined)
    void l.check()
    await vi.advanceTimersByTimeAsync(29_000)
    expect(Socket.all).toHaveLength(1)
    await vi.advanceTimersByTimeAsync(1_100)
    expect(Socket.all).toHaveLength(2)
    l.disconnect()
  })

  it('gets half a minute more while the computer takes a picture of the page', async () => {
    const l = connected()
    void l.invoke('run:screenshot', 'C:\\p', 'phone').catch(() => undefined)
    void l.check()
    await vi.advanceTimersByTimeAsync(59_000)
    expect(Socket.all).toHaveLength(1)
    await vi.advanceTimersByTimeAsync(1_100)
    expect(Socket.all).toHaveLength(2)
    // Not when the owner comes back to the app: a dead connection is given up as soon as for any big answer.
    last().welcome()
    void l.invoke('run:screenshot', 'C:\\p', 'phone').catch(() => undefined)
    await vi.advanceTimersByTimeAsync(5_000)
    void l.check(RESUME_CHECK_TIMEOUT_MS)
    await vi.advanceTimersByTimeAsync(14_900)
    expect(Socket.all).toHaveLength(2)
    await vi.advanceTimersByTimeAsync(200)
    expect(Socket.all).toHaveLength(3)
    l.disconnect()
  })

  it('gets no such time for a file, and less when the owner comes back', async () => {
    const l = connected()
    void l.invoke('files:read', 'C:\\p', 'a.ts').catch(() => undefined)
    void l.check()
    await vi.advanceTimersByTimeAsync(10_100)
    expect(Socket.all).toHaveLength(2)
    last().welcome()
    void l.invoke('projects:current').catch(() => undefined)
    void l.check(RESUME_CHECK_TIMEOUT_MS)
    await vi.advanceTimersByTimeAsync(14_900)
    expect(Socket.all).toHaveLength(2)
    await vi.advanceTimersByTimeAsync(200)
    expect(Socket.all).toHaveLength(3)
    l.disconnect()
  })

  it('a big request from before the phone slept gives a dead connection no more time', async () => {
    const l = connected()
    void l.invoke('projects:current').catch(() => undefined)
    vi.setSystemTime(Date.now() + 3_600_000)
    void l.check(RESUME_CHECK_TIMEOUT_MS)
    await vi.advanceTimersByTimeAsync(10_100)
    expect(Socket.all).toHaveLength(2)
    l.disconnect()
  })

  it('is given up sooner when the owner comes back, unless something else is on its way', async () => {
    // Also with the slower check of the heartbeat under way.
    for (const heartbeat of [false, true]) {
      const l = connected()
      const n = Socket.all.length
      if (heartbeat) void l.check()
      void l.check(RESUME_CHECK_TIMEOUT_MS)
      await vi.advanceTimersByTimeAsync(4_900)
      expect(Socket.all).toHaveLength(n)
      await vi.advanceTimersByTimeAsync(200)
      expect(Socket.all).toHaveLength(n + 1)
      // The slower check does not drop the new connection.
      last().welcome()
      await vi.advanceTimersByTimeAsync(6_000)
      expect(Socket.all).toHaveLength(n + 1)
      l.disconnect()
    }
    const busy = connected()
    const n = Socket.all.length
    void busy.invoke('task:start', 'C:\\p', 'x').catch(() => undefined)
    void busy.check(RESUME_CHECK_TIMEOUT_MS)
    await vi.advanceTimersByTimeAsync(9_900)
    expect(Socket.all).toHaveLength(n)
    await vi.advanceTimersByTimeAsync(200)
    expect(Socket.all).toHaveLength(n + 1)
    busy.disconnect()
  })

  it('is tried again at once after it had lasted, then slower; never at once in the background or when it never lasts', async () => {
    const l = connected()
    await vi.advanceTimersByTimeAsync(11_000)
    last().close()
    expect(l.state).toMatchObject({ kind: 'connecting', attempt: 1 })
    await vi.advanceTimersByTimeAsync(0)
    expect(Socket.all).toHaveLength(2)
    last().close()
    await vi.advanceTimersByTimeAsync(900)
    expect(Socket.all).toHaveLength(2)
    await vi.advanceTimersByTimeAsync(1_200)
    expect(Socket.all).toHaveLength(3)
    last().welcome()
    last().close()
    await vi.advanceTimersByTimeAsync(900)
    expect(Socket.all).toHaveLength(3)
    await vi.advanceTimersByTimeAsync(200)
    expect(Socket.all).toHaveLength(4)
    last().welcome()
    await vi.advanceTimersByTimeAsync(11_000)
    l.backgroundIdle = true
    last().close()
    await vi.advanceTimersByTimeAsync(500)
    expect(Socket.all).toHaveLength(4)
    l.disconnect()
  })

  it('a try that hangs is replaced when the owner comes back, one that just started is not', async () => {
    const l = new RemoteLink(() => new Socket() as never)
    l.connect(pc, 'Pixel')
    void l.check()
    expect(Socket.all).toHaveLength(1)
    await vi.advanceTimersByTimeAsync(2_100)
    void l.check()
    expect(Socket.all).toHaveLength(2)
    // Opened, waiting for the welcome: left alone.
    last().onopen?.()
    await vi.advanceTimersByTimeAsync(3_000)
    void l.check()
    expect(Socket.all).toHaveLength(2)
    l.disconnect()
  })
})

describe('the open project', () => {
  const state = { project: { path: 'C:\\p', name: 'P', lastOpened: 0 }, timeline: [], tasks: [], running: false, prompt: null, runCommand: null, memory: '', context: null, notes: [] }
  const answer = (channel: string, value: unknown): void => {
    const m = last().sent.filter((x) => x.channel === channel).at(-1)!
    last().reply({ t: 'result', id: m.id, ok: true, value })
  }
  beforeEach(() => {
    Socket.all = []
    vi.stubGlobal('WebSocket', Socket)
  })
  afterEach(() => {
    link.disconnect()
    vi.unstubAllGlobals()
  })

  it('opens without asking for its whole state again, but only once that came on this connection', async () => {
    link.connect(pc, 'Pixel')
    last().welcome()
    const synced = useWorkspace.getState().resync()
    expect(resyncPending()).toBe(true)
    answer('projects:current', state)
    await synced
    expect(resyncPending()).toBe(false)
    expect(await useWorkspace.getState().open('c:\\P')).toBe(true)
    expect(last().asked('projects:open')).toBe(0)
    void useWorkspace.getState().open('C:\\other')
    expect(last().asked('projects:open')).toBe(1)
    // The computer is leaving it for the other one: a tap back must reach it.
    void useWorkspace.getState().open('C:\\p')
    expect(last().asked('projects:open')).toBe(2)
    // Another connection: what is here can be old.
    link.connect(pc, 'Pixel')
    last().welcome()
    void useWorkspace.getState().open('C:\\p')
    expect(last().asked('projects:open')).toBe(1)
  })

  it('a resync that failed does not count, and is over', async () => {
    link.connect(pc, 'Pixel')
    last().welcome()
    const synced = useWorkspace.getState().resync()
    link.connect(pc, 'Pixel')
    await synced
    expect(resyncPending()).toBe(false)
    last().welcome()
    void useWorkspace.getState().open('C:\\p')
    expect(last().asked('projects:open')).toBe(1)
  })
})
