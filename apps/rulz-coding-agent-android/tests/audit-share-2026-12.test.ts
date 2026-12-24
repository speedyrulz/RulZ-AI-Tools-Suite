// Sharing into the app (audit of December 2026): the real ShareHost, stores and connection, with a pretend computer
// and pretend phone. A component call stands for one render; its effects run at once.
import { beforeEach, describe, expect, it, vi } from 'vitest'

/* eslint-disable @typescript-eslint/no-explicit-any */
const h = vi.hoisted(() => ({
  toasts: [] as string[],
  /** What native hands over next. */
  pending: null as unknown,
  released: [] as string[],
  shared: null as (() => void) | null
}))
vi.mock('react', async (orig) => {
  const r: any = await orig()
  const o = { ...r, useEffect: (f: any) => void f() }
  return { ...o, default: o }
})
vi.mock('zustand', async () => {
  const { createStore } = await import('zustand/vanilla')
  return {
    create: (f: any) => {
      const s = createStore(f)
      return Object.assign((sel?: any) => (sel ? sel(s.getState()) : s.getState()), s)
    }
  }
})
vi.mock('sonner', () => ({ toast: { error: (m: string) => void h.toasts.push(m), success: () => undefined } }))
vi.mock('@capacitor/app', () => ({ App: { addListener: async () => ({ remove: () => undefined }) } }))
vi.mock('@capacitor/browser', () => ({ Browser: {} }))
vi.mock('@capacitor/preferences', () => ({ Preferences: { get: async () => ({ value: null }), set: async () => undefined } }))
vi.mock('@capacitor/core', () => ({
  Capacitor: { isNativePlatform: () => true },
  registerPlugin: () => ({
    addListener: async (_: string, f: () => void) => {
      h.shared = f
      return { remove: () => undefined }
    },
    takePending: async () => {
      const item = h.pending
      h.pending = null
      return { item }
    },
    readChunk: async (o: { length: number }) => ({ data: btoa('%PDF-'.padEnd(o.length, 'x').slice(0, o.length)), bytes: o.length }),
    release: async (o: { ids: string[] }) => void h.released.push(...o.ids)
  })
}))

const A = 'C:\\A'
const B = 'C:\\B'
/** The computer: which project it has open, whether it answers, whether it knows the PDF channels, and its answers kept back (when held). */
const pc = { project: A, silent: false, pdfs: true, held: null as (() => void)[] | null }

class FakeSocket {
  static all: FakeSocket[] = []
  sent: { channel?: string; args?: unknown[] }[] = []
  onopen: any
  onmessage: any
  onclose: any
  onerror: any
  constructor() {
    FakeSocket.all.push(this)
    setTimeout(() => this.onopen?.({}), 0)
  }
  close(): void {
    this.onclose?.({})
  }
  reply(m: unknown): void {
    this.onmessage?.({ data: JSON.stringify(m) })
  }
  send(d: string): void {
    const m = JSON.parse(d)
    this.sent.push(m)
    if (m.t === 'hello') return void this.reply({ t: 'welcome', protocol: 1, version: '0.31.0', name: 'pc' })
    if (pc.silent) return
    const ok = (value: unknown): void => void setTimeout(() => this.reply({ t: 'result', id: m.id, ok: true, value }), 5)
    if (m.channel === 'projects:current') {
      if (pc.held) return void pc.held.push(() => this.send(d))
      return ok({ project: { path: pc.project, name: 'P', lastOpened: 0 }, timeline: [], tasks: [], running: false, prompt: null, runCommand: null, memory: '', context: null })
    }
    if (String(m.channel).startsWith('pdf:')) {
      if (!pc.pdfs) return void setTimeout(() => this.reply({ t: 'result', id: m.id, ok: false, error: `Unknown request: ${m.channel}` }), 5)
      return ok(m.channel === 'pdf:uploadBegin' ? { uploadId: 'u', chunkBytes: 1000 } : m.channel === 'pdf:uploadEnd' ? { id: 'a'.repeat(16), name: 'a.pdf', pages: 1, bytes: 5 } : null)
    }
    ok(null)
  }
}
vi.stubGlobal('WebSocket', FakeSocket)

/** The computer sends what it kept back. */
const letGo = (): void => {
  const held = pc.held ?? []
  pc.held = null
  held.forEach((f) => f())
}
const wait = (n = 40): Promise<void> => new Promise((r) => setTimeout(r, n))
const pdf = (id: string, more = {}): object => ({ id, name: `${id}.pdf`, size: 5, type: 'application/pdf', ...more })
const textOf = (node: any): string => (typeof node === 'string' ? node : Array.isArray(node) ? node.map(textOf).join('') : node?.props ? textOf(node.props.children) : '')

async function boot() {
  vi.resetModules()
  FakeSocket.all = []
  Object.assign(h, { toasts: [], pending: null, released: [], shared: null })
  Object.assign(pc, { project: A, silent: false, pdfs: true, held: null })
  const { useLink } = await import('../src/stores/link')
  const { useWorkspace } = await import('../src/stores/workspace')
  const { useComposer, draftOf } = await import('../src/stores/composer')
  const { usePdf } = await import('../src/stores/pdf')
  const { link } = await import('../src/lib/remote')
  const { ShareHost } = await import('../src/components/ShareHost')
  // As App does after every connection.
  link.onState((s) => void (s.kind === 'connected' && useWorkspace.getState().resync()))
  const c = { id: 'pc', name: 'pc', host: '1.1.1.1', port: 7420, token: 't', slot: 0 }
  useLink.setState({ loaded: true, computers: [c], currentId: 'pc' } as any)
  return { c, link, useLink, useWorkspace, useComposer, draftOf, usePdf, render: () => textOf(ShareHost()) }
}
/** Connects, and waits until the project has loaded. */
async function connect(s: Pick<Booted, 'c' | 'link' | 'useWorkspace'>): Promise<void> {
  const before = s.useWorkspace.getState().synced
  s.link.connect(s.c as any, 'phone')
  await vi.waitFor(() => expect(s.useWorkspace.getState().synced).toBeGreaterThan(before))
}
type Booted = Awaited<ReturnType<typeof boot>>

/** Project A open and loaded, then the connection gone and B opened on the computer. */
async function awayWhileSwitched(): Promise<Booted> {
  const s = await boot()
  await connect(s)
  expect(s.useWorkspace.getState().project?.path).toBe(A)
  s.link.disconnect()
  pc.project = B
  return s
}

describe('16: a share waits for the project that is open on the computer now', () => {
  it('puts a shared link in the project open there now, not in the one from before the drop', async () => {
    const s = await awayWhileSwitched()
    s.useComposer.getState().setPendingShare({ kind: 'text', text: 'https://x.test/a' })
    pc.held = []
    s.link.connect(s.c as any, 'phone')
    await vi.waitFor(() => expect(pc.held?.length).toBe(1))
    expect(s.link.connected).toBe(true)
    // Connected, but B has not come in yet.
    expect(s.useWorkspace.getState().project?.path).toBe(A)
    expect(s.render()).toMatch(/^Checking which project is open/)
    expect(s.useComposer.getState().pendingShare).not.toBeNull()
    letGo()
    await vi.waitFor(() => expect(s.useWorkspace.getState().project?.path).toBe(B))
    s.render()
    expect(s.useComposer.getState().pendingShare).toBeNull()
    expect([s.draftOf(A), s.draftOf(B)]).toEqual(['', 'https://x.test/a'])
  })

  it('does not start uploading a shared PDF into the old project', async () => {
    const s = await awayWhileSwitched()
    s.useComposer.getState().setPendingShare({ kind: 'pdfs', files: [pdf('s1') as any] })
    pc.held = []
    s.link.connect(s.c as any, 'phone')
    await vi.waitFor(() => expect(pc.held?.length).toBe(1))
    s.render()
    expect(s.usePdf.getState().chips).toEqual([])
    letGo()
    await vi.waitFor(() => expect(s.useWorkspace.getState().project?.path).toBe(B))
    s.render()
    await vi.waitFor(() => expect(s.usePdf.getState().chips.map((x) => x.state)).toEqual(['ready']))
    expect(FakeSocket.all.flatMap((x) => x.sent).filter((m) => m.channel === 'pdf:uploadBegin').map((m) => m.args?.[0])).toEqual([B])
  })

  it('does not wait for another load when the project is already current', async () => {
    const s = await boot()
    await connect(s)
    s.useComposer.getState().setPendingShare({ kind: 'text', text: 'hello' })
    s.render()
    expect(s.draftOf(A)).toBe('hello')
  })

  it('holds a share that arrives on a connection that died while the phone slept', async () => {
    vi.useFakeTimers()
    try {
      const s = await boot()
      s.link.connect(s.c as any, 'phone')
      await vi.advanceTimersByTimeAsync(40)
      s.render()
      await vi.advanceTimersByTimeAsync(40)
      // The socket is dead, but nothing has noticed yet; the app coming back checks it just before the share arrives.
      pc.silent = true
      pc.project = B
      void s.link.check()
      h.pending = { kind: 'text', text: 'late' }
      h.shared?.()
      await vi.advanceTimersByTimeAsync(0)
      expect(s.link.connected).toBe(true)
      expect(s.render()).toMatch(/^Checking which project is open/)
      expect(s.draftOf(A)).toBe('')
      pc.silent = false
      await vi.advanceTimersByTimeAsync(10_100)
      s.render()
      expect([s.draftOf(A), s.draftOf(B)]).toEqual(['', 'late'])
    } finally {
      vi.useRealTimers()
    }
  })

  it('uses a share at once after the check when the connection is fine', async () => {
    const s = await boot()
    await connect(s)
    h.pending = { kind: 'text', text: 'quick' }
    s.render()
    await vi.waitFor(() => {
      s.render()
      expect(s.draftOf(A)).toBe('quick')
    })
  })
})

describe('19 and 21: a share that could not be read says so', () => {
  it('shows the sentence and keeps a share that is still waiting', async () => {
    const s = await boot()
    s.useComposer.getState().setPendingShare({ kind: 'text', text: 'keep me' })
    h.pending = { kind: 'error', text: 'The shared text file is empty.' }
    s.render()
    await vi.waitFor(() => expect(h.toasts).toEqual(['The shared text file is empty.']))
    expect(s.useComposer.getState().pendingShare).toEqual({ kind: 'text', text: 'keep me' })
  })

  it('refuses a PDF the phone cannot open as unreadable, not as empty, and takes the others', async () => {
    const { parseShared } = await import('../src/lib/share')
    const s = await boot()
    await connect(s)
    const { addSharedFiles } = await import('../src/stores/pdf')
    const item = parseShared({ kind: 'pdfs', files: [pdf('gone', { size: 0, unreadable: true }), pdf('ok'), pdf('empty', { size: 0 })] })
    if (item?.kind !== 'pdfs') throw new Error('not PDFs')
    const problems = addSharedFiles(item.files)
    expect(s.usePdf.getState().chips.map((c) => c.name)).toEqual(['ok.pdf'])
    expect(h.released).toEqual(['gone', 'empty'])
    expect(problems).toEqual(['gone.pdf could not be read from this phone. Share it again.', 'empty.pdf is empty.'])
    // Its upload ends here, not in the next test.
    await vi.waitFor(() => expect(s.usePdf.getState().chips[0].state).toBe('ready'))
  })
})

describe('31: a computer too old for PDFs', () => {
  const OLD = 'RulZ Coding Agent on your computer is too old to take PDFs from this phone. Update it there.'
  it('says it once when shared PDFs are used before the computer was asked, and lets go of the files', async () => {
    const s = await boot()
    pc.pdfs = false
    await connect(s)
    s.useComposer.getState().setPendingShare({ kind: 'pdfs', files: [pdf('s1'), pdf('s2'), pdf('s3')] as any })
    s.render()
    expect(s.usePdf.getState().chips.length).toBe(3)
    await vi.waitFor(() => expect(h.toasts).toEqual([OLD]))
    // Time for a second one, if there were one.
    await wait()
    expect(h.toasts).toEqual([OLD])
    expect(s.usePdf.getState()).toMatchObject({ older: true, chips: [] })
    expect(h.released.sort()).toEqual(['s1', 's2', 's3'])
  })

  it('is asked again after a reconnect: its app may have been updated', async () => {
    const s = await boot()
    pc.pdfs = false
    await connect(s)
    s.usePdf.getState().markOlder()
    s.link.disconnect()
    expect(s.usePdf.getState().older).toBe(false)
  })

  it('says it when the computer was found too old while the file picker was open', async () => {
    const s = await boot()
    await connect(s)
    s.usePdf.getState().markOlder()
    s.usePdf.getState().add([])
    expect(h.toasts).toEqual([])
    s.usePdf.getState().add([{ name: 'a.pdf', size: 5, slice: async () => new TextEncoder().encode('%PDF-') }])
    expect(h.toasts).toEqual([OLD])
    expect(s.usePdf.getState().chips).toEqual([])
  })
})

beforeEach(() => vi.useRealTimers())
