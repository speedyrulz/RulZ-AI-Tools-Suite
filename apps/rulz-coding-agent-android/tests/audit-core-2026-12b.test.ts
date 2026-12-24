import { afterEach, describe, expect, it, vi } from 'vitest'
import { REMOTE_PROTOCOL } from '../src/shared/defaults'
import * as computersLib from '../src/lib/computers'
import type { Computer } from '../src/lib/computers'
import { RemoteLink } from '../src/lib/remote'
import { Watcher } from '../src/lib/watchers'

// The second audit of the app's core (December 2026): the connection, the saved computers, the settings and the
// phone's own events. Runs the real App start code, stores and connection; only Capacitor, React's hooks and the
// computer at the other end of the socket are stand-ins.

const phone = vi.hoisted(() => ({
  listeners: {} as Record<string, ((e: unknown) => void)[]>,
  active: true,
  /** App.getState waits for this, when set. */
  stateGate: null as Promise<void> | null,
  notes: [] as { title: string }[],
  bars: [] as string[],
  prefs: {} as Record<string, string>,
  toasts: [] as string[],
  media: { matches: false, listeners: [] as (() => void)[] }
}))

vi.stubGlobal('window', { matchMedia: () => ({ get matches() { return phone.media.matches }, addEventListener: (_: string, f: () => void) => phone.media.listeners.push(f) }), addEventListener() {} })
vi.stubGlobal('document', { documentElement: { classList: { toggle() {} } }, activeElement: null, addEventListener() {}, querySelector: () => null })
vi.mock('react', async (original) => {
  const react = await original<Record<string, unknown>>()
  const hooks = { ...react, useEffect: (f: () => void) => void f(), useState: (v: unknown) => [v, () => undefined] }
  return { ...hooks, default: hooks }
})
vi.mock('zustand', async () => {
  const { createStore } = await import('zustand/vanilla')
  return {
    create: (init: never) => {
      const store = createStore(init) as { getState: () => unknown }
      return Object.assign((select?: (s: unknown) => unknown) => (select ? select(store.getState()) : store.getState()), store)
    }
  }
})
vi.mock('sonner', () => ({ Toaster: () => null, toast: { error: (m: string) => phone.toasts.push(m), success() {} } }))
vi.mock('@capacitor/app', () => ({
  App: {
    addListener: async (name: string, f: (e: unknown) => void) => {
      ;(phone.listeners[name] ??= []).push(f)
      return { remove() {} }
    },
    getLaunchUrl: async () => undefined,
    getState: async () => {
      const isActive = phone.active
      await phone.stateGate
      return { isActive }
    },
    minimizeApp() {}
  }
}))
vi.mock('@capacitor/browser', () => ({ Browser: {} }))
vi.mock('@capacitor/preferences', () => ({
  Preferences: {
    get: async ({ key }: { key: string }) => ({ value: phone.prefs[key] ?? null }),
    set: async ({ key, value }: { key: string; value: string }) => void (phone.prefs[key] = value)
  }
}))
vi.mock('@capacitor/core', () => ({
  Capacitor: { isNativePlatform: () => true },
  SystemBarsStyle: { Dark: 'DARK', Light: 'LIGHT', Default: 'DEFAULT' },
  SystemBars: { setStyle: async ({ style }: { style: string }) => void phone.bars.push(style) },
  registerPlugin: () => ({
    addListener: async () => ({ remove() {} }),
    start: async () => undefined,
    stop: async () => undefined,
    update: async () => ({}),
    setBusy: async () => undefined,
    cancel: async () => undefined,
    notify: async (n: { title: string }) => void phone.notes.push(n),
    notificationStatus: async () => ({ allowed: true }),
    batteryStatus: async () => ({ unrestricted: true })
  })
}))
vi.mock('@capacitor/local-notifications', () => ({ LocalNotifications: { checkPermissions: async () => ({ display: 'granted' }), requestPermissions: async () => ({ display: 'granted' }) } }))
vi.mock('../src/components/ApprovalSheet', () => ({ ApprovalSheet: 0 }))
vi.mock('../src/components/LinkStatus', () => ({ LinkBanner: 0 }))
// No test asks GitHub.
vi.mock('../src/stores/update', () => ({ useUpdate: { getState: () => ({ load: async () => undefined, check: async () => undefined }) } }))
vi.mock('../src/components/ShareHost', () => ({ ShareHost: 0 }))
vi.mock('../src/components/ui', () => ({ Button: 0, Sheet: 0 }))
vi.mock('../src/pages/Computers', () => ({ Computers: 0, Connecting: 0 }))
vi.mock('../src/pages/Projects', () => ({ Projects: 0 }))
vi.mock('../src/pages/Settings', () => ({ Settings: 0 }))
vi.mock('../src/pages/Workspace', () => ({ Workspace: 0 }))

// ---------- The computer at the other end ----------

const project = { path: 'C:\\p', name: 'P', lastOpened: 0 }
let settings: Record<string, unknown> = {}
/** Channels that get no answer. */
const silent = new Set<string>()

class Socket {
  static all: Socket[] = []
  readyState = 1
  sent: { t: string; id?: string; channel?: string; device?: string; args?: unknown[] }[] = []
  onopen: ((e: unknown) => void) | null = null
  onmessage: ((e: { data: string }) => void) | null = null
  onclose: ((e: unknown) => void) | null = null
  onerror: ((e: unknown) => void) | null = null
  constructor(readonly url: string) {
    Socket.all.push(this)
    setTimeout(() => this.onopen?.({}), 0)
  }
  close(): void {
    this.onclose?.({})
  }
  reply(m: object): void {
    this.onmessage?.({ data: JSON.stringify(m) })
  }
  event(channel: string, payload: unknown): void {
    this.reply({ t: 'event', channel, payload })
  }
  send(data: string): void {
    const m = JSON.parse(data) as Socket['sent'][number]
    this.sent.push(m)
    if (m.t === 'hello') return this.reply({ t: 'welcome', protocol: REMOTE_PROTOCOL, version: '0.31.0', name: 'pc' })
    if (silent.has(m.channel!)) return
    let value: unknown = null
    if (m.channel === 'settings:get') value = settings
    if (m.channel === 'server:status') value = { status: 'connected', url: '', models: [] }
    if (m.channel === 'app:info') value = {}
    if (m.channel === 'projects:current') value = { project, timeline: [], tasks: [], running: false, prompt: null, runCommand: null, memory: '', context: null }
    queueMicrotask(() => this.reply({ t: 'result', id: m.id, ok: true, value }))
  }
}
vi.stubGlobal('WebSocket', Socket)
const socketTo = (host: string): Socket => Socket.all.filter((s) => s.url.includes(host)).at(-1)!

const wait = (ms = 60): Promise<void> => new Promise((r) => setTimeout(r, ms))
const pc = (id: string, host: string, slot: number, extra: Partial<Computer> = {}): Computer => ({ id, name: `pc-${id}`, host, port: 7420, token: `t-${id}`, slot, ...extra })
const A = '100.0.0.1'
const B = '100.0.0.2'

async function boot(computers = [pc('a', A, 0), pc('b', B, 1)]) {
  vi.resetModules()
  Socket.all = []
  silent.clear()
  Object.assign(phone, { listeners: {}, active: true, stateGate: null, notes: [], bars: [], toasts: [] })
  phone.media.matches = false
  phone.media.listeners = []
  phone.prefs = { computers: JSON.stringify(computers), currentComputer: '"a"', deviceName: '"Pixel"', alertsAsked: 'true' }
  settings = { model: 'A', modelSampling: { m: { temperature: 0.1 } } }
  const { App } = await import('../src/App')
  App()
  await wait()
  return {
    app: (await import('../src/stores/app')).useApp,
    link: (await import('../src/stores/link')).useLink
  }
}

afterEach(() => vi.useRealTimers())

// ---------- 1: the heartbeat ----------

describe('checking that the connection still works', () => {
  /** A connection to a computer whose answers the test gives. */
  function connected() {
    const sockets: { sent: { id: string; channel?: string }[]; closed: boolean; reply: (m: object) => void; onopen?: () => void; onmessage?: (e: { data: string }) => void }[] = []
    const l = new RemoteLink((() => {
      const s: (typeof sockets)[number] = { sent: [], closed: false, reply: (m) => s.onmessage?.({ data: JSON.stringify(m) }) }
      sockets.push(s)
      return Object.assign(s, { readyState: 1, send: (d: string) => s.sent.push(JSON.parse(d)), close: () => (s.closed = true) })
    }) as never)
    l.connect(pc('a', A, 0), 'Pixel')
    sockets[0].onopen!()
    sockets[0].reply({ t: 'welcome', protocol: REMOTE_PROTOCOL, version: '1', name: 'pc' })
    return { l, sockets, checks: () => sockets[0].sent.filter((m) => m.channel === 'app:info').length }
  }

  it.each([0.3, 0.4, 0.5])('a 10 MB PDF gets through at %s Mbit/s', async (mbit) => {
    vi.useFakeTimers()
    let free = Date.now()
    let socket: { onopen?: () => void; onmessage?: (e: { data: string }) => void } = {}
    const l = new RemoteLink((() => {
      socket = Object.assign({
        readyState: 1,
        close() {},
        // The computer answers each message once all of it, and all before it, came through.
        send(d: string) {
          const m = JSON.parse(d) as { t: string; id: string }
          if (m.t !== 'invoke') return
          free = Math.max(free, Date.now()) + (d.length * 8000) / (mbit * 1e6)
          const s = socket
          setTimeout(() => s.onmessage?.({ data: JSON.stringify({ t: 'result', id: m.id, ok: true, value: null }) }), free - Date.now())
        }
      })
      return socket
    }) as never)
    l.connect(pc('a', A, 0), 'Pixel')
    socket.onopen!()
    socket.onmessage!({ data: JSON.stringify({ t: 'welcome', protocol: REMOTE_PROTOCOL, version: '1', name: 'pc' }) })
    let done = 0
    let failed = ''
    void (async () => {
      try {
        for (let i = 0; i < 20; i++) {
          await l.invoke('pdf:uploadChunk' as never, ...(['u', i, 'A'.repeat(699052)] as never))
          done++
        }
      } catch (e) {
        failed = String(e)
      }
    })()
    await vi.advanceTimersByTimeAsync(600_000)
    l.disconnect()
    expect({ done, failed }).toEqual({ done: 20, failed: '' })
  })

  it('still drops a dead connection after 10 seconds when nothing big is on its way', async () => {
    vi.useFakeTimers()
    const { l, sockets } = connected()
    void l.invoke('projects:recent').catch(() => undefined)
    void l.check()
    await vi.advanceTimersByTimeAsync(9_900)
    expect(sockets).toHaveLength(1)
    await vi.advanceTimersByTimeAsync(200)
    expect(sockets[0].closed).toBe(true)
    expect(sockets).toHaveLength(2)
    l.disconnect()
  })

  it('keeps a connection on which something arrived during the check', async () => {
    vi.useFakeTimers()
    const { l, sockets } = connected()
    void l.check()
    await vi.advanceTimersByTimeAsync(5_000)
    sockets[0].reply({ t: 'event', channel: 'model:activity', payload: 'working' })
    await vi.advanceTimersByTimeAsync(10_000)
    expect(sockets).toHaveLength(1)
    // Nothing more comes: the next check drops it.
    void l.check()
    await vi.advanceTimersByTimeAsync(10_100)
    expect(sockets).toHaveLength(2)
    l.disconnect()
  })

  it('gives a big upload up when nothing at all arrives for a minute, with one check at a time', async () => {
    vi.useFakeTimers()
    const { l, sockets, checks } = connected()
    let failed = ''
    l.invoke('pdf:uploadChunk' as never, ...(['u', 0, 'A'.repeat(200_000)] as never)).catch((e: Error) => (failed = e.message))
    void l.check()
    // The 40 s heartbeat passes meanwhile.
    await vi.advanceTimersByTimeAsync(59_000)
    expect(checks()).toBe(1)
    let told = false
    void l.check().then(() => (told = true))
    await vi.advanceTimersByTimeAsync(0)
    expect(told).toBe(false)
    expect(sockets).toHaveLength(1)
    await vi.advanceTimersByTimeAsync(1_100)
    expect(sockets).toHaveLength(2)
    expect(failed).toBe('The connection was closed.')
    // Who asked meanwhile waited for the same check.
    expect(told).toBe(true)
    l.disconnect()
  })
})

// ---------- 2 + 37, 5: the computer's settings and what its model does ----------

describe('settings changed on the computer', () => {
  const changed = { model: 'B', modelSampling: { m: { temperature: 0.9 } } }

  it('reach the phone when the app comes back to the front', async () => {
    const { app } = await boot()
    expect(app.getState().settings?.model).toBe('A')
    settings = changed
    phone.listeners.resume.forEach((f) => f({}))
    await wait()
    expect(app.getState().settings).toEqual(changed)
  })

  it('reach the phone when the project changes there', async () => {
    const { app } = await boot()
    settings = changed
    socketTo(A).event('project:changed', null)
    await wait()
    expect(app.getState().settings).toEqual(changed)
  })

  it('stay quiet and keep the last known ones when the request fails', async () => {
    const { app } = await boot()
    silent.add('settings:get')
    const reading = app.getState().refreshSettings()
    const { id } = socketTo(A).sent.findLast((m) => m.channel === 'settings:get')!
    socketTo(A).reply({ t: 'result', id, ok: false, error: 'No' })
    await reading
    expect(app.getState().settings?.model).toBe('A')
    expect(phone.toasts).toEqual([])
  })

  it('are not taken from the computer that just left the screen', async () => {
    const { app, link } = await boot()
    silent.add('settings:get')
    const reading = app.getState().refreshSettings()
    const s = socketTo(A)
    const { id } = s.sent.findLast((m) => m.channel === 'settings:get')!
    // The answer and the switch in the same moment.
    s.reply({ t: 'result', id, ok: true, value: changed })
    link.getState().select('b')
    await reading
    expect(app.getState().settings?.model).toBe('A')
  })
})

describe('the model loading', () => {
  it('is forgotten when another computer is chosen', async () => {
    const { app, link } = await boot()
    socketTo(A).event('model:activity', 'loading')
    expect(app.getState().activity).toBe('loading')
    link.getState().select('b')
    await wait()
    expect(link.getState().state.kind).toBe('connected')
    expect(app.getState().activity).toBe('idle')
  })

  it('is forgotten when the connection drops, and a new one arriving right after connecting counts', async () => {
    const { app } = await boot()
    socketTo(A).event('model:activity', 'loading')
    socketTo(A).close()
    expect(app.getState().activity).toBe('idle')
    await wait(1100)
    socketTo(A).event('model:activity', 'loading')
    await wait()
    expect(app.getState().activity).toBe('loading')
  })
})

// ---------- 6, 7: saved computers ----------

describe('the name of a computer typed in without one', () => {
  const name = (typed: string, host: string, saved: Computer[] = []): string => computersLib.typedName(typed, { host, port: 7420 }, saved, null)

  it('is the whole IP address, or the first part of a name', () => {
    expect(name('', '100.88.114.32')).toBe('100.88.114.32')
    expect(name('', 'fd7a:115c::1')).toBe('fd7a:115c::1')
    expect(name('', 'my-pc.tail1.ts.net')).toBe('my-pc')
    expect(name(' Office ', '100.88.114.32')).toBe('Office')
  })

  it('stays the one it is already saved under', () => {
    expect(name('', A, [pc('a', A, 0, { name: 'Office' })])).toBe('Office')
    expect(name('New', A, [pc('a', A, 0, { name: 'Office' })])).toBe('New')
  })
})

describe('pairing a saved computer again', () => {
  const qr = { name: 'pc', host: A, dns: 'pc.tail1.ts.net', port: 7420, token: 'new' }

  it('finds the one typed in by its Tailscale name when its QR code is scanned, and the other way round', async () => {
    const { link } = await boot([pc('a', 'PC.tail1.ts.net', 3)])
    await link.getState().add(qr)
    expect(link.getState().computers).toEqual([{ ...qr, id: 'a', slot: 3 }])
    await link.getState().add({ name: 'pc', host: 'pc.tail1.ts.net', port: 7420, token: 'new' })
    expect(link.getState().computers.map((c) => c.id)).toEqual(['a'])
  })

  it('removes the second entry an earlier version saved, and keeps the one with the same address', async () => {
    const { link } = await boot([pc('a', 'pc.tail1.ts.net', 0), pc('b', A, 1), pc('c', '100.0.0.3', 2)])
    await link.getState().add(qr)
    expect(link.getState().computers.map((c) => c.id)).toEqual(['c', 'b'])
    expect(link.getState().currentId).toBe('b')
  })

  it('never mixes up different computers', () => {
    const same = computersLib.sameComputer
    expect(same({ host: A, port: 7420 }, { host: B, port: 7420 })).toBe(false)
    expect(same({ host: A, port: 7420 }, { host: A, port: 7421 })).toBe(false)
    expect(same({ host: 'pc.a.ts.net', port: 7420 }, { host: B, dns: 'pc.b.ts.net', port: 7420 })).toBe(false)
    expect(same({ host: 'pc.a.ts.net', port: 7420 }, { host: B, dns: 'pc.a.ts.net.', port: 7420 })).toBe(true)
  })
})

// ---------- 8: the phone's name ----------

it('a new name for the phone reaches every computer with its next connection, without reconnecting for it', async () => {
  const { link } = await boot()
  const before = Socket.all.length
  await link.getState().setDevice('New name')
  await wait()
  expect(Socket.all).toHaveLength(before)
  for (const host of [A, B]) socketTo(host).close()
  await wait(1200)
  expect(Socket.all).toHaveLength(before + 2)
  for (const host of [A, B]) expect(socketTo(host).sent[0]).toMatchObject({ t: 'hello', device: 'New name' })
})

// ---------- 11, the watcher's half ----------

it('a watched computer does not show after a reconnect what it was doing before', async () => {
  const running = { project, timeline: [], tasks: [{ id: 'T', title: 'T', startedAt: 0, outcome: 'running', steps: [], files: [] }], running: true, prompt: null, runCommand: null, memory: '', context: null }
  let socket!: Socket
  const l = new RemoteLink((url) => (socket = new Socket(url)) as never)
  const w = new Watcher(pc('b', B, 1), 'Pixel', { changed: () => undefined, observed: () => true, denied: () => undefined }, () => l)
  silent.add('projects:current')
  const answer = async (): Promise<void> => {
    await wait(10)
    socket.reply({ t: 'result', id: socket.sent.findLast((m) => m.channel === 'projects:current')!.id, ok: true, value: running })
    await wait(10)
  }
  w.start()
  await answer()
  socket.event('agent:event', { type: 'status', projectPath: project.path, status: { phase: 'waiting', text: 'Waiting for you' } })
  expect(w.summary.doing).toBe('Waiting for you')
  // A full state on the same connection (notes saved, say) keeps it.
  socket.event('project:changed', running)
  expect(w.summary.doing).toBe('Waiting for you')
  socket.close()
  await wait(1100)
  await answer()
  expect(w.summary).toMatchObject({ ready: true, running: true, doing: '' })
  // A status of the new connection that comes before the full state is kept.
  socket.close()
  await wait(1100)
  socket.event('agent:event', { type: 'status', projectPath: project.path, status: { phase: 'command', text: 'Running npm test' } })
  await answer()
  expect(w.summary).toMatchObject({ ready: true, running: true, doing: 'Running npm test' })
  w.stop()
  silent.clear()
})

// ---------- 17: leaving the app while it starts ----------

describe('leaving the app before it listens for that', () => {
  const ask = (): void => socketTo(A).event('agent:event', { type: 'prompt', projectPath: project.path, prompt: { id: 'q', kind: 'question', question: 'Which?' } })

  it('still gives notifications', async () => {
    const starting = boot()
    phone.active = false
    await starting
    ask()
    await wait()
    expect(phone.notes).toHaveLength(1)
  })

  it('gives none while the app is open', async () => {
    await boot()
    ask()
    await wait()
    expect(phone.notes).toHaveLength(0)
  })

  it('does not count an old answer over a newer event', async () => {
    const starting = boot()
    phone.active = false
    let release = (): void => undefined
    phone.stateGate = new Promise<void>((r) => (release = r))
    await starting
    phone.listeners.appStateChange.forEach((f) => f({ isActive: true }))
    release()
    await wait()
    ask()
    await wait()
    expect(phone.notes).toHaveLength(0)
  })
})

// ---------- 18: the status bar's icons ----------

describe('the status bar icons', () => {
  const agent = (version: number): object => ({ userAgent: `Mozilla/5.0 (Linux; Android 16; Pixel 9; wv) Version/4.0 Chrome/${version}.0.0.0 Mobile` })
  const realNavigator = globalThis.navigator
  afterEach(() => vi.stubGlobal('navigator', realNavigator))

  it('follow the look chosen in the app, and the phone with "Same as phone"', async () => {
    vi.stubGlobal('navigator', agent(141))
    const { app } = await boot()
    expect(phone.bars.at(-1)).toBe('LIGHT')
    await app.getState().setTheme('dark')
    expect(phone.bars.at(-1)).toBe('DARK')
    await app.getState().setTheme('system')
    phone.media.matches = true
    phone.media.listeners.forEach((f) => f())
    expect(phone.bars.at(-1)).toBe('DARK')
    // The repeat a moment later, so that it doesn't run into the next test.
    await wait(600)
    expect(phone.bars.at(-1)).toBe('DARK')
  })

  it('follow the phone on an older WebView, also when the phone changes over', async () => {
    vi.stubGlobal('navigator', agent(139))
    const { app } = await boot()
    await app.getState().setTheme('dark')
    expect(phone.bars.at(-1)).toBe('DEFAULT')
    phone.bars = []
    phone.media.listeners.forEach((f) => f())
    await wait(600)
    // Again a moment later: Android puts the old colour back while it changes over.
    expect(phone.bars).toEqual(['DEFAULT', 'DEFAULT'])
  })
})

// ---------- Unsent drafts and the app ----------

describe('unsent drafts', () => {
  it('load when the app starts, and are saved as soon as it leaves the front', async () => {
    await boot()
    const { useComposer, draftOf } = await import('../src/stores/composer')
    useComposer.getState().setDraft('C:\\p', 'typed just before leaving')
    expect(phone.prefs.composerDrafts ?? '').not.toContain('typed just before')
    phone.listeners.appStateChange.forEach((f) => f({ isActive: false }))
    await wait(0)
    expect(phone.prefs.composerDrafts).toContain('typed just before')

    const saved = phone.prefs.composerDrafts
    vi.resetModules()
    Object.assign(phone, { listeners: {} })
    phone.prefs = { computers: phone.prefs.computers, currentComputer: '"a"', deviceName: '"Pixel"', alertsAsked: 'true', composerDrafts: saved }
    const { App } = await import('../src/App')
    App()
    await wait()
    expect((await import('../src/stores/composer')).draftOf('C:\\p')).toBe('typed just before leaving')
    expect(draftOf('C:\\p')).toBe('typed just before leaving')
  })
})
