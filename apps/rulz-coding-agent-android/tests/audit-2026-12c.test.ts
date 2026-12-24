// Fixes from the December 2026 audit (0.24.6): damaged storage, a version mismatch, answers lost on the way, replies
// that can't be drawn as Markdown, links the phone can't open, and starting Gradle.
import { spawnSync } from 'node:child_process'
import { chmodSync, copyFileSync, mkdirSync, mkdtempSync, rmSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { REMOTE_PROTOCOL } from '../src/shared/defaults'

const prefs = new Map<string, string>()
const sockets: string[] = []
beforeEach(() => {
  vi.resetModules()
  prefs.clear()
  sockets.length = 0
  vi.stubGlobal('window', { matchMedia: () => ({ matches: false, addEventListener() {} }) })
  vi.stubGlobal('localStorage', { getItem: (k: string) => prefs.get(k) ?? null, setItem: (k: string, v: string) => void prefs.set(k, v) })
  vi.stubGlobal(
    'WebSocket',
    class {
      constructor(url: string) {
        sockets.push(url)
      }
      close(): void {}
      send(): void {}
    }
  )
})
afterEach(() => {
  vi.useRealTimers()
  vi.unstubAllGlobals()
})

describe('damaged saved computers', () => {
  const start = async (computers: string, current: string) => {
    prefs.set('computers', computers)
    prefs.set('currentComputer', current)
    const { useLink } = await import('../src/stores/link')
    await useLink.getState().load()
    return useLink.getState()
  }
  const good = { id: 'a', name: 'PC', host: '100.64.0.1', port: 7420, token: 't', slot: 0 }

  it.each(['null', '{}', '[null]', '"x"', '[{"id":"a","name":"n","slot":0}]', '[{bad'])('%s: the app starts with an empty list', async (computers) => {
    const s = await start(computers, '"a"')
    expect(s).toMatchObject({ loaded: true, computers: [], currentId: null })
    // Nothing is written over what could not be read.
    expect(prefs.get('computers')).toBe(computers)
  })
  it('a chosen computer that is not in the list is not waited for', async () => {
    expect(await start(JSON.stringify([good]), '"gone"')).toMatchObject({ loaded: true, currentId: null, computers: [good] })
  })
  it('the usable entries stay, and the chosen one connects', async () => {
    expect(await start(JSON.stringify([null, good]), '"a"')).toMatchObject({ currentId: 'a', computers: [good] })
    expect(sockets).toEqual(['ws://100.64.0.1:7420/rulz'])
  })
})

const computer = { id: 'A', name: 'pc', host: 'h', port: 1, token: 't' }

describe('a version mismatch', () => {
  it('never retries by itself, but does when the owner comes back or taps Try again', async () => {
    vi.useFakeTimers()
    const { RemoteLink } = await import('../src/lib/remote')
    const socks: any[] = []
    const l = new RemoteLink(() => (socks.push({ close() {}, send() {} }), socks.at(-1)))
    const welcome = (protocol: number): void => {
      socks.at(-1).onopen({})
      socks.at(-1).onmessage({ data: JSON.stringify({ t: 'welcome', protocol, name: 'pc', version: '1' }) })
    }
    l.connect(computer, 'phone')
    welcome(REMOTE_PROTOCOL - 1)
    await vi.advanceTimersByTimeAsync(3_600_000)
    expect(l.state.kind).toBe('outdated')
    expect(socks).toHaveLength(1)
    await l.check()
    expect(socks).toHaveLength(2)
    welcome(REMOTE_PROTOCOL - 1)
    l.retryNow()
    welcome(REMOTE_PROTOCOL)
    expect(l.state.kind).toBe('connected')
    l.disconnect()
  })
  it('offers Try again only when the computer is the older one', async () => {
    const { linkProblem } = await import('../src/components/LinkStatus')
    expect(linkProblem({ kind: 'outdated', theirs: 0, ours: 1 }, 'pc')?.retry).toBe(true)
    expect(linkProblem({ kind: 'outdated', theirs: 2, ours: 1 }, 'pc')?.retry).toBe(false)
  })
})

describe('an answer whose confirmation is lost', () => {
  const run = async (how: 'arrived' | 'lost' | 'refused') => {
    const { RemoteLink } = await import('../src/lib/remote')
    const { Watcher } = await import('../src/lib/watchers')
    const { Notifier } = await import('../src/lib/notifier')
    vi.useFakeTimers()
    const n = new Notifier()
    const acts: string[] = []
    let prompt: any = { id: 'P', kind: 'approval', action: 'Run tests', why: '', detail: 'npm test' }
    const state = () => ({ project: { path: 'C:/x', name: 'x' }, tasks: [{ id: 't', title: 't', outcome: 'running', steps: [], files: [] }], timeline: [], running: true, prompt })
    const make = (): any => {
      const s: any = {
        close() {},
        send(d: string) {
          const m = JSON.parse(d)
          const reply = (r: object): void => void setTimeout(() => s.onmessage?.({ data: JSON.stringify(r) }))
          if (m.t === 'hello') return reply({ t: 'welcome', protocol: REMOTE_PROTOCOL, name: 'pc', version: '1' })
          if (m.channel === 'projects:current') return reply({ t: 'result', id: m.id, ok: true, value: state() })
          if (m.channel !== 'task:answer') return
          if (how === 'refused') return reply({ t: 'result', id: m.id, ok: false, error: 'No.' })
          if (how === 'arrived') prompt = null
          setTimeout(() => s.onclose({}))
        }
      }
      setTimeout(() => s.onopen({}))
      return s
    }
    const ctx: any = { prefs: { finished: true, waiting: true, background: true }, slot: 0, buttons: true, quiet: false }
    const hooks: any = { changed() {}, denied() {}, observed: (_w: unknown, o: any) => acts.push(...n.observe('A', o, ctx).map((a) => a.kind)) }
    const w = new Watcher(computer, 'phone', hooks, () => new RemoteLink(make))
    w.start()
    await vi.advanceTimersByTimeAsync(100)
    expect(acts).toEqual(['show'])
    acts.length = 0
    n.pressStart('A', 'tok', 'P')
    const answer = w.answer('P', { kind: 'approval', decision: 'allow' })
    await vi.advanceTimersByTimeAsync(5)
    const result = await answer
    n.pressEnd('A', 'tok', result.status !== 'unknown')
    await vi.advanceTimersByTimeAsync(5000)
    w.stop()
    return { result, acts }
  }

  it('is not called a failure, and the notice goes once the computer says the question is answered', async () => {
    expect(await run('arrived')).toEqual({ result: { status: 'unknown', dropped: true }, acts: ['cancel'] })
  })
  it('is asked again when it never arrived', async () => {
    expect(await run('lost')).toEqual({ result: { status: 'unknown', dropped: true }, acts: ['show'] })
  })
  it('one the computer refused is still a failure', async () => {
    expect((await run('refused')).result).toEqual({ status: 'failed', message: 'No.' })
  })
  it('the workspace tells the two apart as well', async () => {
    const { link, UnconfirmedError } = await import('../src/lib/remote')
    const { useWorkspace } = await import('../src/stores/workspace')
    const seen: boolean[] = []
    for (const e of [new UnconfirmedError('Lost the connection to pc.'), new Error('No.')]) {
      ;(link as any).invoke = () => Promise.reject(e)
      useWorkspace.setState({ project: { path: 'p', name: 'p' } as any, prompt: { id: 'P', kind: 'question', question: '?' } as any })
      expect(await useWorkspace.getState().answer('P', { kind: 'question', text: 'x' }, (_m, unconfirmed) => seen.push(unconfirmed))).toBe(false)
      // The question is back, to answer again if it is still open.
      expect(useWorkspace.getState().prompt?.id).toBe('P')
    }
    expect(seen).toEqual([true, false])
  })
})

describe('a reply that cannot be drawn as Markdown', () => {
  it('shows as plain text, also while more of it comes, and another text is tried again', async () => {
    const { PlainOnError } = await import('../src/components/Markdown')
    const { renderToString } = await import('react-dom/server')
    const { Markdown } = await import('../src/components/Markdown')
    const { default: ReactMarkdown } = await import('react-markdown')
    const { createElement } = await import('react')
    // What it is for: this nesting really does overflow. It is caught before drawing (nesting.test.ts); this is the net below.
    const deep = `${'1. '.repeat(1500)}a`
    expect(() => renderToString(createElement(ReactMarkdown, { children: deep }))).toThrow()
    expect(renderToString(createElement(Markdown, { text: deep }))).toContain(deep)

    const step = (text: string, s: any) => ({ ...s, ...PlainOnError.getDerivedStateFromProps({ text } as any, s) })
    let s: any = step('1. 1.', { broken: false, failed: null })
    expect(s.broken).toBe(false)
    s = step('1. 1.', { ...s, ...PlainOnError.getDerivedStateFromError() })
    expect(s).toEqual({ broken: true, failed: '1. 1.' })
    expect(step('1. 1. 1.', s).broken).toBe(true)
    expect(step('hello', s)).toEqual({ broken: false, failed: null })
  })
})

describe('a link the phone cannot open', () => {
  it('says so', async () => {
    const error = vi.fn()
    vi.doMock('sonner', () => ({ toast: { error } }))
    vi.doMock('../src/lib/native', () => ({ openInBrowser: () => Promise.reject(new Error('Unable to display URL')) }))
    const { openLink } = await import('../src/lib/openLink')
    openLink('https://example.com')
    await new Promise((r) => setTimeout(r))
    expect(error).toHaveBeenCalledOnce()
    vi.doUnmock('sonner')
    vi.doUnmock('../src/lib/native')
  })
})

describe.skipIf(process.platform === 'win32')('npm run android:apk on Linux and macOS', () => {
  it('starts Gradle also when gradlew has lost its executable bit', () => {
    const dir = mkdtempSync(join(tmpdir(), 'rulz-gradle-'))
    try {
      for (const d of ['scripts', 'android']) mkdirSync(join(dir, d))
      copyFileSync(join(import.meta.dirname, '..', 'scripts', 'gradle.mjs'), join(dir, 'scripts', 'gradle.mjs'))
      writeFileSync(join(dir, 'android', 'gradlew'), 'echo "ran $1"\n')
      chmodSync(join(dir, 'android', 'gradlew'), 0o644)
      const r = spawnSync(process.execPath, [join(dir, 'scripts', 'gradle.mjs'), 'tasks'], { env: { ...process.env, ANDROID_HOME: dir }, encoding: 'utf8' })
      expect([r.status, r.stdout]).toEqual([0, 'ran tasks\n'])
    } finally {
      rmSync(dir, { recursive: true, force: true })
    }
  })
})
