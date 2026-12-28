// The second speed audit (0.34.2): each fix keeps what the app did before.
import { createServer } from 'node:net'
import { existsSync, mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs'
import { promises as fs } from 'node:fs'
import type { AddressInfo } from 'node:net'
import { tmpdir } from 'node:os'
import { join, resolve } from 'node:path'
import { afterAll, afterEach, describe, expect, it, vi } from 'vitest'
import { WebSocket } from 'ws'
import { ProjectSession } from '../src/main/agent/session'
import { savedChecksNote } from '../src/main/agent/prompt'
import type { ToolInfo } from '../src/main/mcp/toolServers'
import { GitSnapshots, gitInstalled } from '../src/main/project/snapshots'
import { emptyProject } from '../src/main/project/store'
import { REMOTE_PATH, RemoteServer, type RemoteHost } from '../src/main/remote/server'
import { findServer } from '../src/main/rulz/client'
import { ModelPoll } from '../src/main/rulz/modelPoll'
import { hiddenAtFirst, thoughtPieces } from '../src/renderer/src/lib/conversation'
import { DEFAULT_SETTINGS, REMOTE_PROTOCOL } from '../src/shared/defaults'
import type { EventChannel } from '../src/shared/ipc'
import { startMockRulz } from './helpers/mockRulz'

const base = mkdtempSync(join(tmpdir(), 'rulz-speed2-'))
afterAll(() => rmSync(base, { recursive: true, force: true }))

describe('a long conversation', () => {
  it('opens at its newest messages, a short one whole', () => {
    expect([0, 1, 60, 61, 600].map(hiddenAtFirst)).toEqual([0, 0, 0, 1, 540])
  })

  it('shows thoughts in pieces that lose nothing and never change as more come in', () => {
    let seed = 7
    const rnd = (n: number): number => (seed = (seed * 48271) % 2147483647) % n
    for (let round = 0; round < 40; round++) {
      let text = 'Start'
      while (text.length < 14_000) text += rnd(4) ? ` word${rnd(1000)}`.repeat(1 + rnd(20)) : '\n'.repeat(1 + rnd(4))
      text += 'end'
      const pieces = thoughtPieces(text)
      expect(pieces.length).toBeGreaterThan(1)
      expect(pieces.join('\n')).toBe(text)
      // A block hides its last empty line, so a piece must not end with a line break.
      for (const p of pieces) expect(p.endsWith('\n')).toBe(false)
      const earlier = thoughtPieces(text.slice(0, 5000 + rnd(8000)))
      expect(pieces.slice(0, earlier.length - 1)).toEqual(earlier.slice(0, -1))
    }
    expect(thoughtPieces('x'.repeat(50_000))).toHaveLength(1)
    expect(thoughtPieces('')).toEqual([''])
  })
})

describe('the model list', () => {
  afterEach(() => void vi.useRealTimers())

  it('is asked for at once when the owner comes back, never twice at a time or right after an answer', async () => {
    vi.useFakeTimers({ toFake: ['setTimeout', 'clearTimeout', 'performance'] })
    let asked = 0
    let answer: () => void = () => undefined
    const poll = new ModelPoll(() => new Promise<void>((r) => (asked++, (answer = r))), () => 30_000)
    poll.start(5000)
    await vi.advanceTimersByTimeAsync(5000)
    expect(asked).toBe(1)
    poll.now()
    expect(asked).toBe(1)
    answer()
    await vi.advanceTimersByTimeAsync(1000)
    poll.now()
    expect(asked).toBe(1)
    await vi.advanceTimersByTimeAsync(1500)
    poll.now()
    poll.now()
    expect(asked).toBe(2)
    answer()
    // The timer that was due is replaced, not added to.
    await vi.advanceTimersByTimeAsync(29_000)
    expect(asked).toBe(2)
    await vi.advanceTimersByTimeAsync(1500)
    expect(asked).toBe(3)
  })

  it('goes on after a refresh that fails', async () => {
    vi.useFakeTimers({ toFake: ['setTimeout', 'clearTimeout', 'performance'] })
    let asked = 0
    new ModelPoll(async () => {
      asked++
      throw new Error('no')
    }, () => 1000).start(0)
    await vi.advanceTimersByTimeAsync(3100)
    expect(asked).toBe(4)
  })
})

describe('finding RulZ LLM Suite', () => {
  it('does not wait for a silent program after the one that answers, and still gives the first address priority', async () => {
    const silent = createServer(() => undefined)
    await new Promise<void>((r) => silent.listen(0, '127.0.0.1', r))
    const dead = `http://127.0.0.1:${(silent.address() as AddressInfo).port}`
    const [a, b] = [await startMockRulz({ turns: [] }), await startMockRulz({ turns: [] })]
    try {
      const t = performance.now()
      expect(await findServer([a.url, dead], '')).toMatchObject({ status: 'connected', url: a.url })
      expect(performance.now() - t).toBeLessThan(2000)
      expect(await findServer([dead, b.url], '')).toMatchObject({ status: 'connected', url: b.url })
      expect(await findServer([a.url, b.url], '')).toMatchObject({ url: a.url })
      expect(await findServer([dead], '')).toMatchObject({ status: 'not-found' })
    } finally {
      silent.close()
      await a.close()
      await b.close()
    }
  })
})

describe('phone access', () => {
  const state = { text: Array.from({ length: 20_000 }, (_, i) => `const value${i} = ${i * 7919}`).join('\n') }
  const start = async (): Promise<{ server: RemoteServer; emit: (p: unknown) => void }> => {
    let listener: (c: EventChannel, p: unknown) => void = () => undefined
    const host: RemoteHost = { version: '1', name: 'pc', subscribe: (l) => ((listener = l), () => undefined), invoke: async () => state }
    const server = new RemoteServer(host, () => undefined)
    await server.listen(['127.0.0.1'], 0, 'tok')
    return { server, emit: (p) => listener('project:changed', p) }
  }

  for (const perMessageDeflate of [true, false]) {
    it(`a ${perMessageDeflate ? 'phone that unpacks' : 'phone that does not'} gets the whole project, in order, and only the first gets it packed`, async () => {
      const { server, emit } = await start()
      const ws = new WebSocket(`ws://127.0.0.1:${server.port}${REMOTE_PATH}`, { perMessageDeflate })
      let wire = 0
      const got: { t: string; value?: unknown; payload?: unknown }[] = []
      try {
        ws.on('upgrade', (res) => res.socket.on('data', (d: Buffer) => (wire += d.length)))
        ws.on('message', (d) => got.push(JSON.parse(d.toString())))
        await new Promise((r) => ws.once('open', r))
        ws.send(JSON.stringify({ t: 'hello', token: 'tok', device: 'test phone with a longer name', protocol: REMOTE_PROTOCOL }))
        await vi.waitFor(() => expect(got).toHaveLength(1))
        ws.send(JSON.stringify({ t: 'invoke', id: '1', channel: 'projects:current', args: [] }))
        await vi.waitFor(() => expect(got).toHaveLength(2))
        expect(got[1].value).toEqual(state)
        const size = JSON.stringify(state).length
        if (perMessageDeflate) expect(wire).toBeLessThan(size / 2)
        else expect(wire).toBeGreaterThan(size)
        emit(state)
        for (let i = 0; i < 5; i++) emit(i)
        await vi.waitFor(() => expect(got).toHaveLength(8))
        expect(got.slice(2).map((m) => m.payload)).toEqual([state, 0, 1, 2, 3, 4])
      } finally {
        ws.terminate()
        await server.close()
      }
    })
  }

  it('a small message that unpacks to more than the limit is refused, and the server goes on', async () => {
    const { server } = await start()
    const url = `ws://127.0.0.1:${server.port}${REMOTE_PATH}`
    try {
      const bomb = new WebSocket(url)
      bomb.on('error', () => undefined)
      await new Promise((r) => bomb.once('open', r))
      const closed = new Promise((r) => bomb.once('close', r))
      bomb.send('a'.repeat(5 * 1024 * 1024))
      await closed
      const next = new WebSocket(url)
      await new Promise((r, j) => next.once('open', r).once('error', j))
      next.terminate()
    } finally {
      await server.close()
    }
  })
})

describe.runIf(await gitInstalled())('restore points', () => {
  it('keep an ignored folder of up to 1,000 files, and stop looking at a bigger one early', async () => {
    const root = join(base, 'p')
    for (const [dir, n] of [['at', 1000], ['over', 1001], ['far', 5000]] as const) {
      mkdirSync(join(root, dir), { recursive: true })
      for (let i = 0; i < n; i++) writeFileSync(join(root, dir, `f${i}.dat`), '')
    }
    writeFileSync(join(root, '.gitignore'), 'at/\nover/\nfar/\n')
    writeFileSync(join(root, 'a.txt'), 'a')
    writeFileSync(join(root, 'gone.txt'), 'g')
    const snaps = new GitSnapshots(join(base, 'p.git'), root)
    const snap = await snaps.begin('t', 't')
    writeFileSync(join(root, 'a.txt'), 'b')
    writeFileSync(join(root, 'new.txt'), 'n')
    writeFileSync(join(root, 'far', 'new.dat'), '')
    writeFileSync(join(root, 'at', 'f1.dat'), 'changed')
    rmSync(join(root, 'gone.txt'))
    const stat = vi.spyOn(fs, 'stat')
    try {
      const changed = await snaps.changedSince(snap, { rescan: false })
      expect(changed).toEqual([
        { path: 'a.txt', change: 'changed' },
        { path: 'at/f1.dat', change: 'changed' },
        { path: 'gone.txt', change: 'deleted' },
        { path: 'new.txt', change: 'created' }
      ])
      expect(stat.mock.calls.filter(([p]) => /[\\/]far[\\/]/.test(String(p))).length).toBeLessThan(1500)
    } finally {
      stat.mockRestore()
    }
  }, 60_000)

  it('a failed look is still an error', async () => {
    const root = join(base, 'q')
    mkdirSync(root)
    writeFileSync(join(root, 'a.txt'), 'a')
    const snaps = new GitSnapshots(join(base, 'q.git'), root)
    await snaps.begin('t', 't')
    await expect(snaps.changedSince({ kind: 'git', commit: '1234567890123456789012345678901234567890' })).rejects.toThrow()
  })
})

describe('the start of the request', () => {
  it('names the saved checks only when the conversation does not say the same already', () => {
    const list = [{ id: 'c1', name: 'Adding', page: 'index.html' }]
    const user = (content: string) => ({ role: 'user', content })
    expect(savedChecksNote([], [])).toBe('')
    const note = savedChecksNote(list, [])
    expect(note).toBe('[Note: Saved checks of this project (id: name, page): c1: "Adding", index.html.]')
    expect(savedChecksNote(list, [user(`Hi\n\n${note}`), user('More')])).toBe('')
    // A file the model read can hold the same words: only the notes in the owner's messages count.
    expect(savedChecksNote(list, [{ role: 'tool', content: note }])).toBe(note)
    const none = savedChecksNote([], [user(`Hi\n\n${note}`)])
    expect(none).toMatch(/none any more/)
    expect(savedChecksNote([], [user(`Hi\n\n${note}`), user(none)])).toBe('')
    expect(savedChecksNote(list, [user(`Hi\n\n${note}`), user(none)])).toBe(note)
  })

  it('keeps the order of loaded tools when one is loaded again, and unloads the one asked for longest ago', () => {
    const tool = (name: string, size = 10): ToolInfo => ({ qualifiedName: `s__${name}`, server: 's', name, description: 'x'.repeat(size), inputSchema: { type: 'object' }, destructive: false }) as ToolInfo
    let advice = 'one'
    const session = new ProjectSession(emptyProject(join(base, 'none')), {
      settings: () => DEFAULT_SETTINGS,
      toolServers: { instructions: () => [{ server: 's', text: advice }] }
    } as unknown as ConstructorParameters<typeof ProjectSession>[1])
    const s = session as unknown as { nCtx: number; loaded: Map<string, ToolInfo>; serverAdvice: { text: string }[]; loadTools: (t: ToolInfo[]) => ToolInfo[] }
    const names = (): string[] => [...s.loaded.values()].map((t) => t.name)
    s.nCtx = 1_000_000
    s.loadTools([tool('a'), tool('b'), tool('c')])
    expect(names()).toEqual(['a', 'b', 'c'])
    expect(s.serverAdvice[0].text).toBe('one')
    advice = 'two'
    s.loadTools([tool('a')])
    expect(names()).toEqual(['a', 'b', 'c'])
    // Nothing changed, so the advice in the system prompt doesn't either.
    expect(s.serverAdvice[0].text).toBe('one')
    // Room for about two: b was asked for longest ago, a again since.
    s.nCtx = 4000
    const gone = s.loadTools([tool('d', 3500)])
    expect(gone[0].name).toBe('b')
    expect(names()).toContain('d')
    expect(s.serverAdvice[0].text).toBe('two')
  })
})

describe('a tool server that had stopped', () => {
  it('gives its advice again when it is back, if its tools were still loaded', async () => {
    let up = false
    const session = new ProjectSession(emptyProject(join(base, 'none')), {
      settings: () => DEFAULT_SETTINGS,
      emit: () => undefined,
      toolServers: {
        status: () => ({ servers: [{ name: 's', state: up ? 'connected' : 'error' }] }),
        start: async () => void (up = true),
        instructions: () => (up ? [{ server: 's', text: 'advice' }] : [])
      }
    } as unknown as ConstructorParameters<typeof ProjectSession>[1])
    const s = session as unknown as { extraServers: string[]; loaded: Map<string, unknown>; serverAdvice: unknown[]; startToolServers: (a: AbortSignal) => Promise<void> }
    s.extraServers = ['s']
    await s.startToolServers(new AbortController().signal)
    // None of its tools loaded yet: the advice comes with the first one, which changes the request's start anyway.
    expect(s.serverAdvice).toHaveLength(0)
    up = false
    s.loaded.set('s__a', { qualifiedName: 's__a', server: 's' })
    await s.startToolServers(new AbortController().signal)
    expect(s.serverAdvice).toHaveLength(1)
  })
})

describe('the built main process', () => {
  it('never bundles ws: Vite would replace its optional bufferutil, and the first phone message would crash the app', () => {
    const config = readFileSync(resolve(__dirname, '../electron.vite.config.ts'), 'utf8')
    const bundled = /externalizeDeps: \{ exclude: \[([^\]]*)\]/.exec(config)![1]
    expect(bundled).toBe("'zod', 'qrcode'")
    const built = resolve(__dirname, '../out/main/agent.js') // index.js only starts it (src/main/boot.ts)
    if (existsSync(built)) expect(readFileSync(built, 'utf8')).toMatch(/require\("ws"\)/)
  })
})
