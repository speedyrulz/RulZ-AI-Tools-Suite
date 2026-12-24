/// <reference lib="dom" />
// The window's side of the one model gate (src/renderer/src/lib/modelLock.ts, docs/guided-writing-design.md section 3):
// withModelLock, and the chat store holding the gate for a whole turn (tool rounds and approvals included). The fake
// IPC is main's own gate logic (tests/helpers/gateFake.ts), so a request without the holder's token is refused here as
// it is in the app.
declare global {
  interface Window {
    rulz: import('@shared/ipc').RulzApi
  }
}

import { beforeAll, beforeEach, describe, expect, it, vi } from 'vitest'
import { DEFAULT_SAMPLING } from '@shared/defaults'
import type { AppSettings, ChatRequest, Conversation, LoadedInstance, ModelEntry, StreamEvent } from '@shared/types'
import { gateFake, type GateFake } from './helpers/gateFake'

vi.mock('sonner', () => ({ toast: Object.assign(vi.fn(), { error: vi.fn(), message: vi.fn(), success: vi.fn(), warning: vi.fn() }) }))

type Call = { channel: string; args: unknown[] }
let calls: Call[] = []
const listeners = new Map<string, ((p: unknown) => void)[]>()
/** The gate as main runs it, with main's gate:changed broadcasts delivered to this window's listeners. */
const newLock = (): GateFake => gateFake(1, (st) => (listeners.get('gate:changed') ?? []).forEach((fn) => fn(st)))
let lock: GateFake = newLock()
/** What the fake chat:start does with each request, in order (the last one repeats). */
let onChatStart: ((req: ChatRequest) => void) | null = null
/** Answers a channel before the defaults below, when it returns something other than undefined. */
let extra: ((channel: string, args: unknown[]) => unknown) | null = null

vi.stubGlobal('window', {
  matchMedia: () => ({ matches: false, addEventListener: () => undefined }),
  rulz: {
    invoke: async (channel: string, ...args: unknown[]) => {
      calls.push({ channel, args })
      const g = lock.handle(channel, args)
      if (g) return g.value
      const x = await extra?.(channel, args)
      if (x !== undefined) return x
      if (channel === 'chat:start') {
        onChatStart?.(args[0] as ChatRequest)
        return undefined
      }
      if (channel === 'conversations:save') {
        const c = args[0] as Conversation
        return { id: c.id, title: c.title, folder: null, pinned: false, createdAt: c.createdAt, updatedAt: c.updatedAt, messageCount: 0 }
      }
      if (channel === 'conversations:list' || channel === 'folders:list' || channel === 'presets:list' || channel === 're:poolChats') return []
      if (channel === 'models:modeDefaults') return {}
      if (channel === 'mcp:callTool') return { text: 'tool result', isError: false }
      return null
    },
    on: (channel: string, fn: (p: unknown) => void) => {
      listeners.set(channel, [...(listeners.get(channel) ?? []), fn])
      return () => undefined
    }
  }
})

const emit = (e: StreamEvent): void => {
  for (const fn of listeners.get('chat:event') ?? []) fn(e)
}
const tick = (): Promise<void> => new Promise((r) => setTimeout(r, 0))
const waitFor = async (test: () => boolean): Promise<void> => {
  for (let i = 0; i < 200 && !test(); i++) await tick()
  expect(test()).toBe(true)
}

describe('withModelLock', () => {
  let ml: typeof import('../src/renderer/src/lib/modelLock')

  beforeEach(async () => {
    vi.resetModules()
    calls = []
    lock = newLock()
    ml = await import('../src/renderer/src/lib/modelLock')
  })

  it('takes the gate, runs the job with the token, and releases it after', async () => {
    let seen: string | undefined
    const r = await ml.withModelLock('editor', async (token) => {
      seen = token
      expect(lock.gate.heldBy()).toMatch(/^editor:/)
      expect(ml.heldToken('editor')).toBe(token)
      return 7
    })
    expect(r).toBe(7)
    expect(seen).toMatch(/^gate-token-/)
    await tick()
    expect(lock.gate.heldBy()).toBeNull()
    expect(ml.heldToken('editor')).toBeUndefined()
  })

  it('releases when the job throws, and when it is stopped', async () => {
    await expect(ml.withModelLock('chat', async () => Promise.reject(new Error('boom')))).rejects.toThrow('boom')
    await tick()
    expect(lock.gate.heldBy()).toBeNull()
    // A stopped job: the job's own stop ends its promise early.
    let stop: () => void = () => undefined
    const job = ml.withModelLock('wbench', () => new Promise<string>((resolve) => (stop = () => resolve('stopped'))))
    await waitFor(() => ml.heldToken('wbench') !== undefined)
    expect(lock.gate.heldBy()).toMatch(/^wbench:/)
    stop()
    expect(await job).toBe('stopped')
    await tick()
    expect(lock.gate.heldBy()).toBeNull()
  })

  it('reuses the token for a nested call of the same kind (no second take)', async () => {
    await ml.withModelLock('editor', async (outer) => {
      await ml.withModelLock('editor', async (inner) => {
        expect(inner).toBe(outer)
      })
      // The inner job ending does not free the model for the outer one's next request.
      expect(lock.gate.heldBy()).toMatch(/^editor:/)
      expect(ml.heldToken('editor')).toBe(outer)
    })
    expect(calls.filter((c) => c.channel === 'gate:take')).toHaveLength(1)
    await tick()
    expect(lock.gate.heldBy()).toBeNull()
  })

  it('surfaces the sentence and runs nothing when another job holds the model', async () => {
    lock.gate.take('guided:1')
    const fn = vi.fn(async () => 1)
    const err = await ml.withModelLock('chat', fn).catch((e: unknown) => e)
    expect(err).toBeInstanceOf(ml.ModelLockRefused)
    expect((err as Error).message).toBe('LLM Suite is already writing a guided writing step on the computer.')
    expect(fn).not.toHaveBeenCalled()
  })

  it('treats a missing answer from main as a refusal (fail closed)', async () => {
    const orig = window.rulz.invoke
    window.rulz.invoke = (async () => undefined) as never
    try {
      await expect(ml.withModelLock('chat', async () => 1)).rejects.toBeInstanceOf(ml.ModelLockRefused)
    } finally {
      window.rulz.invoke = orig
    }
  })

  it("main's broadcast of the window's own take, sent before the answer, does not show the window as busy", async () => {
    expect(ml.gateBusyReason()).toBeNull()
    const seen: (string | null)[] = []
    listeners.set('gate:changed', [...(listeners.get('gate:changed') ?? []), () => seen.push(ml.gateBusyReason())])
    await ml.withModelLock('editor', async () => {
      expect(ml.gateBusyReason()).toBeNull()
    })
    // One event for the take (before its answer), one for the release.
    expect(seen).toEqual([null, null])
  })

  it('waits for a model load the user started, then takes the gate (any other holder refuses at once)', async () => {
    ml.gateBusyReason()
    const loadDone = lock.gate.take('load:1') as () => void
    let ran = false
    const job = ml.withModelLock('chat', async (token) => {
      ran = true
      return token
    })
    await tick()
    await tick()
    expect(ran).toBe(false)
    loadDone()
    expect(await job).toMatch(/^gate-token-/)
    expect(ran).toBe(true)
  })

  it('waits for the dataset judge to finish the output it is reading, and is not refused when the judge was faster once', async () => {
    ml.gateBusyReason()
    let judge = lock.gate.take('dataset-judge:1') as () => void
    const job = ml.withModelLock('chat', async (token) => token)
    await tick()
    judge()
    judge = lock.gate.take('dataset-judge:1') as () => void
    await tick()
    await tick()
    expect(lock.gate.heldBy()).toBe('dataset-judge:1')
    expect(lock.gate.wanted()).toBe(true)
    judge()
    expect(await job).toMatch(/^gate-token-/)
    // The other judge goes on to refuse at once.
    const other = lock.gate.take('judge:1') as () => void
    await expect(ml.withModelLock('chat', async () => 1)).rejects.toBeInstanceOf(ml.ModelLockRefused)
    other()
  })

  it('stops waiting for a model load when its signal is aborted: nothing is taken and the job never runs', async () => {
    ml.gateBusyReason()
    const loadDone = lock.gate.take('load:1') as () => void
    const stop = new AbortController()
    let ran = false
    const job = ml.withModelLock('chat', async () => void (ran = true), { signal: stop.signal })
    await tick()
    const takes = calls.filter((c) => c.channel === 'gate:take').length
    stop.abort()
    await expect(job).rejects.toBeInstanceOf(ml.ModelLockCancelled)
    loadDone()
    await tick()
    await tick()
    expect(ran).toBe(false)
    expect(lock.gate.heldBy()).toBeNull()
    expect(calls.filter((c) => c.channel === 'gate:take').length).toBe(takes)
    expect(ml.heldToken('chat')).toBeUndefined()
    // A second waiter of the same kind that was not stopped still gets the gate.
    const again = lock.gate.take('load:2') as () => void
    const stop2 = new AbortController()
    const a = ml.acquireModelLock('chat', { signal: stop2.signal })
    const b = ml.acquireModelLock('chat')
    await tick()
    stop2.abort()
    await expect(a).rejects.toBeInstanceOf(ml.ModelLockCancelled)
    again()
    const hold = await b
    expect(hold.token).toMatch(/^gate-token-/)
    expect(lock.gate.heldBy()).toMatch(/^chat:/)
    hold.release()
    await tick()
    expect(lock.gate.heldBy()).toBeNull()
  })

  it("a job started right after a stopped one waits on its own take, not the stopped one's", async () => {
    ml.gateBusyReason()
    const loadDone = lock.gate.take('load:1') as () => void
    const stop = new AbortController()
    const first = ml.withModelLock('chat', async () => 'first', { signal: stop.signal })
    await tick()
    stop.abort()
    await expect(first).rejects.toBeInstanceOf(ml.ModelLockCancelled)
    // Started before the stopped take has settled: it must not be cancelled with it.
    let seen: string | undefined
    const second = ml.withModelLock('chat', async (token) => {
      seen = token
      // The token is the gate's holder's own: main accepts a request with it.
      expect(lock.ipc.checkRequest(1, { modelId: 'A', gateToken: token } as never)).toBeUndefined()
      return 'second'
    })
    await tick()
    loadDone()
    expect(await second).toBe('second')
    expect(seen).toMatch(/^gate-token-/)
    await tick()
    expect(lock.gate.heldBy()).toBeNull()
  })

  it('a take granted after its only waiter stopped is handed back, and a new job gets its own valid token', async () => {
    ml.gateBusyReason()
    // gate:take answers wait until let go, so the stop lands while the take is in flight.
    const real = window.rulz.invoke
    const held: (() => void)[] = []
    window.rulz.invoke = (async (channel: string, ...args: unknown[]) => {
      if (channel === 'gate:take') await new Promise<void>((r) => held.push(r))
      return (real as (c: string, ...a: unknown[]) => Promise<unknown>)(channel, ...args)
    }) as typeof real
    try {
      const stop = new AbortController()
      const first = ml.withModelLock('chat', async () => 'first', { signal: stop.signal })
      await tick()
      expect(held).toHaveLength(1)
      stop.abort()
      await expect(first).rejects.toBeInstanceOf(ml.ModelLockCancelled)
      let seen: string | undefined
      const second = ml.withModelLock('chat', async (token) => {
        seen = token
        expect(lock.ipc.checkRequest(1, { modelId: 'A', gateToken: token } as never)).toBeUndefined()
        return 'second'
      })
      await tick()
      // The stopped take is granted now; the new one asks only after that gate went back.
      held.shift()!()
      await waitFor(() => held.length === 1)
      held.shift()!()
      expect(await second).toBe('second')
      expect(seen).toMatch(/^gate-token-/)
      await waitFor(() => lock.gate.heldBy() === null)
      expect(ml.heldToken('chat')).toBeUndefined()
    } finally {
      window.rulz.invoke = real
    }
  })

  it('takes nothing for a job on an OpenRouter model', async () => {
    lock.gate.take('adventure:1')
    expect(await ml.withModelLock('chat', async (token) => token ?? 'none', { local: false })).toBe('none')
    expect(calls.some((c) => c.channel === 'gate:take')).toBe(false)
  })

  it('shows another job as busy, never the window\'s own', async () => {
    expect(ml.gateBusyReason()).toBeNull()
    await ml.withModelLock('chat', async () => {
      expect(ml.gateBusyReason()).toBeNull()
    })
    for (const fn of listeners.get('gate:changed') ?? []) fn({ heldBy: 'adventure:1', reason: 'LLM Suite is already writing an adventure on the computer.' })
    expect(ml.gateBusyReason()).toBe('LLM Suite is already writing an adventure on the computer.')
    for (const fn of listeners.get('gate:changed') ?? []) fn({ heldBy: null, reason: null })
    expect(ml.gateBusyReason()).toBeNull()
  })
})

describe('the chat store holds the gate for a whole turn', () => {
  let useChat: typeof import('../src/renderer/src/stores/chat').useChat
  let useModels: typeof import('../src/renderer/src/stores/models').useModels
  let useApp: typeof import('../src/renderer/src/stores/app').useApp
  let useMcp: typeof import('../src/renderer/src/stores/mcp').useMcp

  const entry = (id: string): ModelEntry => ({ id, name: id, path: id, sizeBytes: 1, files: [], modifiedAt: 0 }) as unknown as ModelEntry
  const ready = (modelId: string): LoadedInstance => ({ instanceId: `i-${modelId}`, modelId, modelName: modelId, status: 'ready', contextLength: 32768, adapters: [], hasVision: false }) as unknown as LoadedInstance
  const settings = {
    defaultSampling: DEFAULT_SAMPLING,
    defaultSystemPrompt: '',
    contextOverflow: 'truncateMiddle',
    toolsEnabled: true,
    toolMode: 'all',
    toolBudgetTokens: 6000,
    disabledTools: [],
    confirmToolCalls: true,
    allowedTools: [],
    re: { modelId: '', toolBudgetTokens: 16000, autoApproveStatic: false, maxToolRounds: 80 }
  } as unknown as AppSettings
  const tool = { qualifiedName: 'files__read', server: 'files', name: 'read', description: 'Reads a file', inputSchema: {} }

  beforeAll(async () => {
    vi.resetModules()
    ;({ useChat } = await import('../src/renderer/src/stores/chat'))
    ;({ useModels } = await import('../src/renderer/src/stores/models'))
    ;({ useApp } = await import('../src/renderer/src/stores/app'))
    ;({ useMcp } = await import('../src/renderer/src/stores/mcp'))
    await useChat.getState().init()
  })

  beforeEach(() => {
    calls = []
    lock = newLock()
    onChatStart = null
    extra = null
    useApp.setState({ settings })
    useMcp.setState({ servers: [{ name: 'files', transport: 'builtin', state: 'connected', tools: [tool], log: [] }] } as never)
    useModels.setState({ models: [entry('A')], instances: [ready('A')], modeDefaults: {}, activeModelId: 'A' })
    useChat.setState({ current: null, generation: null, genConversation: null, handoff: null, autoLoadingModelId: null, toolApproval: null, poolChats: [], queued: [] })
  })

  const starts = (): ChatRequest[] => calls.filter((c) => c.channel === 'chat:start').map((c) => c.args[0] as ChatRequest)

  it('keeps the gate across a tool round and its approval, refuses other jobs meanwhile, and lets go at the end', async () => {
    let n = 0
    onChatStart = (req) => {
      const first = n++ === 0
      queueMicrotask(() => {
        if (first) {
          emit({ type: 'done', requestId: req.requestId, stats: { stopReason: 'tool_calls' } as never, toolCalls: [{ id: 'c1', type: 'function', function: { name: 'files__read', arguments: '{}' } }] as never })
        } else {
          emit({ type: 'delta', requestId: req.requestId, content: 'All done.' })
          emit({ type: 'done', requestId: req.requestId, stats: { stopReason: 'stop' } as never })
        }
      })
    }
    await useChat.getState().send('Read it', [])
    // The first request went out with the turn's token.
    expect(starts()).toHaveLength(1)
    expect(starts()[0].gateToken).toMatch(/^gate-token-/)
    expect(lock.gate.heldBy()).toMatch(/^chat:/)
    // The reply asked for a tool that needs approval: the turn waits, and keeps the model.
    await waitFor(() => !!useChat.getState().toolApproval)
    expect(lock.gate.heldBy()).toMatch(/^chat:/)
    // In this gap between the two requests, nothing else may start: a guided step, an adventure, a load from the
    // window, a window request without the token.
    expect(lock.gate.take('guided:1')).toBe('LLM Suite is already writing a chat reply on the computer.')
    expect(() => lock.ipc.checkRequest(1, { modelId: 'A' })).toThrow('LLM Suite is already writing a chat reply on the computer.')
    expect(() => lock.ipc.checkLoad(1, undefined)).toThrow('LLM Suite is already writing a chat reply on the computer.')
    useChat.getState().toolApproval!.resolve('once')
    // The next round goes out with the same token, then the turn ends and the model is free.
    await waitFor(() => starts().length === 2 && !useChat.getState().generation)
    expect(starts()[1].gateToken).toBe(starts()[0].gateToken)
    expect(calls.filter((c) => c.channel === 'gate:take')).toHaveLength(1)
    await waitFor(() => lock.gate.heldBy() === null)
    expect(useChat.getState().current?.messages.at(-1)?.content).toBe('All done.')
  })

  it('keeps the same hold from a tool round to the next request: no release in between, even with a model load there', async () => {
    // The tool runs without asking, and the model has to be loaded again before the second request (a slow ensure).
    useApp.setState({ settings: { ...settings, allowedTools: ['files__read'] } as AppSettings })
    let n = 0
    onChatStart = (req) => {
      const first = n++ === 0
      if (first) useModels.setState({ instances: [] })
      queueMicrotask(() => {
        if (first) {
          emit({ type: 'done', requestId: req.requestId, stats: { stopReason: 'tool_calls' } as never, toolCalls: [{ id: 'c1', type: 'function', function: { name: 'files__read', arguments: '{}' } }] as never })
        } else {
          emit({ type: 'delta', requestId: req.requestId, content: 'Done.' })
          emit({ type: 'done', requestId: req.requestId, stats: { stopReason: 'stop' } as never })
        }
      })
    }
    extra = async (channel) => {
      if (channel !== 'instances:ensure') return undefined
      // Several tasks pass while the model loads; the safety net would have run in any of them.
      for (let i = 0; i < 5; i++) await tick()
      useModels.setState({ instances: [ready('A')] })
      return ready('A')
    }
    await useChat.getState().send('Read it', [])
    await waitFor(() => starts().length === 2 && !useChat.getState().generation)
    const ch = calls.map((c) => c.channel)
    const first = ch.indexOf('chat:start')
    const second = ch.lastIndexOf('chat:start')
    // Between the two requests: the tool, the model load with the turn's token, and no release of the gate.
    expect(ch.slice(first, second)).toContain('instances:ensure')
    expect(ch.slice(first, second)).not.toContain('gate:release')
    expect(calls.find((c) => c.channel === 'instances:ensure')?.args[2]).toBe(starts()[0].gateToken)
    expect(starts()[1].gateToken).toBe(starts()[0].gateToken)
    expect(calls.filter((c) => c.channel === 'gate:take')).toHaveLength(1)
    // The one release comes after the second request, when the turn ends.
    await waitFor(() => lock.gate.heldBy() === null)
    expect(calls.map((c) => c.channel).indexOf('gate:release')).toBeGreaterThan(second)
  })

  const handoffSource = (): Conversation =>
    ({
      id: 'src',
      title: 'Source',
      folder: null,
      pinned: false,
      createdAt: 0,
      updatedAt: 0,
      modelId: 'A',
      systemPrompt: '',
      sampling: DEFAULT_SAMPLING,
      adapters: null,
      presetId: null,
      messages: [{ id: 'u1', role: 'user', content: 'Hello', createdAt: 0 }]
    }) as unknown as Conversation

  it('a handoff cancelled while it writes keeps the gate until main says its request ended', async () => {
    useChat.setState({ current: handoffSource() })
    await useChat.getState().startHandoff()
    expect(starts()).toHaveLength(1)
    const req = starts()[0]
    expect(req.gateToken).toMatch(/^gate-token-/)
    useChat.getState().cancelHandoff()
    // Gone from the window at once, but the request may still be running in main: the model stays reserved.
    expect(useChat.getState().handoff).toBeNull()
    expect(calls.some((c) => c.channel === 'chat:abort')).toBe(true)
    await tick()
    expect(lock.gate.heldBy()).toMatch(/^chat:/)
    expect(lock.gate.take('guided:1')).toBe('LLM Suite is already writing a chat reply on the computer.')
    emit({ type: 'done', requestId: req.requestId, stats: { stopReason: 'stopped' } as never })
    await waitFor(() => lock.gate.heldBy() === null)
  })

  it('a handoff cancelled while its model loads keeps the gate until the load has come back, then sends nothing', async () => {
    useModels.setState({ instances: [] })
    let loaded: (v: unknown) => void = () => undefined
    extra = (channel) => (channel === 'instances:ensure' ? new Promise((r) => (loaded = r)) : undefined)
    useChat.setState({ current: handoffSource() })
    const started = useChat.getState().startHandoff()
    await waitFor(() => calls.some((c) => c.channel === 'instances:ensure'))
    useChat.getState().cancelHandoff()
    await tick()
    expect(lock.gate.heldBy()).toMatch(/^chat:/)
    loaded(ready('A'))
    await started
    await waitFor(() => lock.gate.heldBy() === null)
    expect(starts()).toHaveLength(0)
  })

  it('a second handoff never lets go of the gate a cancelled one still needs', async () => {
    useChat.setState({ current: handoffSource() })
    await useChat.getState().startHandoff()
    const first = starts()[0]
    useChat.getState().cancelHandoff()
    // The first request is still running in main when the second handoff starts and finishes.
    await useChat.getState().startHandoff()
    expect(starts()).toHaveLength(2)
    const second = starts()[1]
    useChat.getState().cancelHandoff()
    emit({ type: 'done', requestId: second.requestId, stats: { stopReason: 'stopped' } as never })
    await tick()
    await tick()
    expect(lock.gate.heldBy()).toMatch(/^chat:/)
    emit({ type: 'done', requestId: first.requestId, stats: { stopReason: 'stopped' } as never })
    await waitFor(() => lock.gate.heldBy() === null)
  })

  it('lets the gate go when the turn is stopped during a tool approval', async () => {
    onChatStart = (req) =>
      queueMicrotask(() =>
        emit({ type: 'done', requestId: req.requestId, stats: { stopReason: 'tool_calls' } as never, toolCalls: [{ id: 'c1', type: 'function', function: { name: 'files__read', arguments: '{}' } }] as never })
      )
    await useChat.getState().send('Read it', [])
    await waitFor(() => !!useChat.getState().toolApproval)
    useChat.getState().stop()
    await waitFor(() => lock.gate.heldBy() === null)
    expect(starts()).toHaveLength(1)
  })

  it('lets the gate go when the reply fails', async () => {
    onChatStart = (req) => queueMicrotask(() => emit({ type: 'error', requestId: req.requestId, error: 'The server went away.' }))
    await useChat.getState().send('Hi', [])
    await waitFor(() => lock.gate.heldBy() === null)
    expect(useChat.getState().current?.messages.at(-1)?.error).toBe('The server went away.')
  })

  it('a chat sent while a model the user picked is loading waits for that load, then runs', async () => {
    const loadDone = lock.gate.take('load:1') as () => void
    onChatStart = (req) => queueMicrotask(() => emit({ type: 'done', requestId: req.requestId, stats: { stopReason: 'stop' } as never }))
    const sent = useChat.getState().send('Hi', [])
    await tick()
    await tick()
    // Waiting, shown as a load, nothing sent.
    expect(starts()).toHaveLength(0)
    expect(useChat.getState().autoLoadingModelId).toBe('A')
    loadDone()
    await sent
    await waitFor(() => starts().length === 1)
    expect(starts()[0].gateToken).toMatch(/^gate-token-/)
    await waitFor(() => lock.gate.heldBy() === null)
  })

  it('Stop while a chat waits for a model load ends the wait: nothing taken or sent, the message kept', async () => {
    const { toast } = await import('sonner')
    vi.mocked(toast).mockClear()
    const loadDone = lock.gate.take('load:1') as () => void
    const sent = useChat.getState().send('Hi', [])
    await tick()
    await tick()
    expect(useChat.getState().autoLoadingModelId).toBe('A')
    useChat.getState().stop()
    await sent
    expect(useChat.getState().autoLoadingModelId).toBeNull()
    expect(useChat.getState().generation).toBeNull()
    expect(useChat.getState().current?.messages.at(-1)).toMatchObject({ role: 'user', content: 'Hi' })
    expect(calls.some((c) => c.channel === 'conversations:save')).toBe(true)
    expect(vi.mocked(toast)).not.toHaveBeenCalled()
    loadDone()
    await tick()
    await tick()
    expect(starts()).toHaveLength(0)
    expect(lock.gate.heldBy()).toBeNull()
  })

  it('is refused, and sends nothing, while another job holds the model', async () => {
    const { toast } = await import('sonner')
    const release = lock.gate.take('adventure:1') as () => void
    await useChat.getState().send('Hi', [])
    expect(starts()).toHaveLength(0)
    expect(vi.mocked(toast)).toHaveBeenCalledWith('LLM Suite is already writing an adventure on the computer.')
    expect(useChat.getState().generation).toBeNull()
    expect(useChat.getState().autoLoadingModelId).toBeNull()
    release()
  })

  it('takes no gate for a reply from an OpenRouter model', async () => {
    useModels.setState({ models: [entry('openrouter/x/y')], instances: [{ ...ready('openrouter/x/y'), cloud: { provider: 'openrouter', free: false } } as LoadedInstance], activeModelId: 'openrouter/x/y' })
    const release = lock.gate.take('adventure:1') as () => void
    onChatStart = (req) => queueMicrotask(() => emit({ type: 'done', requestId: req.requestId, stats: { stopReason: 'stop' } as never }))
    await useChat.getState().send('Hi', [])
    expect(starts()).toHaveLength(1)
    expect(starts()[0].gateToken).toBeUndefined()
    expect(lock.gate.heldBy()).toBe('adventure:1')
    release()
  })
})
