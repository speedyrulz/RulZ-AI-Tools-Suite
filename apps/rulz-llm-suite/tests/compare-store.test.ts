/// <reference lib="dom" />
// Side-by-side chat compare (feature 3), the renderer store with the real model gate behind a fake IPC: one gate take per
// turn, both requests carry the token, sessions are saved, votes and Continue work, and a busy model refuses the compare.
declare global {
  interface Window {
    rulz: import('@shared/ipc').RulzApi
  }
}

import { beforeEach, describe, expect, it, vi } from 'vitest'
import { DEFAULT_SAMPLING } from '@shared/defaults'
import type { CompareCandidate, CompareSession } from '@shared/compare'
import type { ChatRequest, Conversation, LoadedInstance, ModelEntry, StreamEvent } from '@shared/types'
import { gateFake, type GateFake } from './helpers/gateFake'

const toastError = vi.fn()
vi.mock('sonner', () => ({ toast: Object.assign(vi.fn(), { error: (...a: unknown[]) => toastError(...a), message: vi.fn(), success: vi.fn(), warning: vi.fn() }) }))

type Call = { channel: string; args: unknown[] }
let calls: Call[] = []
const listeners = new Map<string, ((p: unknown) => void)[]>()
const newLock = (): GateFake => gateFake(1, (st) => (listeners.get('gate:changed') ?? []).forEach((fn) => fn(st)))
let lock: GateFake = newLock()
/** What the fake chat:start does with each request. */
let onChatStart: (req: ChatRequest) => void = () => undefined
/** Answers instances:ensure when set (a model load). */
let onEnsure: ((args: unknown[]) => unknown) | null = null
/** compare:save waits for this promise while set. */
let saveHold: Promise<void> | null = null
/** compare:save fails with this while set. */
let saveError: string | null = null
/** instances:unload never answers while set. */
let unloadNever = false
/** Answers instances:load when set. */
let onLoad: ((args: unknown[]) => unknown) | null = null

vi.stubGlobal('localStorage', { getItem: () => null, setItem: () => undefined, removeItem: () => undefined })
vi.stubGlobal('window', {
  matchMedia: () => ({ matches: false, addEventListener: () => undefined }),
  rulz: {
    invoke: async (channel: string, ...args: unknown[]) => {
      calls.push({ channel, args })
      const g = lock.handle(channel, args)
      if (g) return g.value
      if (channel === 'instances:ensure' && onEnsure) return onEnsure(args)
      if (channel === 'instances:load' && onLoad) return onLoad(args)
      if (channel === 'instances:unload' && unloadNever) return new Promise(() => undefined)
      if (channel === 'chat:start') {
        onChatStart(args[0] as ChatRequest)
        return undefined
      }
      if (channel === 'compare:list') return []
      if (channel === 'compare:save') {
        if (saveHold) await saveHold
        if (saveError) throw new Error(saveError)
        return args[0]
      }
      if (channel === 'conversations:save') {
        const c = args[0] as Conversation
        savedChat = c
        return { id: c.id, title: c.title, folder: null, pinned: false, updatedAt: c.updatedAt, messageCount: c.messages.length, modelId: c.modelId }
      }
      if (channel === 'conversations:get') return savedChat
      if (channel === 'conversations:list' || channel === 'folders:list' || channel === 'presets:list' || channel === 're:poolChats') return []
      if (channel === 'models:modeDefaults') return {}
      return null
    },
    on: (channel: string, fn: (p: unknown) => void) => {
      listeners.set(channel, [...(listeners.get(channel) ?? []), fn])
      return () => undefined
    }
  }
})
let savedChat: Conversation | null = null

const emit = (e: StreamEvent): void => {
  for (const fn of listeners.get('chat:event') ?? []) fn(e)
}
const tick = (): Promise<void> => new Promise((r) => setTimeout(r, 0))
const waitFor = async (test: () => boolean): Promise<void> => {
  for (let i = 0; i < 300 && !test(); i++) await tick()
  expect(test()).toBe(true)
}

/** Answers every request with `<model>:<temperature>` and a speed. */
const answering = (): void => {
  onChatStart = (req) => {
    setTimeout(() => {
      emit({ type: 'delta', requestId: req.requestId, content: `${req.modelId}@${req.sampling.temperature}` })
      emit({ type: 'done', requestId: req.requestId, stats: { tokensPerSecond: 25, predictedTokens: 10, stopReason: 'stop' } })
    }, 0)
  }
}

const model = (id: string): ModelEntry => ({ id, name: id, folder: '', path: id, files: [id], sizeBytes: 1, info: null, modifiedAt: 0 }) as unknown as ModelEntry
const instance = (modelId: string, instanceId: string): LoadedInstance => ({ instanceId, modelId, modelName: modelId, status: 'ready', adapters: [], config: {} }) as unknown as LoadedInstance
const cand = (label: string, modelId: string, temperature: number): CompareCandidate => ({ label, modelId, modelName: modelId, sampling: { ...DEFAULT_SAMPLING, temperature }, systemPrompt: '', adapters: [] })

let store: typeof import('../src/renderer/src/stores/compare')
let models: typeof import('../src/renderer/src/stores/models')
let chat: typeof import('../src/renderer/src/stores/chat')
let flag: typeof import('../src/renderer/src/lib/compareFlag')

beforeEach(async () => {
  vi.resetModules()
  calls = []
  listeners.clear()
  toastError.mockClear()
  lock = newLock()
  answering()
  savedChat = null
  onEnsure = null
  onLoad = null
  saveHold = null
  saveError = null
  store = await import('../src/renderer/src/stores/compare')
  models = await import('../src/renderer/src/stores/models')
  chat = await import('../src/renderer/src/stores/chat')
  flag = await import('../src/renderer/src/lib/compareFlag')
  models.useModels.setState({ models: [model('m.gguf'), model('n.gguf')], instances: [instance('m.gguf', 'i-m')], activeModelId: 'm.gguf' })
  await store.useCompare.getState().init()
})

const saves = (): CompareSession[] => calls.filter((c) => c.channel === 'compare:save').map((c) => c.args[0] as CompareSession)
const sessionNow = (): CompareSession => {
  const e = store.useCompare.getState().entries[0]
  if (!e?.ok) throw new Error('no session')
  return e.session
}

describe('the compare store', () => {
  it('one model with two samplings: one gate take, both requests carry its token, the session is saved with both replies', async () => {
    const a = cand('cold', 'm.gguf', 0.1), b = cand('hot', 'm.gguf', 1.4)
    await store.useCompare.getState().create({ blind: false, a, b }, 'Write a haiku')
    expect(lock.taken).toHaveLength(1)
    expect(lock.taken[0]).toMatch(/^compare:/)
    const starts = calls.filter((c) => c.channel === 'chat:start').map((c) => c.args[0] as ChatRequest)
    expect(starts.map((r) => r.sampling.temperature)).toEqual([0.1, 1.4])
    expect(starts.every((r) => r.gateToken === 'gate-token-1' && r.instanceId === 'i-m')).toBe(true)
    // No load: the model was ready.
    expect(calls.some((c) => c.channel === 'instances:load' || c.channel === 'instances:ensure')).toBe(false)
    const s = sessionNow()
    expect(s.turns).toHaveLength(1)
    expect(s.turns[0].a).toMatchObject({ status: 'done', text: 'm.gguf@0.1', tokensPerSecond: 25, tokens: 10 })
    expect(s.turns[0].b).toMatchObject({ status: 'done', text: 'm.gguf@1.4' })
    expect(saves().at(-1)?.turns[0].b.text).toBe('m.gguf@1.4')
    expect(store.useCompare.getState().running).toBe(false)
    expect(flag.compareRunning()).toBe(false)
    expect(lock.gate.heldBy()).toBeNull()
  })

  it('a second prompt goes to both sides, each with its own history', async () => {
    await store.useCompare.getState().create({ blind: false, a: cand('cold', 'm.gguf', 0.1), b: cand('hot', 'm.gguf', 1.4) }, 'first')
    await store.useCompare.getState().send('second')
    const starts = calls.filter((c) => c.channel === 'chat:start').map((c) => c.args[0] as ChatRequest)
    expect(starts).toHaveLength(4)
    expect(starts[2].messages.map((m) => m.content)).toEqual(['first', 'm.gguf@0.1', 'second'])
    expect(starts[3].messages.map((m) => m.content)).toEqual(['first', 'm.gguf@1.4', 'second'])
    expect(lock.taken).toHaveLength(2)
    expect(sessionNow().turns).toHaveLength(2)
  })

  it('two models: the second is loaded with the same gate token after the first has answered', async () => {
    models.useModels.setState({ instances: [instance('m.gguf', 'i-m')] })
    const order: string[] = []
    const wrapped = onChatStart
    onChatStart = (req) => { order.push(`start:${req.modelId}`); wrapped(req) }
    let ensureToken: unknown
    onEnsure = (args) => {
      order.push('ensure')
      ensureToken = args[2]
      const inst = instance(args[0] as string, 'i-n')
      models.useModels.setState((s) => ({ instances: [...s.instances, inst] }))
      return inst
    }
    await store.useCompare.getState().create({ blind: false, a: cand('m', 'm.gguf', 0.7), b: cand('n', 'n.gguf', 0.7) }, 'hi')
    expect(order).toEqual(['start:m.gguf', 'ensure', 'start:n.gguf'])
    expect(ensureToken).toBe('gate-token-1')
    expect(lock.taken).toHaveLength(1)
    expect(sessionNow().turns[0].b.text).toBe('n.gguf@0.7')
  })

  it('two models both loaded answer at the same time', async () => {
    models.useModels.setState({ instances: [instance('m.gguf', 'i-m'), instance('n.gguf', 'i-n')] })
    const pending: ChatRequest[] = []
    onChatStart = (req) => { pending.push(req) }
    const run = store.useCompare.getState().create({ blind: false, a: cand('m', 'm.gguf', 0.7), b: cand('n', 'n.gguf', 0.7) }, 'hi')
    await waitFor(() => pending.length === 2)
    expect(pending.map((r) => r.instanceId).sort()).toEqual(['i-m', 'i-n'])
    for (const req of pending) {
      emit({ type: 'delta', requestId: req.requestId, content: 'x' })
      emit({ type: 'done', requestId: req.requestId, stats: { stopReason: 'stop' } })
    }
    await run
    expect(sessionNow().turns[0].a.status).toBe('done')
    expect(sessionNow().turns[0].b.status).toBe('done')
  })

  it('stop ends both sides and gives the model back', async () => {
    const pending: ChatRequest[] = []
    onChatStart = (req) => { pending.push(req) }
    const run = store.useCompare.getState().create({ blind: false, a: cand('c', 'm.gguf', 0.1), b: cand('h', 'm.gguf', 1.4) }, 'hi')
    await waitFor(() => pending.length === 1)
    emit({ type: 'delta', requestId: pending[0].requestId, content: 'partial' })
    store.useCompare.getState().stop()
    await waitFor(() => calls.some((c) => c.channel === 'chat:abort'))
    emit({ type: 'done', requestId: pending[0].requestId, stats: { stopReason: 'stopped' } })
    await run
    const t = sessionNow().turns[0]
    expect(t.a).toMatchObject({ status: 'stopped', text: 'partial' })
    expect(t.b.status).toBe('stopped')
    expect(pending).toHaveLength(1)
    expect(lock.gate.heldBy()).toBeNull()
    expect(store.useCompare.getState().running).toBe(false)
  })

  it('a model held by another job refuses the compare, and the session is not kept', async () => {
    const other = lock.gate.take('adventure:1') as () => void
    await store.useCompare.getState().create({ blind: false, a: cand('c', 'm.gguf', 0.1), b: cand('h', 'm.gguf', 1.4) }, 'hi')
    expect(calls.some((c) => c.channel === 'chat:start')).toBe(false)
    expect(toastError).toHaveBeenCalledWith(expect.stringContaining('an adventure'))
    expect(store.useCompare.getState().entries).toEqual([])
    expect(store.useCompare.getState().running).toBe(false)
    other()
  })

  it('a compare blocks a chat reply while it runs (the chat sees the flag)', async () => {
    const pending: ChatRequest[] = []
    onChatStart = (req) => { pending.push(req) }
    const run = store.useCompare.getState().create({ blind: false, a: cand('c', 'm.gguf', 0.1), b: cand('h', 'm.gguf', 1.4) }, 'hi')
    await waitFor(() => pending.length === 1)
    expect(chat.chatBenchRefusal('m.gguf')).toMatch(/compare is running/)
    store.useCompare.getState().stop()
    emit({ type: 'done', requestId: pending[0].requestId, stats: { stopReason: 'stopped' } })
    await run
    expect(chat.chatBenchRefusal('m.gguf')).toBeNull()
  })

  it('a vote is saved once; blind sessions shuffle and reveal; the scoreboard reads the saved votes', async () => {
    vi.spyOn(Math, 'random').mockReturnValue(0.1)
    await store.useCompare.getState().create({ blind: true, a: cand('cold', 'm.gguf', 0.1), b: cand('hot', 'm.gguf', 1.4) }, 'hi')
    const turn = sessionNow().turns[0]
    expect(turn.flip).toBe(true)
    // Column A is candidate b (hot): voting for column A is a vote for 'hot'.
    store.useCompare.getState().vote(turn.id, 'a')
    store.useCompare.getState().vote(turn.id, 'b')
    expect(sessionNow().turns[0].vote).toBe('b')
    expect(saves().filter((s) => s.turns[0].vote !== null)).toHaveLength(1)
    const { compareScores } = await import('../src/shared/compare')
    const rows = compareScores(store.sessionsOf(store.useCompare.getState().entries))
    expect(rows[0]).toMatchObject({ label: 'hot', wins: 1 })
    vi.restoreAllMocks()
  })

  it('Continue with B saves a chat with B\'s model, settings and replies, opens it and leaves compare mode', async () => {
    models.useModels.setState({ instances: [instance('m.gguf', 'i-m'), instance('n.gguf', 'i-n')] })
    await store.useCompare.getState().create({ blind: false, a: cand('cold', 'm.gguf', 0.1), b: cand('hot', 'n.gguf', 1.4) }, 'hi')
    store.useCompare.getState().setActive(true)
    savedChat = null
    await store.useCompare.getState().continueWith('b')
    const saved = calls.find((c) => c.channel === 'conversations:save')?.args[0] as Conversation
    expect(saved).toMatchObject({ modelId: 'n.gguf' })
    expect(saved.sampling.temperature).toBe(1.4)
    expect(saved.messages.map((m) => m.content)).toEqual(['hi', 'n.gguf@1.4'])
    expect(store.useCompare.getState().active).toBe(false)
    expect(store.useCompare.getState().openId).toBeNull()
    expect(models.useModels.getState().activeModelId).toBe('n.gguf')
    expect(chat.useChat.getState().summaries[0]?.id).toBe(saved.id)
  })

  it('removes a session from the list and from disk', async () => {
    await store.useCompare.getState().create({ blind: false, a: cand('c', 'm.gguf', 0.1), b: cand('h', 'm.gguf', 1.4) }, 'hi')
    const id = sessionNow().id
    await store.useCompare.getState().remove(id)
    expect(calls.find((c) => c.channel === 'compare:delete')?.args).toEqual([id])
    expect(store.useCompare.getState().entries).toEqual([])
  })

  it('one candidate\'s missing adapter fails that candidate only: the other side still answers', async () => {
    models.useModels.setState({ scanned: true, adapters: [{ id: 'good.gguf' }] as never })
    const a: CompareCandidate = { ...cand('needs gone', 'm.gguf', 0.1), adapters: [{ id: 'gone.gguf', scale: 1 }] }
    await store.useCompare.getState().create({ blind: false, a, b: cand('plain', 'm.gguf', 0.9) }, 'hi')
    const t = sessionNow().turns[0]
    expect(t.a.status).toBe('failed')
    expect(t.a.error).toMatch(/gone\.gguf/)
    expect(t.b).toMatchObject({ status: 'done', text: 'm.gguf@0.9' })
    expect(calls.filter((c) => c.channel === 'chat:start')).toHaveLength(1)
    // Nothing was loaded for the side that cannot answer.
    expect(calls.some((c) => c.channel === 'instances:load')).toBe(false)
  })

  it('a stop while a model loads cancels the load, and the gate is given back once the load has ended', async () => {
    models.useModels.setState({ instances: [instance('m.gguf', 'i-m'), { ...instance('n.gguf', 'i-loading'), status: 'loading' } as LoadedInstance] })
    let endLoad: (v: unknown) => void = () => undefined
    onEnsure = () => new Promise((res) => (endLoad = res))
    const run = store.useCompare.getState().create({ blind: false, a: cand('m', 'm.gguf', 0.7), b: cand('n', 'n.gguf', 0.7) }, 'hi')
    await waitFor(() => calls.some((c) => c.channel === 'instances:ensure'))
    expect(lock.gate.heldBy()).toMatch(/^compare:/)
    store.useCompare.getState().stop()
    await waitFor(() => calls.some((c) => c.channel === 'instances:unload'))
    expect(calls.find((c) => c.channel === 'instances:unload')?.args).toEqual(['i-loading', 'gate-token-1'])
    models.useModels.setState((s) => ({ instances: s.instances.filter((i) => i.instanceId !== 'i-loading') }))
    endLoad(null)
    await run
    expect(store.useCompare.getState().running).toBe(false)
    expect(lock.gate.heldBy()).toBeNull()
    expect(sessionNow().turns[0].b.status).toBe('stopped')
  })

  it('a stop that main has not confirmed keeps the gate (no early release); the done event releases it', async () => {
    const pending: ChatRequest[] = []
    onChatStart = (req) => { pending.push(req) }
    const run = store.useCompare.getState().create({ blind: false, a: cand('c', 'm.gguf', 0.1), b: cand('h', 'm.gguf', 1.4) }, 'hi')
    await waitFor(() => pending.length === 1)
    store.useCompare.getState().stop()
    await new Promise((r) => setTimeout(r, 80))
    expect(store.useCompare.getState().running).toBe(true)
    expect(lock.gate.heldBy()).toMatch(/^compare:/)
    emit({ type: 'done', requestId: pending[0].requestId, stats: { stopReason: 'stopped' } })
    await run
    expect(lock.gate.heldBy()).toBeNull()
  })

  it('the running session is tracked apart from the open one: it cannot be deleted, and its answer still lands in it while another view is open', async () => {
    const pending: ChatRequest[] = []
    onChatStart = (req) => { pending.push(req) }
    const run = store.useCompare.getState().create({ blind: false, a: cand('c', 'm.gguf', 0.1), b: cand('h', 'm.gguf', 1.4) }, 'hi')
    await waitFor(() => pending.length === 1)
    const id = sessionNow().id
    expect(store.useCompare.getState().runningId).toBe(id)
    store.useCompare.getState().open(null)
    expect(store.useCompare.getState().runningId).toBe(id)
    await store.useCompare.getState().remove(id)
    expect(calls.some((c) => c.channel === 'compare:delete')).toBe(false)
    answering()
    emit({ type: 'delta', requestId: pending[0].requestId, content: 'late' })
    emit({ type: 'done', requestId: pending[0].requestId, stats: { stopReason: 'stop' } })
    await waitFor(() => calls.filter((c) => c.channel === 'chat:start').length === 2)
    await run
    expect(sessionNow().turns[0].a).toMatchObject({ status: 'done', text: 'late' })
    expect(store.useCompare.getState().runningId).toBeNull()
    await store.useCompare.getState().remove(id)
    expect(calls.some((c) => c.channel === 'compare:delete')).toBe(true)
  })

  it('Continue with the model unloaded loads it with exactly that side\'s adapters, and the chat carries their strengths', async () => {
    const withAdapters: CompareCandidate = { ...cand('tuned', 'n.gguf', 0.5), adapters: [{ id: 'ad1.gguf', scale: 0.6 }] }
    models.useModels.setState({ scanned: true, adapters: [{ id: 'ad1.gguf' }, { id: 'ad2.gguf' }] as never, instances: [{ ...instance('n.gguf', 'i-n'), adapters: [{ id: 'ad1.gguf', scale: 1 }, { id: 'ad2.gguf', scale: 1 }] } as unknown as LoadedInstance, instance('m.gguf', 'i-m')] })
    await store.useCompare.getState().create({ blind: false, a: withAdapters, b: cand('plain', 'm.gguf', 0.5) }, 'hi')
    // The model is unloaded by the time Continue is pressed.
    models.useModels.setState({ instances: [] })
    onLoad = (args) => {
      const cfg = args[1] as { adapters: { id: string; scale: number }[] }
      const inst = { ...instance(args[0] as string, 'i-new'), adapters: cfg.adapters.map((a) => ({ id: a.id, scale: a.scale })), config: cfg } as unknown as LoadedInstance
      models.useModels.setState({ instances: [inst] })
      return inst
    }
    await store.useCompare.getState().continueWith('a')
    const load = calls.find((c) => c.channel === 'instances:load')
    expect((load?.args[1] as { adapters: unknown }).adapters).toEqual([{ id: 'ad1.gguf', scale: 0.6 }])
    const saved = calls.find((c) => c.channel === 'conversations:save')?.args[0] as Conversation
    expect(saved.adapters).toEqual([{ id: 'ad1.gguf', scale: 0.6 }])
  })

  it('Continue with other adapters loaded writes them out at 0', async () => {
    const withAdapters: CompareCandidate = { ...cand('tuned', 'n.gguf', 0.5), adapters: [{ id: 'ad1.gguf', scale: 0.6 }] }
    const loaded = { ...instance('n.gguf', 'i-n'), adapters: [{ id: 'ad1.gguf', scale: 1 }, { id: 'ad2.gguf', scale: 1 }] } as unknown as LoadedInstance
    models.useModels.setState({ scanned: true, adapters: [{ id: 'ad1.gguf' }, { id: 'ad2.gguf' }] as never, instances: [loaded, instance('m.gguf', 'i-m')] })
    await store.useCompare.getState().create({ blind: false, a: withAdapters, b: cand('plain', 'm.gguf', 0.5) }, 'hi')
    await store.useCompare.getState().continueWith('a')
    const saved = calls.find((c) => c.channel === 'conversations:save')?.args[0] as Conversation
    expect(saved.adapters).toEqual([{ id: 'ad1.gguf', scale: 0.6 }, { id: 'ad2.gguf', scale: 0 }])
    expect(calls.some((c) => c.channel === 'instances:load')).toBe(false)
  })

  it('Continue is refused in a blind session until every turn is voted or skipped', async () => {
    vi.spyOn(Math, 'random').mockReturnValue(0.1)
    await store.useCompare.getState().create({ blind: true, a: cand('cold', 'm.gguf', 0.1), b: cand('hot', 'm.gguf', 1.4) }, 'one')
    await store.useCompare.getState().send('two')
    const [t1, t2] = sessionNow().turns
    store.useCompare.getState().vote(t2.id, 'skip')
    await store.useCompare.getState().continueWith('a')
    expect(calls.some((c) => c.channel === 'conversations:save')).toBe(false)
    store.useCompare.getState().vote(t1.id, 'a')
    await store.useCompare.getState().continueWith('a')
    expect(calls.some((c) => c.channel === 'conversations:save')).toBe(true)
    vi.restoreAllMocks()
  })

  it('a blind turn of one model runs the sides in column order and shows nothing per column until both are done; a quiet reload for adapters is fine', async () => {
    vi.spyOn(Math, 'random').mockReturnValue(0.1)
    const seen: { a: string; b: string; notes: number }[] = []
    const wrapped = onChatStart
    onChatStart = (req) => {
      const t = sessionNow().turns[0]
      seen.push({ a: t.a.status + t.a.text, b: t.b.status + t.b.text, notes: Object.keys(store.useCompare.getState().notes).length })
      wrapped(req)
    }
    await store.useCompare.getState().create({ blind: true, a: cand('cold', 'm.gguf', 0.1), b: cand('hot', 'm.gguf', 1.4) }, 'hi')
    vi.restoreAllMocks()
    const t = sessionNow().turns[0]
    expect(t.a).toMatchObject({ status: 'done', text: 'm.gguf@0.1' })
    expect(t.b).toMatchObject({ status: 'done', text: 'm.gguf@1.4' })
    expect(seen).toEqual([{ a: 'pending', b: 'pending', notes: 0 }, { a: 'pending', b: 'pending', notes: 0 }])
    // flip: column A is candidate b (hot), so it answered first.
    expect(calls.filter((c) => c.channel === 'chat:start').map((c) => (c.args[0] as ChatRequest).sampling.temperature)).toEqual([1.4, 0.1])
    // The same model reloaded for an adapter in a blind turn is allowed, and a failing load is not toasted.
    toastError.mockClear()
    models.useModels.setState({ scanned: true, adapters: [{ id: 'ad.gguf' }] as never })
    const tuned: CompareCandidate = { ...cand('tuned', 'm.gguf', 0.5), adapters: [{ id: 'ad.gguf', scale: 1 }] }
    onLoad = () => { throw new Error('m.gguf could not start') }
    await store.useCompare.getState().create({ blind: true, a: tuned, b: cand('plain', 'm.gguf', 0.5) }, 'again')
    expect(toastError).not.toHaveBeenCalled()
    expect(store.useCompare.getState().entries[0]).toMatchObject({ ok: true })
  })

  it('a blind compare of two different models runs no load: both must be loaded first, with the adapters each needs', async () => {
    await store.useCompare.getState().create({ blind: true, a: cand('m', 'm.gguf', 0.7), b: cand('n', 'n.gguf', 0.7) }, 'hi')
    expect(toastError).toHaveBeenCalledWith(store.BLIND_LOAD_FIRST)
    expect(lock.taken).toHaveLength(0)
    expect(calls.some((c) => c.channel === 'instances:ensure' || c.channel === 'instances:load')).toBe(false)
    expect(store.useCompare.getState().entries).toEqual([])
    // A loaded model without the adapter its candidate needs counts as not loaded.
    toastError.mockClear()
    models.useModels.setState({ instances: [instance('m.gguf', 'i-m'), instance('n.gguf', 'i-n')] })
    await store.useCompare.getState().create({ blind: true, a: { ...cand('m', 'm.gguf', 0.7), adapters: [{ id: 'x.gguf', scale: 1 }] }, b: cand('n', 'n.gguf', 0.7) }, 'hi')
    expect(toastError).toHaveBeenCalledWith(store.BLIND_LOAD_FIRST)
    // Both loaded: it runs, and not at the same time (always one after the other, in column order).
    toastError.mockClear()
    vi.spyOn(Math, 'random').mockReturnValue(0.1)
    const pending: ChatRequest[] = []
    onChatStart = (req) => { pending.push(req) }
    const run = store.useCompare.getState().create({ blind: true, a: cand('m', 'm.gguf', 0.7), b: cand('n', 'n.gguf', 0.7) }, 'hi')
    await waitFor(() => pending.length === 1)
    await new Promise((r) => setTimeout(r, 30))
    expect(pending).toHaveLength(1)
    expect(pending[0].modelId).toBe('n.gguf')
    emit({ type: 'done', requestId: pending[0].requestId, stats: { stopReason: 'stop' } })
    await waitFor(() => pending.length === 2)
    expect(pending[1].modelId).toBe('m.gguf')
    emit({ type: 'done', requestId: pending[1].requestId, stats: { stopReason: 'stop' } })
    await run
    vi.restoreAllMocks()
    expect(sessionNow().turns[0].a.status).toBe('done')
    expect(calls.some((c) => c.channel === 'instances:ensure' || c.channel === 'instances:load')).toBe(false)
  })

  it('a stop keeps the gate while the load call is still pending; a load that then succeeds is unloaded, and only then is the gate given back', async () => {
    store.cancelWait.ms = 200
    const tuned: CompareCandidate = { ...cand('tuned', 'n.gguf', 0.5), adapters: [{ id: 'ad.gguf', scale: 1 }] }
    models.useModels.setState({ scanned: true, adapters: [{ id: 'ad.gguf' }] as never, instances: [instance('m.gguf', 'i-m')] })
    let finishLoad: (v: unknown) => void = () => undefined
    onLoad = () => new Promise((res) => (finishLoad = res))
    const run = store.useCompare.getState().create({ blind: false, a: cand('m', 'm.gguf', 0.7), b: tuned }, 'hi')
    await waitFor(() => calls.some((c) => c.channel === 'instances:load'))
    store.useCompare.getState().stop()
    // Well past the cancel bound: the pending load still holds the gate, and the view is told why.
    await new Promise((r) => setTimeout(r, 500))
    expect(lock.gate.heldBy()).toMatch(/^compare:/)
    expect(store.useCompare.getState().running).toBe(true)
    expect(store.useCompare.getState().stoppingLoad).toBe(true)
    finishLoad({ ...instance('n.gguf', 'i-made'), adapters: [{ id: 'ad.gguf', scale: 1 }] })
    await run
    expect(calls.find((c) => c.channel === 'instances:unload')?.args).toEqual(['i-made', 'gate-token-1'])
    expect(lock.gate.heldBy()).toBeNull()
    expect(store.useCompare.getState().running).toBe(false)
    expect(store.useCompare.getState().stoppingLoad).toBe(false)
  })

  it('blind, two different models: if one model goes away mid-turn, the other side still answers', async () => {
    models.useModels.setState({ instances: [instance('m.gguf', 'i-m'), instance('n.gguf', 'i-n')] })
    vi.spyOn(Math, 'random').mockReturnValue(0.9)
    const wrapped = onChatStart
    onChatStart = (req) => {
      // Model n disappears once the first side (column order: a, m) is answering.
      models.useModels.setState({ instances: [instance('m.gguf', 'i-m')] })
      wrapped(req)
    }
    await store.useCompare.getState().create({ blind: true, a: cand('m', 'm.gguf', 0.7), b: cand('n', 'n.gguf', 0.7) }, 'hi')
    vi.restoreAllMocks()
    const t = sessionNow().turns[0]
    expect(t.a).toMatchObject({ status: 'done', text: 'm.gguf@0.7' })
    expect(t.b.status).toBe('failed')
    expect(calls.some((c) => c.channel === 'instances:ensure' || c.channel === 'instances:load')).toBe(false)
  })

  it('a refused follow-up keeps its text: send says whether the turn ran', async () => {
    await store.useCompare.getState().create({ blind: false, a: cand('c', 'm.gguf', 0.1), b: cand('h', 'm.gguf', 1.4) }, 'hi')
    const other = lock.gate.take('adventure:1') as () => void
    expect(await store.useCompare.getState().send('typed')).toBe(false)
    expect(sessionNow().turns).toHaveLength(1)
    other()
    // A blind compare whose models were unloaded is refused before the gate: also false.
    models.useModels.setState({ instances: [instance('m.gguf', 'i-m'), instance('n.gguf', 'i-n')] })
    await store.useCompare.getState().create({ blind: true, a: cand('m', 'm.gguf', 0.7), b: cand('n', 'n.gguf', 0.7) }, 'blind')
    models.useModels.setState({ instances: [] })
    store.useCompare.getState().open(store.useCompare.getState().entries.find((e) => e.ok && e.session.blind)?.ok ? (sessionNow().id) : null)
    expect(await store.useCompare.getState().send('again')).toBe(false)
    models.useModels.setState({ instances: [instance('m.gguf', 'i-m')] })
    store.useCompare.getState().open(sessionNow().id)
    await store.useCompare.getState().create({ blind: false, a: cand('c', 'm.gguf', 0.1), b: cand('h', 'm.gguf', 1.4) }, 'again')
    expect(await store.useCompare.getState().send('ok')).toBe(true)
  })

  it('a reload that would pass the adapter cap with 16 already loaded carries exactly the needed adapters', async () => {
    const loaded = Array.from({ length: 16 }, (_, i) => ({ id: `old${i}.gguf`, scale: 1 }))
    const tuned: CompareCandidate = { ...cand('tuned', 'm.gguf', 0.5), adapters: [{ id: 'new.gguf', scale: 0.7 }] }
    models.useModels.setState({ scanned: true, adapters: [{ id: 'new.gguf' }, ...loaded] as never, instances: [{ ...instance('m.gguf', 'i-m'), adapters: loaded, config: {} } as unknown as LoadedInstance] })
    onLoad = (args) => {
      const cfg = args[1] as { adapters: { id: string; scale: number }[] }
      const inst = { ...instance('m.gguf', 'i-new'), adapters: cfg.adapters, config: cfg } as unknown as LoadedInstance
      models.useModels.setState({ instances: [inst] })
      return inst
    }
    await store.useCompare.getState().create({ blind: false, a: tuned, b: cand('plain', 'm.gguf', 0.9) }, 'hi')
    const load = calls.find((c) => c.channel === 'instances:load')
    expect((load?.args[1] as { adapters: unknown }).adapters).toEqual([{ id: 'new.gguf', scale: 0.7 }])
    expect(sessionNow().turns[0].a.status).toBe('done')
  })

  it('a blind session loads every adapter at strength 0, so no candidate strength shows as the loaded default', async () => {
    const a: CompareCandidate = { ...cand('x', 'n.gguf', 0.5), adapters: [{ id: 'ad1.gguf', scale: 0.6 }] }
    const b: CompareCandidate = { ...cand('y', 'n.gguf', 0.5), adapters: [{ id: 'ad2.gguf', scale: 0.9 }] }
    models.useModels.setState({ scanned: true, adapters: [{ id: 'ad1.gguf' }, { id: 'ad2.gguf' }] as never, instances: [] })
    onLoad = (args) => {
      const cfg = args[1] as { adapters: { id: string; scale: number }[] }
      const inst = { ...instance('n.gguf', 'i-n'), adapters: cfg.adapters, config: cfg } as unknown as LoadedInstance
      models.useModels.setState({ instances: [inst] })
      return inst
    }
    await store.useCompare.getState().create({ blind: true, a, b }, 'hi')
    const load = calls.find((c) => c.channel === 'instances:load')
    expect((load?.args[1] as { adapters: unknown }).adapters).toEqual([{ id: 'ad1.gguf', scale: 0 }, { id: 'ad2.gguf', scale: 0 }])
    // The requests still carry each candidate's real strengths.
    const reqs = calls.filter((c) => c.channel === 'chat:start').map((c) => (c.args[0] as ChatRequest).adapters)
    expect(reqs).toHaveLength(2)
    expect(JSON.stringify(reqs)).toContain('0.6')
    expect(JSON.stringify(reqs)).toContain('0.9')
  })

  it('an adapter that does not load with the other candidate\'s still lets the healthy side answer', async () => {
    const bad: CompareCandidate = { ...cand('bad', 'm.gguf', 0.5), adapters: [{ id: 'bad.gguf', scale: 1 }] }
    models.useModels.setState({ scanned: true, adapters: [{ id: 'bad.gguf' }] as never, instances: [] })
    onLoad = (args) => {
      const cfg = args[1] as { adapters: { id: string }[] }
      if (cfg.adapters.some((x) => x.id === 'bad.gguf')) throw new Error('adapter does not fit this model')
      return null
    }
    onEnsure = (args) => {
      const inst = instance(args[0] as string, 'i-ok')
      models.useModels.setState({ instances: [inst] })
      return inst
    }
    await store.useCompare.getState().create({ blind: false, a: bad, b: cand('plain', 'm.gguf', 0.9) }, 'hi')
    const t = sessionNow().turns[0]
    expect(t.a.status).toBe('failed')
    expect(t.b).toMatchObject({ status: 'done', text: 'm.gguf@0.9' })
  })

  it('the turn stays running (Send off) until its final save has answered', async () => {
    let release: () => void = () => undefined
    saveHold = new Promise<void>((r) => (release = r))
    const run = store.useCompare.getState().create({ blind: false, a: cand('c', 'm.gguf', 0.1), b: cand('h', 'm.gguf', 1.4) }, 'hi')
    await waitFor(() => calls.some((c) => c.channel === 'compare:save'))
    await new Promise((r) => setTimeout(r, 30))
    expect(store.useCompare.getState().running).toBe(true)
    expect(flag.compareRunning()).toBe(true)
    release()
    await run
    expect(store.useCompare.getState().running).toBe(false)
    expect(flag.compareRunning()).toBe(false)
  })

  it('a new compare the gate refused keeps no session and hands back its setup, first prompt and the refusal sentence', async () => {
    const other = lock.gate.take('adventure:1') as () => void
    const setup = { blind: true, a: { ...cand('one', 'm.gguf', 0.3), adapters: [{ id: 'ad.gguf', scale: 0.5 }], systemPrompt: 'be brief' }, b: cand('two', 'm.gguf', 1.2) }
    await store.useCompare.getState().create(setup, 'my first prompt')
    other()
    const st = store.useCompare.getState()
    expect(st.entries).toEqual([])
    expect(st.openId).toBeNull()
    expect(st.refusedSetup).toMatchObject({ setup, prompt: 'my first prompt' })
    expect(st.refusedSetup?.message).toMatch(/Wait for it to finish first/)
    st.dismissRefusal()
    expect(store.useCompare.getState().refusedSetup).toBeNull()
  })
})

describe('a compare that could not be saved', () => {
  it('is saved again as it is by then, and a later failure is reported again', async () => {
    const failed = (): string[] => toastError.mock.calls.map((c) => String(c[0])).filter((t) => t.startsWith('Could not save the compare'))
    const a = cand('cold', 'm.gguf', 0.1), b = cand('hot', 'm.gguf', 1.4)
    saveError = 'ENOSPC: no space left on device'
    await store.useCompare.getState().create({ blind: false, a, b }, 'one')
    await store.useCompare.getState().create({ blind: false, a, b }, 'two')
    expect(failed()).toEqual(['Could not save the compare: ENOSPC: no space left on device It is tried again.'])
    const ids = store.sessionsOf(store.useCompare.getState().entries).map((s) => s.id)
    expect(ids).toHaveLength(2)

    // The disk is fine again: both are written without a further change, as they are in memory now.
    saveError = null
    calls = []
    await new Promise((r) => setTimeout(r, 5500))
    expect(saves().map((s) => s.id).sort()).toEqual([...ids].sort())
    for (const s of saves()) expect(s).toBe(store.sessionsOf(store.useCompare.getState().entries).find((x) => x.id === s.id))
    // Nothing waits any more, so nothing is written again.
    calls = []
    await new Promise((r) => setTimeout(r, 5500))
    expect(saves()).toHaveLength(0)

    // A new failure is a new message.
    saveError = 'EBUSY'
    await store.useCompare.getState().create({ blind: false, a, b }, 'three')
    expect(failed()).toHaveLength(2)
  })
})
