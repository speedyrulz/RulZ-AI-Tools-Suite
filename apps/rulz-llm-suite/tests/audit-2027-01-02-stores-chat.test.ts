/// <reference lib="dom" />
// The chat store: saves while a reply streams, failed saves, branches and token counts. Fake IPC as in reply-versions-store.test.ts.
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { DEFAULT_SAMPLING } from '@shared/defaults'
import type { ChatMessage, ChatRequest, Conversation, LoadedInstance, ModelEntry, StreamEvent } from '@shared/types'
import { gateFake, type GateFake } from './helpers/gateFake'

const h = vi.hoisted(() => ({ toast: Object.assign(vi.fn(), { error: vi.fn(), message: vi.fn(), success: vi.fn(), warning: vi.fn() }) }))
vi.mock('sonner', () => ({ toast: h.toast }))

const listeners = new Map<string, ((p: unknown) => void)[]>()
const emit = (channel: string, p: unknown): void => (listeners.get(channel) ?? []).forEach((fn) => fn(p))
const event = (e: StreamEvent): void => emit('chat:event', e)
let lock: GateFake
let started: ChatRequest[] = []
let saved: Conversation[] = []
let saveGate: Promise<void> | null = null
let saveError: string | null = null
let exported: unknown[] = []
/** What chat:flushDone said could not be saved. */
let flushed: string[][] = []
/** What is on disk, by chat id. */
const disk = new Map<string, Conversation>()
const counts: ((n: number) => void)[] = []

vi.stubGlobal('localStorage', { getItem: () => null, setItem: () => undefined, removeItem: () => undefined })
vi.stubGlobal('window', {
  matchMedia: () => ({ matches: false, addEventListener: () => undefined }),
  rulz: {
    invoke: async (channel: string, ...args: unknown[]) => {
      const g = lock.handle(channel, args)
      if (g) return g.value
      if (channel === 'chat:start') started.push(args[0] as ChatRequest)
      if (channel === 'conversations:save') {
        const c = args[0] as Conversation
        saved.push(c)
        if (saveGate) await saveGate
        if (saveError) throw new Error(saveError)
        disk.set(c.id, c)
        return { id: c.id, title: c.title, folder: null, pinned: false, updatedAt: c.updatedAt, messageCount: c.messages.length, modelId: c.modelId }
      }
      if (channel === 'conversations:list' || channel === 'folders:list' || channel === 'presets:list' || channel === 're:poolChats') return []
      if (channel === 'chat:countTokens') return new Promise((r) => counts.push(r))
      if (channel.startsWith('chatExport:')) exported.push(args[0])
      if (channel === 'chat:flushDone') flushed.push(args[0] as string[])
      if (channel === 'conversations:get') return structuredClone(disk.get(args[0] as string) ?? chat(args[0] as string))
      if (channel === 'models:modeDefaults') return {}
      return null
    },
    on: (channel: string, fn: (p: unknown) => void) => {
      listeners.set(channel, [...(listeners.get(channel) ?? []), fn])
      return () => undefined
    }
  }
})

const chat = (id: string): Conversation =>
  ({ id, title: id, folder: null, pinned: false, createdAt: 1, updatedAt: 1, modelId: 'm1', systemPrompt: 'old prompt', sampling: { ...DEFAULT_SAMPLING }, presetId: null, messages: [] }) as unknown as Conversation
const pause = (ms: number): Promise<unknown> => vi.advanceTimersByTimeAsync(ms)
const waitFor = async (test: () => boolean): Promise<void> => {
  for (let i = 0; i < 1000 && !test(); i++) await pause(5)
  expect(test()).toBe(true)
}

let useChat: typeof import('../src/renderer/src/stores/chat').useChat

beforeEach(async () => {
  vi.useFakeTimers()
  vi.resetModules()
  vi.clearAllMocks()
  saveError = null
  flushed = []
  disk.clear()
  listeners.clear()
  started = []
  saved = []
  saveGate = null
  counts.length = 0
  lock = gateFake(1, (s) => emit('gate:changed', s))
  ;({ useChat } = await import('../src/renderer/src/stores/chat'))
  const { useModels } = await import('../src/renderer/src/stores/models')
  await useChat.getState().init()
  useModels.setState({
    models: [{ id: 'm1', name: 'm1', files: [], info: null }] as unknown as ModelEntry[],
    activeModelId: 'm1',
    instances: [{ instanceId: 'i1', modelId: 'm1', modelName: 'm1', status: 'ready', adapters: [], config: {} }] as unknown as LoadedInstance[]
  })
})

afterEach(() => vi.useRealTimers())

const delta = (content: string): void => event({ type: 'delta', requestId: started.at(-1)!.requestId, content } as StreamEvent)
const withPair = (id: string): Conversation => ({
  ...chat(id),
  messages: [
    { id: 'u', role: 'user', content: 'q', createdAt: 1 },
    { id: 'b', role: 'assistant', content: 'a', createdAt: 2 }
  ]
})

describe('saves while a reply is written', () => {
  const start = async (c = withPair('A')): Promise<void> => {
    useChat.setState({ current: c })
    await useChat.getState().send('next', [])
    await waitFor(() => started.length === 1)
  }
  const reply = (c: Conversation | undefined): ChatMessage | undefined => c?.messages.find((m) => m.id === useChat.getState().generation?.messageId)

  it('an edit of the chat is saved before the reply ends', async () => {
    await start()
    delta('partial')
    useChat.getState().mutateCurrent((c) => ({ ...c, systemPrompt: 'EDITED' }))
    await pause(2500)
    expect(saved.at(-1)).toMatchObject({ systemPrompt: 'EDITED' })
  })

  it('a long reply is saved now and then, as a reply that was cut off', async () => {
    await start()
    const before = saved.length
    for (let i = 0; i < 100; i++) {
      delta(`word${i} `)
      await pause(100)
    }
    // Ten seconds: not once per update.
    expect(saved.length - before).toBeGreaterThanOrEqual(3)
    expect(saved.length - before).toBeLessThanOrEqual(5)
    expect(reply(saved.at(-1))).toMatchObject({ stats: { stopReason: 'stopped' } })
    expect(reply(saved.at(-1))!.content).toContain('word70')
    expect(reply(useChat.getState().genConversation!)!.stats).toBeUndefined()
  })

  it('the finished reply is the last copy saved, also when an earlier save is slow', async () => {
    await start()
    let free!: () => void
    delta('half')
    saveGate = new Promise((r) => (free = r))
    await pause(2200)
    expect(reply(saved.at(-1))!.content).toBe('half')
    delta(' and whole')
    event({ type: 'done', requestId: started[0].requestId, stats: { stopReason: 'stop' } } as StreamEvent)
    free()
    saveGate = null
    await pause(10_000)
    expect(disk.get('A')!.messages.at(-1)).toMatchObject({ content: 'half and whole', stats: { stopReason: 'stop' } })
  })

  it('a reply without text yet is left out, and what it replaces stays waiting', async () => {
    useChat.setState({ current: withPair('A') })
    await useChat.getState().regenerate('b')
    await waitFor(() => started.length === 1)
    useChat.getState().mutateCurrent((c) => ({ ...c, systemPrompt: 'EDITED' }))
    await pause(2500)
    expect(saved.at(-1)).toMatchObject({ systemPrompt: 'EDITED', pendingReplaced: { afterId: 'u', replies: [{ content: 'a' }] } })
    expect(saved.at(-1)!.messages.map((m) => m.id)).toEqual(['u'])
  })

  it('a continued reply without new text is saved as it was', async () => {
    const c = withPair('A')
    c.messages[1] = { ...c.messages[1], error: 'The server stopped.' }
    useChat.setState({ current: c })
    await useChat.getState().continueMessage('b')
    await waitFor(() => started.length === 1)
    useChat.getState().mutateCurrent((x) => ({ ...x, systemPrompt: 'EDITED' }))
    await pause(2500)
    expect(saved.at(-1)).toMatchObject({ systemPrompt: 'EDITED', messages: [{}, { id: 'b', content: 'a', error: 'The server stopped.' }] })
  })

  it('a closing window saves what it has so far and says so', async () => {
    await start()
    delta('partial')
    emit('chat:flush', undefined)
    await waitFor(() => flushed.length === 1)
    expect(flushed).toEqual([[]])
    expect(disk.get('A')!.messages.at(-1)!.content).toBe('partial')
  })
})

describe('chats and a disk that fails', () => {
  it('a change is tried again until it is saved, with one message', async () => {
    useChat.setState({ current: withPair('A') })
    saveError = 'EBUSY: file is locked'
    useChat.getState().rateMessage('b', 'up')
    await pause(11_000)
    expect(saved).toHaveLength(3)
    expect(h.toast.error).toHaveBeenCalledTimes(1)
    await useChat.getState().open('B')
    // Opened again before it could be saved: the change is still there.
    await useChat.getState().open('A')
    expect(useChat.getState().current!.messages[1].rating).toBe('up')
    await useChat.getState().open('B')
    saveError = null
    await pause(6000)
    expect(disk.get('A')!.messages[1].rating).toBe('up')
    const tries = saved.length
    await pause(20_000)
    expect(saved).toHaveLength(tries)
  })

  it('a newer change replaces the one that waits', async () => {
    useChat.setState({ current: withPair('A') })
    saveError = 'disk full'
    useChat.getState().mutateCurrent((c) => ({ ...c, systemPrompt: 'one' }))
    await pause(700)
    saveError = null
    useChat.getState().mutateCurrent((c) => ({ ...c, systemPrompt: 'two' }))
    await pause(10_000)
    expect(saved.map((c) => c.systemPrompt)).toEqual(['one', 'two'])
  })

  it('a closing window names the chats that could not be saved', async () => {
    useChat.setState({ current: withPair('A') })
    useChat.getState().mutateCurrent((c) => ({ ...c, title: 'My chat' }))
    saveError = 'disk full'
    emit('chat:flush', undefined)
    await waitFor(() => flushed.length === 1)
    expect(flushed).toEqual([['My chat']])
  })

  it('an export stops only for a chat of its own that cannot be saved, and names it', async () => {
    useChat.setState({ current: { ...withPair('Broken'), folder: 'A' } })
    saveError = 'disk full'
    useChat.getState().mutateCurrent((c) => ({ ...c, systemPrompt: 'new' }))
    await pause(2000)
    h.toast.error.mockClear()
    exported = []
    await useChat.getState().exportChats({ type: 'chat', id: 'Other' }, 'markdown')
    await useChat.getState().exportChats({ type: 'folder', folder: 'B' }, 'markdown')
    expect(exported).toHaveLength(2)
    expect(h.toast.error).not.toHaveBeenCalled()
    for (const scope of [{ type: 'chat', id: 'Broken' }, { type: 'folder', folder: 'A' }, { type: 'all' }] as const) await useChat.getState().exportTraining(scope)
    expect(exported).toHaveLength(2)
    expect(h.toast.error).toHaveBeenLastCalledWith(expect.stringMatching(/"Broken" could not be saved.*export was stopped/))
  })

  it('a branch that could not be saved is opened without a success message', async () => {
    useChat.setState({ current: withPair('A') })
    saveError = 'disk full'
    await useChat.getState().branchFrom('b')
    expect(useChat.getState().current!.title).toBe('A (branch)')
    expect(h.toast.success).not.toHaveBeenCalled()
    saveError = null
    await pause(6000)
    expect([...disk.values()].map((c) => c.title)).toContain('A (branch)')
  })
})

describe('chats opened and counted out of order', () => {
  it('a chat opened while a branch is being saved stays open', async () => {
    useChat.setState({ current: withPair('A') })
    let free!: () => void
    saveGate = new Promise((r) => (free = r))
    const branching = useChat.getState().branchFrom('b')
    await useChat.getState().open('B')
    expect(useChat.getState().current?.id).toBe('B')
    free()
    await branching
    expect(useChat.getState().current?.id).toBe('B')
  })

  it('a message sent while "continue from this token" saves its branch is the only reply running', async () => {
    const c = withPair('A')
    c.messages[1] = { ...c.messages[1], content: 'a', tokenProbs: [{ t: 'a', p: 0.6, alts: [{ t: 'z', p: 0.4 }] }] } as unknown as ChatMessage
    useChat.setState({ current: c })
    let free!: () => void
    saveGate = new Promise((r) => (free = r))
    const going = useChat.getState().continueFromPick('b', 0, { t: 'z', p: 0.4 })
    await pause(5)
    expect(saved).toHaveLength(1)
    void useChat.getState().send('typed meanwhile', [])
    free()
    saveGate = null
    void going
    await pause(300)
    expect(started.length).toBe(1)
  })

  it('a slow older token count does not replace the newer one', async () => {
    useChat.setState({ current: withPair('A') })
    useChat.getState().refreshTokenCount()
    await waitFor(() => counts.length === 1)
    useChat.getState().refreshTokenCount()
    await waitFor(() => counts.length === 2)
    counts[1](50)
    await pause(5)
    counts[0](9000)
    await pause(5)
    expect(useChat.getState().tokenCount).toBe(50)
  })
})
