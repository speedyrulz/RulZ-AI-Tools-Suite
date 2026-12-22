/// <reference lib="dom" />
// The chat store with the real model gate behind a fake IPC: edits made while a message waits for the model, a note queued
// in another chat, and a note sent just as the reply ends by calling a tool.
import { beforeEach, describe, expect, it, vi } from 'vitest'
import { DEFAULT_SAMPLING } from '@shared/defaults'
import type { ChatRequest, Conversation, LoadedInstance, ModelEntry, StreamEvent } from '@shared/types'
import { gateFake, type GateFake } from './helpers/gateFake'

vi.mock('sonner', () => ({ toast: Object.assign(vi.fn(), { error: vi.fn(), message: vi.fn(), success: vi.fn(), warning: vi.fn() }) }))

const listeners = new Map<string, ((p: unknown) => void)[]>()
const emit = (channel: string, p: unknown): void => (listeners.get(channel) ?? []).forEach((fn) => fn(p))
const event = (e: StreamEvent): void => emit('chat:event', e)
let lock: GateFake
let started: ChatRequest[] = []
let aborted: string[] = []
let saved: Conversation[] = []
let released: string[] = []

vi.stubGlobal('localStorage', { getItem: () => null, setItem: () => undefined, removeItem: () => undefined })
vi.stubGlobal('window', {
  matchMedia: () => ({ matches: false, addEventListener: () => undefined }),
  rulz: {
    invoke: async (channel: string, ...args: unknown[]) => {
      const g = lock.handle(channel, args)
      if (g) return g.value
      if (channel === 'chat:start') started.push(args[0] as ChatRequest)
      if (channel === 'chat:abort') aborted.push(args[0] as string)
      if (channel === 'chat:releaseTurn') released.push(args[0] as string)
      if (channel === 'mcp:callTool') return { content: 'tool result', isError: false }
      if (channel === 'conversations:save') {
        const c = args[0] as Conversation
        saved.push(c)
        return { id: c.id, title: c.title, folder: null, pinned: false, updatedAt: c.updatedAt, messageCount: c.messages.length, modelId: c.modelId }
      }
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

const chat = (id: string): Conversation =>
  ({ id, title: id, folder: null, pinned: false, createdAt: 1, updatedAt: 1, modelId: 'm1', systemPrompt: 'old prompt', sampling: { ...DEFAULT_SAMPLING }, presetId: null, messages: [] }) as unknown as Conversation
const waitFor = (test: () => boolean): Promise<void> => vi.waitFor(() => expect(test()).toBe(true), { timeout: 5000, interval: 5 })
const stats = (stopReason: string) => ({ tokensPerSecond: 1, predictedTokens: 1, stopReason }) as never

let useChat: typeof import('../src/renderer/src/stores/chat').useChat

beforeEach(async () => {
  vi.resetModules()
  listeners.clear()
  started = []
  aborted = []
  saved = []
  released = []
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

describe('chat turns', () => {
  it('keeps chat settings changed while the message waits for a model load to end', async () => {
    const endLoad = lock.gate.take('load:m1') as () => void
    useChat.setState({ current: chat('A') })
    const sending = useChat.getState().send('hello', [])
    await waitFor(() => useChat.getState().autoLoadingModelId === 'm1')
    useChat.getState().mutateCurrent((c) => ({ ...c, title: 'My title', systemPrompt: 'new prompt' }))
    endLoad()
    await waitFor(() => started.length === 1)
    await sending
    expect(started[0].messages[0]).toMatchObject({ role: 'system', content: expect.stringContaining('new prompt') })
    expect(useChat.getState().current?.title).toBe('My title')
    expect(saved.at(-1)?.title).toBe('My title')
  })

  it('keeps the message and the edits when the chat is left during the wait', async () => {
    const endLoad = lock.gate.take('load:m1') as () => void
    useChat.setState({ current: chat('A') })
    const sending = useChat.getState().send('hello', [])
    await waitFor(() => useChat.getState().autoLoadingModelId === 'm1')
    useChat.getState().mutateCurrent((c) => ({ ...c, systemPrompt: 'new prompt' }))
    useChat.setState({ current: chat('B') })
    await useChat.getState().open('A')
    expect(useChat.getState().current?.messages.map((m) => m.content)).toEqual(['hello'])
    useChat.setState({ current: chat('B') })
    endLoad()
    await sending
    expect(started).toHaveLength(1)
    expect(started[0].messages.map((m) => m.role)).toEqual(['system', 'user'])
    expect(started[0].messages[0]).toMatchObject({ content: expect.stringContaining('new prompt') })
    expect(useChat.getState().current?.id).toBe('B')
  })

  it('keeps edits when the wait is stopped, and does not answer a message deleted during it', async () => {
    const endLoad = lock.gate.take('load:m1') as () => void
    useChat.setState({ current: chat('A') })
    const stopped = useChat.getState().send('hello', [])
    await waitFor(() => useChat.getState().autoLoadingModelId === 'm1')
    useChat.getState().mutateCurrent((c) => ({ ...c, title: 'My title' }))
    useChat.getState().stop()
    await stopped
    expect(saved.at(-1)).toMatchObject({ title: 'My title', messages: [{ content: 'hello' }] })
    const second = useChat.getState().send('again', [])
    await waitFor(() => useChat.getState().autoLoadingModelId === 'm1')
    useChat.getState().deleteMessage(useChat.getState().current!.messages.at(-1)!.id)
    endLoad()
    await second
    expect(started).toHaveLength(0)
    expect(useChat.getState().current?.messages.map((m) => m.content)).toEqual(['hello'])
    await waitFor(() => lock.gate.heldBy() === null)
  })

  it('does not lose a queued note when Send now is pressed while another chat replies', async () => {
    useChat.setState({ current: chat('B') })
    await useChat.getState().send('hello', [])
    expect(useChat.getState().generation?.conversationId).toBe('B')
    useChat.setState({ current: chat('A'), queued: [{ id: 'q1', conversationId: 'A', text: 'my note', attachments: [] }] })
    useChat.getState().sendQueued('q1')
    expect(useChat.getState().queued.map((q) => q.text)).toEqual(['my note'])
    // Once the other reply has ended the note goes out.
    event({ type: 'done', requestId: started[0].requestId, stats: stats('stop') })
    useChat.getState().sendQueued('q1')
    await waitFor(() => started.length === 2)
    expect(useChat.getState().queued).toEqual([])
    expect(started[1].messages.at(-1)?.content).toContain('my note')
  })

  it('keeps a queued note while a benchmark refuses new replies', async () => {
    const { useBench } = await import('../src/renderer/src/stores/bench')
    useChat.setState({ current: chat('A') })
    await useChat.getState().send('hello', [])
    useChat.getState().queueNote('my note', [])
    useBench.setState({ starting: true })
    event({ type: 'done', requestId: started[0].requestId, stats: stats('stop') })
    expect(useChat.getState().queued.map((q) => q.text)).toEqual(['my note'])
    useChat.getState().sendQueued(useChat.getState().queued[0].id)
    expect(useChat.getState().queued.map((q) => q.text)).toEqual(['my note'])
  })

  it('does not lose a note sent just as the reply ends by calling a tool', async () => {
    useChat.setState({ current: chat('A') })
    await useChat.getState().send('hello', [])
    const first = started[0].requestId
    useChat.getState().sendNow('my note', [])
    expect(aborted).toEqual([first])
    // The reply had already ended in main: its last event was on the way when the note stopped it.
    event({ type: 'done', requestId: first, stats: stats('tool_calls'), toolCalls: [{ id: 'c1', type: 'function', function: { name: 'nope', arguments: '{}' } }] } as unknown as StreamEvent)
    await waitFor(() => started.length === 2)
    // The note is what the model answers next; the tool did not run, and main lets the model go for it.
    expect(started[1].messages.at(-1)).toMatchObject({ role: 'user', content: expect.stringContaining('my note') })
    expect(useChat.getState().current?.messages.some((m) => m.toolCalls?.length)).toBe(false)
    expect(released).toContain(first)
  })

  it('Stop pressed just as the reply ends runs no tool and sends no queued note', async () => {
    useChat.setState({ current: chat('A') })
    await useChat.getState().send('hello', [])
    const first = started[0].requestId
    useChat.getState().stop()
    event({ type: 'done', requestId: first, stats: stats('tool_calls'), toolCalls: [{ id: 'c1', type: 'function', function: { name: 'nope', arguments: '{}' } }] } as unknown as StreamEvent)
    expect(useChat.getState().generation).toBeNull()
    expect(useChat.getState().current?.messages.at(-1)?.toolCalls).toMatchObject([{ status: 'denied', result: 'Stopped by the user.' }])
    expect(released).toContain(first)
    await waitFor(() => lock.gate.heldBy() === null)
    expect(started).toHaveLength(1)
    // The same for a reply that ended without tools, with a note queued behind it.
    await useChat.getState().send('again', [])
    useChat.getState().queueNote('my note', [])
    useChat.getState().stop()
    event({ type: 'done', requestId: started[1].requestId, stats: stats('stop') })
    await waitFor(() => lock.gate.heldBy() === null)
    expect(started).toHaveLength(2)
    expect(useChat.getState().queued.map((q) => q.text)).toEqual(['my note'])
  })
})
