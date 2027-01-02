/// <reference lib="dom" />
// Regenerate, stop, error and Continue around a reply swapped for another version (restoreReply), with a fake IPC: no text is lost.
import { beforeEach, describe, expect, it, vi } from 'vitest'
import { DEFAULT_SAMPLING } from '@shared/defaults'
import type { ChatMessage, ChatRequest, Conversation, LoadedInstance, ModelEntry, ReplacedReply, StreamEvent } from '@shared/types'
import { gateFake, type GateFake } from './helpers/gateFake'

vi.mock('sonner', () => ({ toast: Object.assign(vi.fn(), { error: vi.fn(), message: vi.fn(), success: vi.fn(), warning: vi.fn() }) }))

const listeners = new Map<string, ((p: unknown) => void)[]>()
const emit = (channel: string, p: unknown): void => (listeners.get(channel) ?? []).forEach((fn) => fn(p))
const event = (e: StreamEvent): void => emit('chat:event', e)
let lock: GateFake
let started: ChatRequest[] = []
let saved: Conversation[] = []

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
  saved = []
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

const versions = (m: ChatMessage | undefined): string[] => (m?.replacedReplies ?? []).map((r) => r.content)
const last = (): ChatMessage => useChat.getState().current!.messages.at(-1)!
const twoVersions = (extra: Partial<ReplacedReply> = {}): Conversation => ({
  ...chat('A'),
  messages: [
    { id: 'u', role: 'user', content: 'q', createdAt: 1 },
    { id: 'b', role: 'assistant', content: 'second', createdAt: 20, replacedReplies: [{ id: 'a', content: 'first', createdAt: 10, ...extra }] }
  ]
})

describe('a swapped reply', () => {
  it('is what the model sees next, and a regenerate keeps every version, oldest first', async () => {
    useChat.setState({ current: twoVersions() })
    useChat.getState().restoreReply('b', 'a')
    await useChat.getState().regenerate('a')
    await waitFor(() => started.length === 1)
    // Saved without the empty new reply, the chat still has the versions: a crash now loses none.
    expect(saved.at(-1)?.messages.map((m) => m.id)).toEqual(['u'])
    expect(saved.at(-1)?.pendingReplaced).toMatchObject({ afterId: 'u', replies: [{ content: 'first' }, { content: 'second' }] })
    event({ type: 'delta', requestId: started[0].requestId, content: 'third' } as StreamEvent)
    event({ type: 'done', requestId: started[0].requestId, stats: stats('stop'), ragNote: 'The document search failed.' })
    expect(last()).toMatchObject({ content: 'third', ragNote: 'The document search failed.' })
    expect(versions(last())).toEqual(['first', 'second'])
    expect(saved.at(-1)).not.toHaveProperty('pendingReplaced')
    expect(versions(saved.at(-1)?.messages.at(-1))).toEqual(['first', 'second'])
    useChat.getState().restoreReply(last().id, 'a')
    await useChat.getState().send('next', [])
    await waitFor(() => started.length === 2)
    expect(started[1].messages.filter((m) => m.role === 'assistant').map((m) => m.content)).toEqual(['first'])
  })

  it('comes back after a regenerate that failed or was stopped, without the empty reply', async () => {
    for (const end of [{ type: 'error', error: 'boom' }, { type: 'done', stats: stats('stopped') }]) {
      const n = started.length
      useChat.setState({ current: twoVersions() })
      useChat.getState().restoreReply('b', 'a')
      await useChat.getState().regenerate('a')
      await waitFor(() => started.length === n + 1)
      event({ ...end, requestId: started[n].requestId } as StreamEvent)
      expect(last().content).toBe('')
      expect(versions(last())).toEqual(['first', 'second'])
      useChat.getState().restoreReply(last().id, 'b')
      expect(last()).toStrictEqual({ id: 'b', role: 'assistant', content: 'second', createdAt: 20, replacedReplies: [{ id: 'a', content: 'first', createdAt: 10 }] })
    }
  })

  it('that was cut off goes on with Continue like any stopped reply', async () => {
    useChat.setState({ current: twoVersions({ incomplete: true }) })
    useChat.getState().restoreReply('b', 'a')
    expect(last().stats).toEqual({ stopReason: 'stopped' })
    await useChat.getState().continueMessage('a')
    await waitFor(() => started.length === 1)
    expect(started[0].messages.at(-1)).toMatchObject({ role: 'assistant', content: 'first' })
    event({ type: 'delta', requestId: started[0].requestId, content: ' and the rest' } as StreamEvent)
    event({ type: 'done', requestId: started[0].requestId, stats: stats('stop') })
    expect(last()).toMatchObject({ id: 'a', content: 'first and the rest', stats: { stopReason: 'stop' } })
    expect(versions(last())).toEqual(['second'])
    // Finished now, so it is a complete version when it is swapped away.
    useChat.getState().restoreReply('a', 'b')
    expect(last().replacedReplies?.[0]).not.toHaveProperty('incomplete')
  })

  it('that is edited keeps the edit and the model\'s own text through a swap away and back', async () => {
    useChat.setState({ current: twoVersions() })
    useChat.getState().restoreReply('b', 'a')
    await useChat.getState().editMessage('a', 'my first', false)
    useChat.getState().restoreReply('a', 'b')
    expect(last().originalContent).toBeUndefined()
    useChat.getState().restoreReply('b', 'a')
    expect(last()).toMatchObject({ content: 'my first', originalContent: 'first' })
  })
})

describe('the save at the start of a reply', () => {
  it('has the reply that Continue goes on from as it was, also one with only thinking', async () => {
    const thinking: ChatMessage = { id: 'b', role: 'assistant', content: '', reasoning: 'Half a thought', error: 'boom', createdAt: 20, replacedReplies: [{ id: 'a', content: 'first', createdAt: 10 }] }
    const c = { ...chat('A'), messages: [{ id: 'u', role: 'user', content: 'q', createdAt: 1 } as ChatMessage, thinking] }
    useChat.setState({ current: c })
    await useChat.getState().continueMessage('b')
    await waitFor(() => started.length === 1)
    expect(saved.at(-1)?.messages).toStrictEqual(c.messages)
    // The new reply of a regenerate is still left out of it while it is empty.
    event({ type: 'done', requestId: started[0].requestId, stats: stats('stop') })
    await useChat.getState().regenerate('b')
    await waitFor(() => started.length === 2)
    expect(saved.at(-1)?.messages.map((m) => m.id)).toEqual(['u'])
  })
})

describe('replies waiting for a new answer after a crash', () => {
  const crashed = (): Conversation => ({
    ...chat('A'),
    messages: [{ id: 'u', role: 'user', content: 'q', createdAt: 1 }],
    pendingReplaced: { afterId: 'u', replies: [{ id: 'a', content: 'first', createdAt: 10 }] }
  })
  const resend = async (): Promise<string[]> => {
    const n = started.length
    await useChat.getState().regenerate('u')
    await waitFor(() => started.length === n + 1)
    event({ type: 'delta', requestId: started[n].requestId, content: 'new' } as StreamEvent)
    event({ type: 'done', requestId: started[n].requestId, stats: stats('stop') })
    return versions(last())
  }

  it('do not become versions of the answer to another text', async () => {
    useChat.setState({ current: crashed() })
    await useChat.getState().editMessage('u', 'other question', false)
    // Not lost by the edit alone.
    expect(useChat.getState().current?.pendingReplaced?.replies).toHaveLength(1)
    await useChat.getState().editMessage('u', 'a third one', false)
    expect(await resend()).toEqual([])
    expect(saved.at(-1)).not.toHaveProperty('pendingReplaced')
  })

  it('do when the text is the same, or is put back', async () => {
    useChat.setState({ current: crashed() })
    await useChat.getState().editMessage('u', 'q', false)
    expect(useChat.getState().current?.pendingReplaced).toStrictEqual(crashed().pendingReplaced)
    await useChat.getState().editMessage('u', 'other question', false)
    await useChat.getState().editMessage('u', 'q', false)
    expect(await resend()).toEqual(['first'])
  })

  it('belong to the prompt also after a tool turn, and not to an earlier one', async () => {
    const tools: ChatMessage = { id: 't', role: 'assistant', content: '', createdAt: 3, toolCalls: [{ id: 'c', name: 'n', arguments: '{}', status: 'done', result: 'r' }] }
    const c: Conversation = { ...crashed(), messages: [{ id: 'u0', role: 'user', content: 'before', createdAt: 0 }, { id: 'x', role: 'assistant', content: 'ok', createdAt: 0 }, ...crashed().messages, tools], pendingReplaced: { afterId: 't', replies: crashed().pendingReplaced!.replies } }
    const goOn = async (): Promise<string[]> => {
      const n = started.length
      await useChat.getState().continueMessage('t')
      await waitFor(() => started.length === n + 1)
      event({ type: 'done', requestId: started[n].requestId, stats: stats('stop') })
      return versions(last())
    }
    useChat.setState({ current: c })
    await useChat.getState().editMessage('u0', 'changed', false)
    expect(await goOn()).toEqual(['first'])
    useChat.setState({ current: c })
    await useChat.getState().editMessage('u', 'other question', false)
    expect(await goOn()).toEqual([])
  })
})

describe('a reply cut off, edited and then finished with Continue', () => {
  const FRAGMENT = 'The answer is that the'
  const cutOff = (): Conversation => ({ ...chat('A'), messages: [{ id: 'u', role: 'user', content: 'q', createdAt: 1 }, { id: 'a', role: 'assistant', content: FRAGMENT, createdAt: 10, stats: stats('stopped') }] })
  const finish = async (n: number, text: string, end = 'stop'): Promise<void> => {
    await waitFor(() => started.length === n + 1)
    event({ type: 'delta', requestId: started[n].requestId, content: text } as StreamEvent)
    event({ type: 'done', requestId: started[n].requestId, stats: stats(end) })
  }

  it('makes no pair with the fragment, as the edited reply and as a version, also through a swap and a branch', async () => {
    const { chatRows } = await import('../src/main/chat/export')
    const pairs = (): unknown[] => chatRows(useChat.getState().current!).pairs
    useChat.setState({ current: cutOff() })
    await useChat.getState().editMessage('a', 'My answer is that the', false)
    await useChat.getState().continueMessage('a')
    await finish(0, ' capital is Paris.')
    expect(last()).toMatchObject({ content: 'My answer is that the capital is Paris.', originalContent: FRAGMENT, stats: { stopReason: 'stop' } })
    expect(pairs()).toEqual([])
    expect(chatRows(useChat.getState().current!)).toMatchObject({ dropped: { pairEditIncomplete: 1 } })
    await useChat.getState().regenerate('a')
    await finish(1, 'Paris.')
    expect(last()).toMatchObject({ content: 'Paris.', replacedReplies: [{ id: 'a', originalContent: FRAGMENT }] })
    expect(chatRows(useChat.getState().current!)).toMatchObject({ pairs: [], dropped: { pairAltIncomplete: 1 } })
    // Swapped in, it is the kept one: only its edit pair is left out.
    useChat.getState().restoreReply(last().id, 'a')
    expect(pairs()).toMatchObject([{ rejected: 'Paris.', meta: { source: 'alts' } }])
    await useChat.getState().branchFrom('a')
    expect(pairs()).toMatchObject([{ rejected: 'Paris.', meta: { source: 'alts' } }])
  })

  it('is known also when it was edited by a version of the app that did not record it', async () => {
    const c = cutOff()
    c.messages[1] = { ...c.messages[1], content: 'My answer is that the', originalContent: FRAGMENT }
    useChat.setState({ current: c })
    await useChat.getState().continueMessage('a')
    await finish(0, ' capital is Paris.')
    expect(last().originalIncomplete).toBe(true)
  })

  it('still makes the pair when the model\'s own text was complete and only a continuation was stopped', async () => {
    const { chatRows } = await import('../src/main/chat/export')
    const c = cutOff()
    c.messages[1] = { ...c.messages[1], content: 'It is Lyon.', stats: stats('stop') }
    useChat.setState({ current: c })
    await useChat.getState().editMessage('a', 'It is Paris.', false)
    await useChat.getState().continueMessage('a')
    await finish(0, ' It lies', 'stopped')
    await useChat.getState().continueMessage('a')
    await finish(1, ' on the Seine.')
    expect(chatRows(useChat.getState().current!).pairs).toMatchObject([{ chosen: 'It is Paris. It lies on the Seine.', rejected: 'It is Lyon.', meta: { source: 'edit' } }])
  })
})

describe('a reply being read aloud', () => {
  const read = async (id: string): Promise<() => string | null> => {
    const { useVoice } = await import('../src/renderer/src/stores/voice')
    useVoice.setState({ speakingId: id, preparing: false })
    return () => useVoice.getState().speakingId
  }

  it('stops when it leaves the chat or is continued, and not for other changes', async () => {
    for (const leave of [() => useChat.getState().restoreReply('b', 'a'), () => useChat.getState().deleteMessage('b'), () => void useChat.getState().regenerate('b'), () => void useChat.getState().continueMessage('b')]) {
      useChat.setState({ current: twoVersions(), generation: null, genConversation: null })
      const reading = await read('b')
      useChat.getState().rateMessage('b', 'up')
      expect(reading()).toBe('b')
      leave()
      await waitFor(() => reading() === null)
      await waitFor(() => !useChat.getState().autoLoadingModelId)
    }
  })

  it('goes on when another chat is opened', async () => {
    useChat.setState({ current: twoVersions() })
    const reading = await read('b')
    useChat.setState({ current: chat('B') })
    expect(reading()).toBe('b')
  })
})
