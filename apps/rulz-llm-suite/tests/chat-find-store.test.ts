/// <reference lib="dom" />
// The window's side of search: stale answers, jumps to messages that are gone, and stepping through the open chat.
import { createElement, type ComponentType } from 'react'
import { renderToStaticMarkup } from 'react-dom/server'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import type { ChatSearchHit, ChatSearchResult } from '@shared/chatSearch'
import type { ChatMessage, Conversation } from '@shared/types'

const h = vi.hoisted(() => ({ toast: Object.assign(vi.fn(), { error: vi.fn(), message: vi.fn(), success: vi.fn(), warning: vi.fn() }), invoke: vi.fn() }))
vi.mock('sonner', () => ({ toast: h.toast }))
vi.mock('../src/renderer/src/lib/api', () => ({
  invoke: (...a: unknown[]) => h.invoke(...a),
  on: () => () => undefined,
  errorMessage: (e: unknown) => (e instanceof Error ? e.message : String(e))
}))
;(globalThis as unknown as { window: unknown }).window = { rulz: { invoke: async () => undefined, on: () => () => undefined }, addEventListener: () => undefined, matchMedia: () => ({ matches: true, addEventListener: () => undefined }) }
;(globalThis as unknown as { localStorage: unknown }).localStorage = { getItem: () => null, setItem: () => undefined, removeItem: () => undefined }

const { useChat } = await import('../src/renderer/src/stores/chat')
const { matchingPlaces, useFind } = await import('../src/renderer/src/stores/find')
const { useApp } = await import('../src/renderer/src/stores/app')
const { onEscape } = await import('../src/renderer/src/hooks/useShortcuts')

const msg = (id: string, role: ChatMessage['role'], content: string, extra: Partial<ChatMessage> = {}): ChatMessage => ({ id, role, content, createdAt: 1, ...extra })
const chat = (id: string, messages: ChatMessage[]): Conversation =>
  ({ id, title: id, folder: null, pinned: false, createdAt: 1, updatedAt: 1, modelId: null, systemPrompt: '', sampling: {}, presetId: null, messages }) as unknown as Conversation
const summary = (id: string) => ({ id, title: id, folder: null, pinned: false, updatedAt: 1, messageCount: 1, modelId: null })
const result = (chatId: string): ChatSearchResult => ({ results: [{ chatId, title: chatId, updatedAt: 1, total: 1, hits: [] }], truncated: false, unreadable: 0 })
const hit = (messageId: string): ChatSearchHit => ({ messageId, field: 'content', before: '', match: 'fox', after: '' })

beforeEach(() => {
  h.toast.mockClear()
  h.toast.error.mockClear()
  h.invoke.mockReset()
  h.invoke.mockResolvedValue(null)
  useChat.setState({ current: null, summaries: [], generation: null, genConversation: null })
  useFind.setState({ found: null, searching: false, searchError: null, open: false, query: '', active: null, jump: null })
})

describe('searching the saved chats', () => {
  beforeEach(() => void vi.useFakeTimers())
  afterEach(() => void vi.useRealTimers())

  it('waits for a pause in typing, and ignores the answer to an older search', async () => {
    const answers: Record<string, (r: ChatSearchResult | null) => void> = {}
    h.invoke.mockImplementation((_c: string, q: string) => new Promise((r) => (answers[q] = r)))
    const { searchChats } = useFind.getState()
    searchChats('fo')
    searchChats('fox')
    await vi.advanceTimersByTimeAsync(300)
    expect(h.invoke.mock.calls).toEqual([['conversations:search', 'fox']])
    searchChats('foxes')
    await vi.advanceTimersByTimeAsync(300)
    answers.foxes(result('new'))
    await vi.advanceTimersByTimeAsync(0)
    answers.fox(result('old'))
    await vi.advanceTimersByTimeAsync(0)
    expect(useFind.getState()).toMatchObject({ searching: false, found: { query: 'foxes', result: result('new') } })

    // Emptying the box drops the results, and an answer that comes later.
    searchChats('foxy')
    await vi.advanceTimersByTimeAsync(300)
    searchChats('')
    answers.foxy(result('late'))
    await vi.advanceTimersByTimeAsync(0)
    expect(useFind.getState()).toMatchObject({ searching: false, found: null })
  })

  it('saves a waiting copy first, and searches all the same when that fails', async () => {
    // A chat of its own: what could not be saved stays in memory, and would be opened instead of the one on disk below.
    useChat.setState({ current: chat('kept', [msg('a', 'assistant', 'a fox')]) })
    useChat.getState().rateMessage('a', 'up')
    const at = useChat.getState().current!.updatedAt
    h.invoke.mockImplementation(async (channel: string) => {
      if (channel === 'conversations:save') throw new Error('disk full')
      return result('c')
    })
    useFind.getState().searchChats('fox')
    await vi.advanceTimersByTimeAsync(300)
    expect(h.invoke.mock.calls.map((c) => c[0])).toEqual(['conversations:save', 'conversations:search'])
    expect(useFind.getState().found?.result).toEqual(result('c'))
    expect(useChat.getState().current!.updatedAt).toBe(at)
  })

  it('says so when the search fails', async () => {
    h.invoke.mockRejectedValue(new Error('no'))
    useFind.getState().searchChats('fox')
    await vi.advanceTimersByTimeAsync(300)
    expect(useFind.getState()).toMatchObject({ searching: false, found: null, searchError: 'no' })
  })
})

describe('opening a result', () => {
  it('opens the chat with the find bar at the message', async () => {
    h.invoke.mockImplementation(async (channel: string) => (channel === 'conversations:get' ? chat('c', [msg('u', 'user', 'a fox')]) : null))
    useChat.setState({ summaries: [summary('c')] })
    await useFind.getState().openHit('c', hit('u'), 'fox')
    const s = useFind.getState()
    expect(useChat.getState().current?.id).toBe('c')
    expect(s).toMatchObject({ open: true, query: 'fox', active: { messageId: 'u', field: 'content' } })
    expect(s.jump).toBe(s.active)
    s.landed(s.jump!)
    expect(useFind.getState()).toMatchObject({ jump: null, active: { messageId: 'u' } })
    expect(h.invoke.mock.calls.some((c) => c[0] === 'conversations:save')).toBe(false)
    // Another chat: the bar belonged to this one.
    useChat.setState({ current: chat('d', []) })
    expect(useFind.getState()).toMatchObject({ open: false, query: '', active: null })
  })

  it('stays at the chat when the message is gone, and says so', async () => {
    useChat.setState({ current: chat('c', [msg('u', 'user', 'hi')]), summaries: [summary('c')] })
    await useFind.getState().openHit('c', hit('deleted'), 'fox')
    expect(h.toast).toHaveBeenCalledWith('This message is no longer in the chat.')
    expect(useFind.getState()).toMatchObject({ open: false, jump: null })
  })

  it('says so when the chat is gone, and does nothing when another one was opened meanwhile', async () => {
    useChat.setState({ summaries: [summary('c')] })
    await useFind.getState().openHit('c', hit('u'), 'fox')
    expect(h.toast).toHaveBeenCalledWith('This chat is no longer there.')

    h.toast.mockClear()
    useChat.setState({ summaries: [summary('c'), summary('d')] })
    let slow = (_: Conversation): void => undefined
    h.invoke.mockImplementation((channel: string, id: string) => (channel !== 'conversations:get' ? Promise.resolve(null) : id === 'c' ? new Promise((r) => (slow = r)) : Promise.resolve(chat('d', []))))
    const first = useFind.getState().openHit('c', hit('u'), 'fox')
    await useChat.getState().open('d')
    slow(chat('c', [msg('u', 'user', 'a fox')]))
    await first
    expect(useChat.getState().current?.id).toBe('d')
    expect(useFind.getState().open).toBe(false)
    expect(h.toast).not.toHaveBeenCalled()
  })
})

describe('find in the open chat', () => {
  const messages = [
    msg('u', 'user', 'a fox and a fox'),
    msg('a', 'assistant', 'the Fox', { reasoning: 'fox?', toolCalls: [{ id: 'c1', name: 't', arguments: '{}', status: 'done', result: 'no' }, { id: 'c2', name: 't', arguments: '{}', status: 'done', result: 'fox' }] }),
    msg('b', 'assistant', 'nothing')
  ]
  const order = [
    { messageId: 'a', field: 'tool', block: 'c2' },
    { messageId: 'a', field: 'content' },
    { messageId: 'a', field: 'thinking' },
    { messageId: 'u', field: 'content' }
  ]

  it('lists the matching parts, newest first, and follows a message that changes', () => {
    expect(matchingPlaces(messages, 'fox')).toEqual(order)
    expect(matchingPlaces(messages, 'f')).toEqual([])
    expect(matchingPlaces([...messages.slice(0, 2), { ...messages[2], content: 'a fox now' }], 'fox')).toEqual([{ messageId: 'b', field: 'content' }, ...order])
    expect(matchingPlaces(messages, 'nothing')).toEqual([{ messageId: 'b', field: 'content' }])
    expect(matchingPlaces(messages, 'fox')).toEqual(order)
  })

  it('steps through them and around the ends, with a new jump each time', () => {
    useChat.setState({ current: chat('c', messages) })
    const { openBar, setQuery, step, closeBar } = useFind.getState()
    openBar()
    setQuery('fox')
    const go = (by: 1 | -1) => {
      step(by)
      return useFind.getState().jump
    }
    expect([1, 1, 1, 1, 1].map((by) => go(by as 1))).toEqual([...order, order[0]])
    expect(go(-1)).toEqual(order[3])
    setQuery('nothing')
    const first = go(1)
    expect(go(1)).toEqual(first)
    expect(useFind.getState().jump).not.toBe(first)
    setQuery('zebra')
    expect(go(1)).toBeNull()
    closeBar()
    expect(useFind.getState()).toMatchObject({ open: false, active: null, jump: null })
  })

  const file = (id: string, text: string) => ({ id, kind: 'text' as const, name: `${id}.ts`, mime: 'text/plain', sizeBytes: 1, text })

  it('steps past a message with several matching files, both ways', () => {
    useChat.setState({ current: chat('c', [msg('old', 'user', 'hello'), msg('m', 'user', 'see', { attachments: [file('a', 'hello'), file('b', 'hello'), file('c', 'other')] })]) })
    const { openBar, setQuery, step } = useFind.getState()
    openBar()
    setQuery('hello')
    const go = (by: 1 | -1) => {
      step(by)
      const { messageId, block } = useFind.getState().jump!
      return block ?? messageId
    }
    expect([1, 1, 1, 1].map((by) => go(by as 1))).toEqual(['b', 'a', 'old', 'b'])
    expect([-1, -1, -1].map((by) => go(by as -1))).toEqual(['old', 'a', 'b'])
  })

  it('takes a far too long search as nothing to find', () => {
    expect(matchingPlaces(messages, 'fox '.repeat(10_000))).toEqual([])
  })
})

describe('the list of results', () => {
  it('names the chat of each group of results', async () => {
    // Loaded by a computed path: the node tsconfig has no JSX setting, so it cannot type-check a .tsx import.
    const path = '../src/renderer/src/components/chat/SearchResults.tsx'
    const { SearchResults } = (await import(/* @vite-ignore */ path)) as { SearchResults: ComponentType<{ query: string }> }
    const one = (id: string) => ({ ...result(id).results[0], hits: [hit('u')] })
    // Rendering to text reads the stores as they were first made.
    const stores = [
      { state: useChat.getInitialState(), now: { summaries: [summary('c'), summary('d')] } },
      { state: useFind.getInitialState(), now: { found: { query: 'fox', result: { results: [one('c'), one('d')], truncated: false, unreadable: 0 } } } }
    ]
    const before = stores.map(({ state }) => ({ ...state }))
    try {
      for (const { state, now } of stores) Object.assign(state, now)
      const html = renderToStaticMarkup(createElement(SearchResults, { query: 'fox' }))
      const groups = [...html.matchAll(/role="group" aria-labelledby="([^"]+)"/g)].map((m) => m[1])
      expect(groups.map((id) => html.split(`id="${id}"`)[1]?.match(/>([^<]*)</)?.[1])).toEqual(['c', 'd'])
    } finally {
      stores.forEach(({ state }, i) => Object.assign(state, before[i]))
    }
  })
})

describe('Esc', () => {
  class FakeElement {
    constructor(private readonly within: string[]) {}
    closest(selector: string): FakeElement | null {
      return this.within.some((s) => selector.includes(s)) ? this : null
    }
  }
  let onPage: string[] = []
  const stop = vi.fn()
  const realStop = useChat.getState().stop
  const press = (...within: string[]): void => onEscape({ defaultPrevented: false, target: new FakeElement(within) } as unknown as KeyboardEvent)

  beforeEach(() => {
    vi.stubGlobal('Element', FakeElement)
    vi.stubGlobal('document', { querySelector: (s: string) => (onPage.some((x) => s.includes(x)) ? {} : null) })
    onPage = ['"search"']
    stop.mockClear()
    useApp.setState({ page: 'chat', pickerOpen: false })
    useChat.setState({ current: chat('c', []), generation: { conversationId: 'c', messageId: 'm' } as never, stop })
    useFind.setState({ open: true })
  })
  afterEach(() => {
    vi.unstubAllGlobals()
    useChat.setState({ stop: realStop })
  })

  it('closes an open find bar first, and stops the reply the next time', () => {
    // On a search result, then in the message box.
    for (const within of [['button'], ['textarea', 'data-composer']]) {
      useFind.setState({ open: true })
      onPage = ['"search"']
      stop.mockClear()
      press(...within)
      expect(useFind.getState().open).toBe(false)
      expect(stop).not.toHaveBeenCalled()
      onPage = []
      press(...within)
      expect(stop).toHaveBeenCalledTimes(1)
    }
  })

  it('leaves the bar alone in another field or under a dialog, and stops the reply when the bar is not on screen', () => {
    press('input')
    onPage = ['"search"', '"dialog"']
    press('button')
    expect(useFind.getState().open).toBe(true)
    expect(stop).not.toHaveBeenCalled()
    onPage = []
    press('button')
    expect(stop).toHaveBeenCalledTimes(1)
  })
})
