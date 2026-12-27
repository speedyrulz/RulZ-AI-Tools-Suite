/// <reference lib="dom" />
// The window's audit of December 2026: dollars and code in replies, the draft in the chat box, drops on the empty page, notes and
// hand-offs at the moment a reply ends, scrolling in an adventure, and audio that cannot be played.
import { act, createElement, type ComponentType, type ReactNode } from 'react'
import type { Root } from 'react-dom/client'
import { renderToStaticMarkup } from 'react-dom/server'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import type { Adventure, AdventureJob } from '@shared/adventure'
import { DEFAULT_SAMPLING } from '@shared/defaults'
import type { ChatRequest, Conversation, LoadedInstance, ModelEntry, StreamEvent } from '@shared/types'
import { gateFake, type GateFake } from './helpers/gateFake'
import { miniDom, type MiniNode } from './helpers/miniDom'

const toast = vi.hoisted(() => Object.assign(vi.fn(), { error: vi.fn(), message: vi.fn(), success: vi.fn(), warning: vi.fn() }))
vi.mock('sonner', () => ({ toast }))

const listeners = new Map<string, ((p: unknown) => void)[]>()
const emit = (channel: string, p: unknown): void => (listeners.get(channel) ?? []).forEach((fn) => fn(p))
const event = (e: StreamEvent): void => emit('chat:event', e)
let lock: GateFake
let started: ChatRequest[] = []
let onSave: (c: Conversation) => Promise<void> = async () => undefined

vi.stubGlobal('IS_REACT_ACT_ENVIRONMENT', true)
vi.stubGlobal('localStorage', { getItem: () => null, setItem: () => undefined, removeItem: () => undefined })
vi.stubGlobal('window', {
  innerHeight: 900,
  setTimeout,
  clearTimeout,
  addEventListener: () => undefined,
  removeEventListener: () => undefined,
  matchMedia: () => ({ matches: false, addEventListener: () => undefined }),
  rulz: {
    invoke: async (channel: string, ...args: unknown[]) => {
      const g = lock.handle(channel, args)
      if (g) return g.value
      if (channel === 'chat:start') started.push(args[0] as ChatRequest)
      if (channel === 'conversations:save') {
        const c = args[0] as Conversation
        await onSave(c)
        return { id: c.id, title: c.title, folder: null, pinned: false, updatedAt: c.updatedAt, messageCount: c.messages.length, modelId: c.modelId }
      }
      if (channel === 'voice:speak') return new Promise(() => undefined)
      if (['conversations:list', 'folders:list', 'presets:list', 're:poolChats'].includes(channel)) return []
      if (channel === 'models:modeDefaults') return {}
      return null
    },
    on: (channel: string, fn: (p: unknown) => void) => {
      listeners.set(channel, [...(listeners.get(channel) ?? []), fn])
      return () => undefined
    }
  }
})

const load = async <T,>(path: string): Promise<T> => (await import(/* @vite-ignore */ path)) as T
const chat = (id: string, messages: unknown[] = []): Conversation =>
  ({ id, title: id, folder: null, pinned: false, createdAt: 1, updatedAt: 1, modelId: 'm1', systemPrompt: '', sampling: { ...DEFAULT_SAMPLING }, presetId: null, messages }) as unknown as Conversation
const stats = (stopReason: string) => ({ tokensPerSecond: 1, predictedTokens: 1, stopReason }) as never
const waitFor = (test: () => boolean): Promise<void> => vi.waitFor(() => expect(test()).toBe(true), { timeout: 5000, interval: 5 })

let useChat: typeof import('../src/renderer/src/stores/chat').useChat

beforeEach(async () => {
  vi.resetModules()
  toast.error.mockClear()
  listeners.clear()
  started = []
  onSave = async () => undefined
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

describe('Markdown in replies', () => {
  const show = async (text: string): Promise<{ math: string[]; text: string }> => {
    const { Markdown } = await load<{ Markdown: ComponentType<{ text: string }> }>('../src/renderer/src/components/chat/Markdown.tsx')
    const html = renderToStaticMarkup(createElement(Markdown, { text }))
    const math = [...html.matchAll(/<annotation[^>]*>([\s\S]*?)<\/annotation>/g)].map((m) => m[1])
    return { math, text: html.replace(/<[^>]*>/g, '').replace(/&#x27;/g, "'").replace(/&amp;/g, '&').trim() }
  }

  it.each([
    'The Pro plan costs $20 and the Max plan costs $100 a month.',
    'Set $HOME and then echo $PATH in the shell.',
    'Use $HOME/$USER or $from/$to here.',
    'Between $5-$10, or US$1,000 ($900 later).',
    'It costs 5 $ or 6 $ there.',
    'One\nline with $5 and\nanother with $6.',
    'https://example.com/me?$filter=x&$select=y'
  ])('shows amounts and shell variables as they were written: %s', async (text) => {
    expect(await show(text)).toEqual({ math: [], text })
  })

  it('draws the Markdown between two amounts, and shows them in code and tables', async () => {
    expect((await show('**$20** and **$100**')).text).toBe('$20 and $100')
    expect((await show('A list:\n\n    echo $HOME $PATH')).text).toContain('echo $HOME $PATH')
    expect((await show('| a | b |\n|---|---|\n| $5 | $x$ |')).math).toEqual(['x'])
  })

  it.each<[string, string[]]>([
    ['Take $x^2$ and $y$.', ['x^2', 'y']],
    ['The $n$th of $ E = mc^2 $, and $a\nb$.', ['n', 'E = mc^2', 'a\nb']],
    ['It costs $20, so $x = 20$.', ['x = 20']],
    ['So \\(n\\)2 and \\(k\\)Y, then \\( z \\).', ['n', 'k', 'z']],
    ['In line: $$a + b$$ too.', ['a + b']],
    ['Sum:\n\n$$\nq\n$$', ['q']]
  ])('still draws formulas: %s', async (text, math) => {
    expect((await show(text)).math).toEqual(math)
  })

  it.each([
    ['~~~js\nconst r=/\\(a\\)/\n~~~', 'const r=/\\(a\\)/'],
    ['1. do\n\n   ~~~\n   \\[a\\] ``` b\n   ~~~\n', '\\[a\\] ``` b'],
    ['````md\n```\n\\(x\\)\n```\n````', '```\n\\(x\\)\n```'],
    ['Use ``\\(x\\)`` here', 'Use \\(x\\) here'],
    ['Use ``a ` \\(x\\)`` here', 'Use a ` \\(x\\) here']
  ])('leaves code as it is: %s', async (text, code) => {
    const { normalizeMath } = await load<{ normalizeMath: (s: string) => string }>('../src/renderer/src/components/chat/Markdown.tsx')
    expect(normalizeMath(text)).toBe(text)
    expect((await show(text)).text).toContain(code)
  })

  it('draws a formula after a ~~~ fence that starts right after a list mark', async () => {
    const r = await show('1. ~~~js\n   a = /\\(b\\)/\n   ~~~\n\nThen \\(x\\).')
    expect(r.math).toEqual(['x'])
    expect(r.text).toContain('a = /\\(b\\)/')
  })
})

describe('chat turns', () => {
  it('keeps a Send now note when Stop is pressed before the reply has ended', async () => {
    useChat.setState({ current: chat('A') })
    await useChat.getState().send('hello', [])
    useChat.getState().sendNow('my important note', [])
    expect(useChat.getState().queued).toEqual([])
    useChat.getState().stop()
    event({ type: 'done', requestId: started[0].requestId, stats: stats('stopped') })
    await new Promise((r) => setTimeout(r, 20))
    expect(started).toHaveLength(1)
    expect(useChat.getState().queued).toMatchObject([{ conversationId: 'A', text: 'my important note' }])
    useChat.getState().sendQueued(useChat.getState().queued[0].id)
    await waitFor(() => started.length === 2)
    expect(started[1].messages.at(-1)?.content).toContain('my important note')
  })

  it('sends a hand-off in its new chat, also when another chat is opened at that moment', async () => {
    useChat.setState({ current: chat('A', [{ id: 'u', role: 'user', content: 'q', createdAt: 1 }]) })
    await useChat.getState().startHandoff()
    await waitFor(() => started.length === 1)
    const saves: Conversation[] = []
    // The other chat is opened while the new one is being saved.
    onSave = async (c) => {
      saves.push(c)
      if (!c.title.startsWith('Handoff')) return
      if (useChat.getState().current?.id !== 'B') useChat.setState({ current: chat('B') })
      await new Promise((r) => setTimeout(r, 20))
    }
    const requestId = started[0].requestId
    event({ type: 'delta', requestId, content: 'THE SUMMARY' })
    event({ type: 'done', requestId, stats: stats('stop') })
    await waitFor(() => started.length === 2)
    expect(started[1].messages.at(-1)?.content).toBe('THE SUMMARY')
    expect(useChat.getState().genConversation?.title).toBe('Handoff: A')
    expect(started[1].sessionKey).toBe(useChat.getState().genConversation?.id)
    expect(useChat.getState().current).toMatchObject({ id: 'B', messages: [] })
    expect(saves.some((c) => c.id === 'B')).toBe(false)
  })

  it('waits longer between updates when drawing one takes long', async () => {
    vi.useFakeTimers({ toFake: ['setTimeout', 'clearTimeout'] })
    try {
      useChat.setState({ current: chat('A') })
      await useChat.getState().send('hello', [])
      const requestId = started[0].requestId
      const text = (): string => useChat.getState().current!.messages.at(-1)!.content
      let now = 0
      let cost = 0
      // Stands for React drawing the change.
      const off = useChat.subscribe((s, before) => {
        if (s.current !== before.current) now += cost
      })
      const clock = vi.spyOn(performance, 'now').mockImplementation(() => now)
      const word = (): void => event({ type: 'delta', requestId, content: 'x' })
      word()
      cost = 200
      await vi.advanceTimersByTimeAsync(90)
      expect(text()).toBe('x')
      cost = 1
      word()
      await vi.advanceTimersByTimeAsync(500)
      expect(text()).toBe('x')
      await vi.advanceTimersByTimeAsync(200)
      expect(text()).toBe('xx')
      // Quick again: every 90 ms again.
      word()
      await vi.advanceTimersByTimeAsync(90)
      expect(text()).toBe('xxx')
      off()
      clock.mockRestore()
    } finally {
      vi.useRealTimers()
    }
  })
})

describe('read aloud', () => {
  it('says once when the audio cannot be played', async () => {
    vi.stubGlobal('Audio', class {
      onerror: (() => void) | null = null
      play = async (): Promise<void> => {
        this.onerror?.()
        throw new Error('NotSupportedError')
      }
      pause = (): void => undefined
    })
    const { useVoice } = await import('../src/renderer/src/stores/voice')
    void useVoice.getState().speak('m', 'text')
    for (let part = 0; part < 3; part++) emit('voice:audio', { id: 'm', part, wav: new Uint8Array(4), last: part === 2 })
    await waitFor(() => useVoice.getState().speakingId === null)
    expect(toast.error).toHaveBeenCalledTimes(1)
  })
})

describe('on the page', () => {
  let box: MiniNode
  let root: Root
  type Props = Record<string, (e: unknown) => void>
  const props = (n: MiniNode): Props => (n as unknown as Record<string, Props>)[Object.keys(n).find((k) => k.startsWith('__reactProps$'))!]
  const show = async (part: ReactNode): Promise<void> => {
    const { TooltipProvider } = await load<{ TooltipProvider: ComponentType<{ children: ReactNode }> }>('../src/renderer/src/components/ui.tsx')
    await act(async () => root.render(createElement(TooltipProvider, null, part)))
  }

  beforeEach(async () => {
    box = miniDom()
    const { createRoot } = await import('react-dom/client')
    root = createRoot(box as unknown as Element)
  })
  afterEach(() => act(async () => root.unmount()))

  it('keeps the text and files in the chat box while another page is open', async () => {
    const { ChatView } = await load<{ ChatView: ComponentType }>('../src/renderer/src/components/chat/ChatView.tsx')
    const area = (): MiniNode => box.querySelector('textarea')!
    await show(createElement(ChatView))
    await act(async () => props(area()).onChange({ target: { value: 'A long prompt' } }))
    await act(async () => props(box.childNodes[0]).onDrop({ preventDefault: () => undefined, dataTransfer: { types: ['Files'], files: [new File(['words'], 'note.txt')] } }))
    // The empty page takes a dropped file too.
    await waitFor(() => box.textContent.includes('note.txt'))
    await show('Settings')
    expect(box.querySelector('textarea')).toBeNull()
    await show(createElement(ChatView))
    expect((props(area()) as unknown as { value: string }).value).toBe('A long prompt')
    expect(box.textContent).toContain('note.txt')
    await act(async () => box.button('Send (Enter)')!.click())
    await act(async () => waitFor(() => started.length === 1))
    expect((props(area()) as unknown as { value: string }).value).toBe('')
    expect(box.button('Remove note.txt')).toBeUndefined()
  })

  it('does not pull a reader who scrolled up back to the end of an adventure', async () => {
    const { PlayView } = await load<{ PlayView: ComponentType }>('../src/renderer/src/components/adventure/PlayView.tsx')
    const { useAdventure } = await import('../src/renderer/src/stores/adventure')
    const node = (id: string, parentId: string | null) => ({ id, parentId, input: { kind: 'start' }, text: 'Once.', choices: [], ended: false, state: { inventory: [], flags: [], stats: {} }, edited: false, rev: 1, createdAt: 1 })
    const adv = { id: 'v', setup: { title: 'Quest', modelId: null }, nodes: { r: node('r', null), s: node('s', 'r') }, rootId: 'r', rev: 1 } as unknown as Adventure
    const job = (text: string, over: Partial<AdventureJob> = {}): AdventureJob =>
      ({ id: 'j', adventureId: 'v', kind: 'play', nodeId: 'r', input: { kind: 'action', text: 'go' }, status: 'writing', progress: null, text, resultNodeId: null, error: null, warnings: [], startedAt: 1, endedAt: null, ...over }) as AdventureJob
    const set = (s: Partial<ReturnType<typeof useAdventure.getState>>): Promise<void> => act(async () => useAdventure.setState(s))
    let jumps = 0
    Object.assign(Object.getPrototypeOf(box), { scrollIntoView: () => jumps++ })
    try {
      await set({ adv, position: 'r', job: null, panelOpen: false })
      await show(createElement(PlayView))
      const page = box.all((n) => 'onScroll' in (props(n) ?? {}))[0]
      const scroll = (scrollTop: number): Promise<void> => act(async () => props(page).onScroll({ currentTarget: { scrollHeight: 3000, clientHeight: 800, scrollTop } }))
      const jumped = async (fn: () => Promise<void>): Promise<boolean> => {
        const before = jumps
        await fn()
        return jumps > before
      }
      expect(await jumped(() => set({ job: job('One') }))).toBe(true)
      await scroll(2200)
      expect(await jumped(() => set({ job: job('One two') }))).toBe(true)
      await scroll(500)
      expect(await jumped(() => set({ job: job('One two three') }))).toBe(false)
      // The passage is done: still not pulled down.
      expect(await jumped(() => set({ job: job('', { status: 'choosing', resultNodeId: 's' }), position: 's' }))).toBe(false)
      // Going somewhere else in the story shows its end, and so does the next passage.
      expect(await jumped(() => set({ job: null, position: 'r' }))).toBe(true)
      await scroll(2200)
      await scroll(500)
      expect(await jumped(() => set({ job: job('New', { id: 'k' }) }))).toBe(true)
      // Back at the end by hand: it follows again.
      await scroll(2200)
      await scroll(500)
      await scroll(2190)
      expect(await jumped(() => set({ job: job('New words', { id: 'k' }) }))).toBe(true)
    } finally {
      delete Object.getPrototypeOf(box).scrollIntoView
    }
  })
})

describe('a reply that loops on dots or dashes', () => {
  it.each([
    ['dots', '.'.repeat(150_000)],
    ['dashes', `a${'-'.repeat(150_000)}`]
  ])('does not hold up the window: %s', async (_name, text) => {
    const { Markdown } = await load<{ Markdown: ComponentType<{ text: string }> }>('../src/renderer/src/components/chat/Markdown.tsx')
    const html = (md: string): string => renderToStaticMarkup(createElement(Markdown, { text: md }))
    html('warm **up**')
    const started = Date.now()
    expect(html(`${text}\n\n| a |\n|---|\n| ~~b~~ |`)).toMatch(/<table>[^]*<del>b<\/del>/)
    // Without the fix 9 to 20 s on a slow computer, with it well under 1 s.
    expect(Date.now() - started).toBeLessThan(4000)
    expect(html('Mail me.too@example.com or see www.example.com.')).toMatch(/mailto:me\.too@example\.com[^]*http:\/\/www\.example\.com/)
  })
})
