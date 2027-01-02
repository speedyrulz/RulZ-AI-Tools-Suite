/// <reference lib="dom" />
// The list of chats and My Models build only the rows near what is on screen: a library of hundreds of models, or thousands
// of saved chats, cost memory for rows nobody looked at. Every row can still be reached, with the mouse and the keyboard.
// And a streaming reply costs less when the browser does not draw the older messages again.
import { act, createElement, Fragment, type ComponentType, type ReactNode } from 'react'
import type { Root } from 'react-dom/client'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { DEFAULT_SETTINGS } from '@shared/defaults'
import { focused, miniDom, MiniNode } from './helpers/miniDom'
import { fakeScroll } from './helpers/scrollFake'

type Props = Record<string, any>
const passed = ({ children }: Props): ReactNode => createElement(Fragment, null, children)
vi.mock('@radix-ui/react-dialog', () => ({ Root: () => null, Portal: () => null, Overlay: () => null, Content: () => null, Title: () => null, Description: () => null, Close: () => null }))
vi.mock('@radix-ui/react-tooltip', () => ({ Root: passed, Trigger: passed, Portal: () => null, Content: () => null, Provider: passed }))
vi.mock('@radix-ui/react-collapsible', () => ({ Root: passed, Trigger: passed, Content: passed }))
vi.mock('@radix-ui/react-dropdown-menu', () => ({ Root: () => null, Trigger: () => null, Portal: () => null, Content: () => null, Item: () => null, Separator: () => null }))
vi.mock('sonner', () => ({ toast: Object.assign(vi.fn(), { error: vi.fn(), success: vi.fn() }) }))
vi.mock('../src/renderer/src/components/models/BenchmarkView', () => ({ BenchmarkView: ({ onBack }: Props) => createElement('button', { onClick: onBack }, 'Back') }))

const load = async (path: string): Promise<Record<string, ComponentType<any>>> => (await import(/* @vite-ignore */ '../src/renderer/src/' + path)) as Record<string, ComponentType<any>>
const scroll = fakeScroll()
let box: MiniNode
let root: Root

beforeEach(async () => {
  vi.resetModules()
  vi.stubGlobal('IS_REACT_ACT_ENVIRONMENT', true)
  vi.stubGlobal('localStorage', { getItem: () => null, setItem: () => undefined, removeItem: () => undefined })
  vi.stubGlobal('window', { setTimeout, clearTimeout, rulz: { invoke: async (channel: string) => (/pdate/.test(channel) ? { models: [], running: false, checkedAt: null } : null), on: () => () => undefined }, addEventListener: () => undefined, removeEventListener: () => undefined, matchMedia: () => ({ matches: false, addEventListener: () => undefined }) })
  box = miniDom()
  root = (await import('react-dom/client')).createRoot(box as unknown as Element)
})
afterEach(() => act(async () => root.unmount()))

const near = (): Promise<void> => act(async () => scroll.near())
/** The element that takes the room of the rows that are not there yet. */
const rest = (): MiniNode | undefined => box.all((n) => n.getAttribute('aria-hidden') === 'true' && !!n.style.height)[0]

describe('the list of chats', () => {
  const chats = (from: number, to: number): Props[] => Array.from({ length: to - from }, (_, i) => ({ id: `c${from + i}`, title: `<${from + i}>`, folder: null, pinned: false, updatedAt: 1, messageCount: 2, modelId: null }))
  const titles = (): string[] => box.all((n) => n.nodeName === 'SPAN' && /^<-?\d+>$/.test(n.textContent)).map((n) => n.textContent)
  const set = async (summaries: Props[]): Promise<void> => {
    const { useChat } = await import('../src/renderer/src/stores/chat')
    await act(async () => useChat.setState({ summaries } as never))
  }
  const show = async (summaries: Props[]): Promise<void> => {
    await set(summaries)
    const { ConversationList } = await load('components/chat/ConversationList.tsx')
    await act(async () => root.render(createElement(ConversationList)))
  }

  it('builds more rows only when the end of them comes near, up to the last one', async () => {
    await show(chats(0, 200))
    expect(titles().length).toBe(40)
    expect(rest()?.style.height).toBe(`${160 * 48.5}px`)
    await near()
    expect(titles().length).toBe(120)
    await near()
    expect(titles()).toEqual(chats(0, 200).map((c) => c.title))
    expect(rest()).toBeUndefined()
    expect(scroll.watched()).toBe(0)
  })

  it('keeps the last row when a chat is added above, but does not build thousands at once', async () => {
    await show(chats(0, 40))
    expect(rest()).toBeUndefined()
    await set(chats(-1, 40))
    expect(titles().at(-1)).toBe('<39>')
    expect(titles().length).toBe(41)
    await set(chats(0, 3000))
    expect(titles().length).toBeLessThan(50)
  })
})

describe('My Models', () => {
  const id = (i: number): string => `M-${String(i).padStart(3, '0')}.gguf`
  const models = Array.from({ length: 400 }, (_, i) => ({ id: id(i), name: `M-${String(i).padStart(3, '0')}`, folder: '', path: id(i), files: [id(i)], sizeBytes: 1, modifiedAt: i, info: null }))
  const rows = (): MiniNode[] => box.all((n) => n.nodeName === 'TR' && (n.getAttribute('aria-label') ?? '').includes('show details'))
  const show = async (): Promise<void> => {
    const { useApp } = await import('../src/renderer/src/stores/app')
    const { useModels } = await import('../src/renderer/src/stores/models')
    useApp.setState({ settings: structuredClone(DEFAULT_SETTINGS) })
    useModels.setState({ models, scanned: true } as never)
    const { ModelsPage } = await load('pages/ModelsPage.tsx')
    await act(async () => root.render(createElement(ModelsPage)))
  }

  it('builds more rows only when the end of them comes near', async () => {
    await show()
    expect(rows().length).toBe(30)
    await near()
    expect(rows().length).toBe(90)
    while (scroll.watched()) await near()
    expect(rows().length).toBe(400)
  })

  it('goes on from the last row that is there with Arrow Down', async () => {
    Object.defineProperty(MiniNode.prototype, 'nextElementSibling', { configurable: true, get(this: MiniNode) { return this.nextSibling } })
    Object.defineProperty(MiniNode.prototype, 'tabIndex', { configurable: true, get(this: MiniNode) { return Number(this.getAttribute('tabindex') ?? -1) } })
    vi.stubGlobal('HTMLTableRowElement', MiniNode)
    await show()
    const last = rows()[29]
    const key = Object.keys(last).find((k) => k.startsWith('__reactProps$'))!
    await act(async () => (last as unknown as Record<string, Props>)[key].onKeyDown({ key: 'ArrowDown', target: last, currentTarget: last, preventDefault: () => undefined }))
    expect(focused()?.getAttribute('aria-label')).toContain('M-030')
  })

  it('has the focus on the row of the model whose benchmark was closed, however far down', async () => {
    const { useApp } = await import('../src/renderer/src/stores/app')
    await show()
    await act(async () => useApp.setState({ pageTarget: { page: 'models', view: 'benchmark', id: id(300) } } as never))
    await act(async () => box.button('Back')!.click())
    expect(focused()?.getAttribute('aria-label')).toContain('M-300')
    expect(scroll.watched()).toBe(1)
  })
})

it('each message of a chat is drawn by itself, so a streaming reply does not draw the others again', async () => {
  const { MessageList } = await load('components/chat/MessageList.tsx')
  const messages = [0, 1, 2].map((i) => ({ id: `m${i}`, role: 'user', content: `<${i}>`, createdAt: i }))
  const { TooltipProvider } = await load('components/ui.tsx')
  await act(async () => root.render(createElement(TooltipProvider, null, createElement(MessageList, { messages, streamingId: null, promptProgress: null, scroller: { current: null }, pinned: { current: true } }))))
  const list = box.all((n) => n.getAttribute('data-mid') !== null)
  expect(list.map((n) => n.getAttribute('class'))).toEqual(['isolate', 'isolate', 'isolate'])
})
