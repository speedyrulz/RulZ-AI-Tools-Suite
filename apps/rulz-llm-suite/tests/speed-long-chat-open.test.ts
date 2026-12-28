// Opening a long chat adds its older messages above the newest ones, step by step. Until the last step each message is a
// box of its own (CSS containment), so that a step costs the browser no walk through the whole chat.
import { act, createElement, type ComponentType } from 'react'
import type { Root } from 'react-dom/client'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import type { ChatMessage } from '@shared/types'
import { miniDom, type MiniNode } from './helpers/miniDom'

vi.mock('sonner', () => ({ toast: Object.assign(vi.fn(), { error: vi.fn() }) }))
vi.mock('../src/renderer/src/components/chat/MessageItem', () => ({ MessageItem: ({ message }: { message: ChatMessage }) => message.content }))
vi.stubGlobal('IS_REACT_ACT_ENVIRONMENT', true)
vi.stubGlobal('localStorage', { getItem: () => null, setItem: () => undefined, removeItem: () => undefined })
vi.stubGlobal('window', { setTimeout, clearTimeout, rulz: { invoke: async () => undefined, on: () => () => undefined }, addEventListener: () => undefined, removeEventListener: () => undefined, matchMedia: () => ({ matches: true, addEventListener: () => undefined }) })

const CONTAINED = '[&>div]:[contain:layout_style]'
const load = async <T,>(path: string): Promise<T> => (await import(/* @vite-ignore */ path)) as T
const chat = (count: number): ChatMessage[] => Array.from({ length: count }, (_, i) => ({ id: `m${i}`, role: 'user', content: `<${i}é>`, createdAt: i }))

let box: MiniNode
let root: Root

const list = (): MiniNode => box.childNodes[0]
const classes = (): string[] => (list().getAttribute('class') ?? '').split(' ')
const render = async (messages: ChatMessage[]): Promise<void> => {
  const { MessageList } = await load<{ MessageList: ComponentType<Record<string, unknown>> }>('../src/renderer/src/components/chat/MessageList.tsx')
  await act(async () => root.render(createElement(MessageList, { key: 'c', messages, streamingId: null, promptProgress: null, scroller: { current: null }, pinned: { current: true } })))
}

beforeEach(async () => {
  vi.useFakeTimers()
  box = miniDom()
  const { createRoot } = await import('react-dom/client')
  root = createRoot(box as unknown as Element)
})
afterEach(async () => {
  await act(async () => root.unmount())
  vi.useRealTimers()
})

describe('the messages of a long chat', () => {
  it('are boxes of their own while older ones are added, and plain ones when all are there', async () => {
    const messages = chat(120)
    await render(messages)
    const seen: { shown: number; contained: boolean }[] = []
    for (let i = 0; i < 200 && list().childNodes.length < messages.length; i++) {
      seen.push({ shown: list().childNodes.length, contained: classes().includes(CONTAINED) })
      await act(async () => vi.advanceTimersByTime(100))
    }
    expect(seen.length).toBeGreaterThan(2)
    expect(seen[0].shown).toBe(8)
    expect(seen.filter((s) => !s.contained)).toEqual([])
    expect(classes()).toEqual(['mx-auto', 'max-w-3xl', 'space-y-6', 'px-6', 'py-6'])
    expect(box.textContent).toBe(messages.map((m) => m.content).join(''))
  })

  it('are plain ones from the start in a chat that is shown at once', async () => {
    for (const count of [0, 1, 8]) {
      await render(chat(count))
      expect(classes()).not.toContain(CONTAINED)
      expect(list().childNodes.map((n) => n.getAttribute('data-mid'))).toEqual(chat(count).map((m) => m.id))
    }
  })
})
