/// <reference lib="dom" />
// While a long chat's older messages are added, each message is a box of its own (MessageList), and a margin above its first
// part no longer merges with the gap between two messages. A message must have none there, or the chat moves when that ends.
import { act, createElement, type ComponentType, type ReactNode } from 'react'
import { expect, it, vi } from 'vitest'
import type { ChatMessage, ToolCall } from '@shared/types'
import { miniDom } from './helpers/miniDom'

vi.mock('sonner', () => ({ toast: Object.assign(vi.fn(), { error: vi.fn() }) }))
// Its fold-out part needs a real browser.
vi.mock('../src/renderer/src/components/chat/ToolCalls', async () => {
  const { createElement: h } = await import('react')
  return { ToolCallBlock: ({ call }: { call: ToolCall }) => h('div', { 'data-block': call.id, className: 'my-2' }) }
})
vi.stubGlobal('IS_REACT_ACT_ENVIRONMENT', true)
vi.stubGlobal('localStorage', { getItem: () => null, setItem: () => undefined, removeItem: () => undefined })
vi.stubGlobal('window', { setTimeout, clearTimeout, rulz: { invoke: async () => undefined, on: () => () => undefined }, addEventListener: () => undefined, removeEventListener: () => undefined, matchMedia: () => ({ matches: true, addEventListener: () => undefined }) })

const load = async <T,>(path: string): Promise<T> => (await import(/* @vite-ignore */ path)) as T
const call: ToolCall = { id: 'c1', name: 'read_file', arguments: '{}', status: 'done', result: 'ok' }

it.each(['', '\n\n', ' \n'])('a reply that is only a tool call starts with it and without a margin, text %j', async (content) => {
  const box = miniDom()
  const { createRoot } = await import('react-dom/client')
  const root = createRoot(box as unknown as Element)
  const { MessageItem } = await load<{ MessageItem: ComponentType<{ message: ChatMessage; isLast: boolean; streaming: boolean; promptProgress: null }> }>('../src/renderer/src/components/chat/MessageItem.tsx')
  const { TooltipProvider } = await load<{ TooltipProvider: ComponentType<{ children: ReactNode }> }>('../src/renderer/src/components/ui.tsx')
  const message: ChatMessage = { id: 'm', role: 'assistant', content, createdAt: 1, toolCalls: [call] }
  await act(async () => root.render(createElement(TooltipProvider, null, createElement(MessageItem, { message, isLast: false, streaming: false, promptProgress: null }))))
  const item = box.childNodes[0]
  expect(item.getAttribute('class')).toBe('group [&>:first-child]:mt-0')
  expect(item.childNodes[0].getAttribute('data-block')).toBe('c1')
  await act(async () => root.unmount())
})
