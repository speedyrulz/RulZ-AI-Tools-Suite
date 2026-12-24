/// <reference lib="dom" />
// The "2 of 3" control as the user works with it: looking while another chat writes, the keyboard focus, and reading aloud.
import { act, createElement, type ComponentType, type ReactNode } from 'react'
import type { Root } from 'react-dom/client'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import type { PlaceRef } from '@shared/chatSearch'
import type { ChatMessage, Conversation } from '@shared/types'
import { focused, miniDom, type MiniNode } from './helpers/miniDom'

// Its import writes a style sheet into the document.
vi.mock('sonner', () => ({ toast: Object.assign(vi.fn(), { error: vi.fn() }) }))
vi.stubGlobal('IS_REACT_ACT_ENVIRONMENT', true)
vi.stubGlobal('localStorage', { getItem: () => null, setItem: () => undefined, removeItem: () => undefined })
vi.stubGlobal('window', { setTimeout, clearTimeout, rulz: { invoke: async () => undefined, on: () => () => undefined }, addEventListener: () => undefined, removeEventListener: () => undefined, matchMedia: () => ({ matches: true, addEventListener: () => undefined }) })

const load = async <T,>(path: string): Promise<T> => (await import(/* @vite-ignore */ path)) as T
const message: ChatMessage = { id: 'c', role: 'assistant', content: 'Third.', createdAt: 30, replacedReplies: [{ id: 'a', content: 'First.', createdAt: 10 }, { id: 'b', content: 'Second.', createdAt: 20 }] }
const generation = (conversationId: string): never => ({ requestId: 'r', conversationId, messageId: 'x', promptProgress: null }) as never

let box: MiniNode
let root: Root
let useChat: typeof import('../src/renderer/src/stores/chat').useChat
let useVoice: typeof import('../src/renderer/src/stores/voice').useVoice

const show = async (isLast = true, reveal: PlaceRef | null = null): Promise<void> => {
  const { MessageItem } = await load<{ MessageItem: ComponentType<{ message: ChatMessage; isLast: boolean; streaming: boolean; promptProgress: null; reveal: PlaceRef | null }> }>('../src/renderer/src/components/chat/MessageItem.tsx')
  const { TooltipProvider } = await load<{ TooltipProvider: ComponentType<{ children: ReactNode }> }>('../src/renderer/src/components/ui.tsx')
  await act(async () => root.render(createElement(TooltipProvider, null, createElement(MessageItem, { message, isLast, streaming: false, promptProgress: null, reveal }))))
}
const click = (label: string): Promise<void> => act(async () => {
  const b = box.button(label)!
  b.focus()
  b.click()
})

beforeEach(async () => {
  box = miniDom()
  const { createRoot } = await import('react-dom/client')
  ;({ useChat } = await import('../src/renderer/src/stores/chat'))
  ;({ useVoice } = await import('../src/renderer/src/stores/voice'))
  useChat.setState({ current: { id: 'A', messages: [message] } as unknown as Conversation, generation: null, autoLoadingModelId: null })
  useVoice.setState({ speakingId: null, preparing: false })
  root = createRoot(box as unknown as Element)
})
afterEach(() => act(async () => root.unmount()))

describe('the version control', () => {
  it('works while another chat is writing, but then cannot use a version', async () => {
    useChat.setState({ generation: generation('B') })
    await show()
    await click('Previous version')
    expect(box.textContent).toContain('2 of 3')
    expect(box.textContent).toContain('Second.')
    expect(box.button('Use this reply')?.getAttribute('disabled')).not.toBeNull()
    await act(async () => useChat.setState({ generation: null }))
    expect(box.textContent).toContain('Second.')
    expect(box.button('Use this reply')?.getAttribute('disabled')).toBeNull()
    // A model load for any chat blocks it too, and still not the look.
    await act(async () => useChat.setState({ autoLoadingModelId: 'm' }))
    expect(box.button('Use this reply')?.getAttribute('disabled')).not.toBeNull()
    expect(box.textContent).toContain('Second.')
  })

  it('goes back to the reply in the chat when this chat writes, with the arrows off', async () => {
    await show()
    await click('Previous version')
    await act(async () => useChat.setState({ generation: generation('A') }))
    expect(box.textContent).toContain('3 of 3')
    expect(box.button('Previous version')?.getAttribute('aria-disabled')).toBe('true')
    await click('Previous version')
    expect(box.textContent).toContain('3 of 3')
  })

  it('keeps the keyboard focus at the first version and after Back', async () => {
    await show()
    await click('Previous version')
    await click('Previous version')
    expect(box.textContent).toContain('1 of 3')
    expect(focused()?.getAttribute('aria-label')).toBe('Previous version')
    expect(focused()?.getAttribute('aria-disabled')).toBe('true')
    await click('Previous version')
    expect(box.textContent).toContain('1 of 3')
    await click('Back')
    expect(box.textContent).toContain('3 of 3')
    expect(focused()?.getAttribute('aria-label')).toBe('Previous version')
  })

  it('shows the reply in the chat when a search jumps to it, also twice, and leaves the versions free after that', async () => {
    const jump = (): PlaceRef => ({ messageId: 'c', field: 'content' })
    await show()
    await click('Previous version')
    expect(box.textContent).toContain('Second.')
    for (let i = 0; i < 2; i++) {
      const place = jump()
      await show(true, place)
      expect(box.textContent).toContain('Third.')
      expect(box.textContent).not.toContain('Second.')
      await click('Previous version')
      await show(true, place)
      expect(box.textContent).toContain('Second.')
    }
  })

  it('is announced as a whole', async () => {
    await show()
    const live = box.all((n) => n.getAttribute('aria-live') === 'polite')[0]
    expect(live.getAttribute('aria-atomic')).toBe('true')
    expect(live.childNodes).toHaveLength(1)
    expect(live.textContent).toBe('3 of 3')
  })

  it('says how to use a version of an earlier reply with the buttons that are there', async () => {
    await show(false)
    await click('Previous version')
    expect(box.textContent).toContain('To use it, press Back, branch into a new chat from this reply, and choose this version there.')
    expect(box.button('Back')).toBeDefined()
    expect(box.button('Use this reply')).toBeUndefined()
  })

  it('keeps the Stop button of the reply being read while another version is on screen', async () => {
    await show()
    await act(async () => useVoice.setState({ speakingId: 'c' }))
    await click('Previous version')
    expect(box.button('Stop reading')).toBeDefined()
    await click('Stop reading')
    expect(useVoice.getState().speakingId).toBeNull()
    expect(box.button('Stop reading')).toBeUndefined()
    // Reading aloud is of the reply in the chat, so another version does not offer it.
    expect(box.button('Read aloud')).toBeUndefined()
  })
})
