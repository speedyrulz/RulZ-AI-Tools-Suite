/// <reference lib="dom" />
// Chat export in the window's store: a failed save stops the export, skipped chats are warned about, and a regenerate keeps what it removed.
import { beforeEach, describe, expect, it, vi } from 'vitest'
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

const msg = (id: string, role: ChatMessage['role'], content: string, extra: Partial<ChatMessage> = {}): ChatMessage => ({ id, role, content, createdAt: 1, ...extra })
const chat = (id: string, messages: ChatMessage[]): Conversation =>
  ({ id, title: id, folder: null, pinned: false, createdAt: 1, updatedAt: 1, modelId: null, systemPrompt: '', sampling: {}, presetId: null, messages }) as unknown as Conversation

beforeEach(() => {
  h.toast.mockClear()
  h.toast.error.mockClear()
  h.toast.warning.mockClear()
  h.toast.success.mockClear()
  h.invoke.mockReset()
})

describe('export from the window', () => {
  it('stops with an error when a chat could not be saved first, and exports when the saves worked', async () => {
    useChat.setState({ current: chat('s1', [msg('u', 'user', 'hi'), msg('a', 'assistant', 'hello there')]) })
    useChat.getState().rateMessage('a', 'up')
    h.invoke.mockImplementation(async (channel: string) => {
      if (channel === 'conversations:save') throw new Error('disk full')
      return null
    })
    await useChat.getState().exportChats({ type: 'chat', id: 's1' }, 'markdown')
    expect(h.invoke.mock.calls.some((c) => c[0] === 'chatExport:docs')).toBe(false)
    expect(h.toast.error).toHaveBeenCalledWith(expect.stringContaining('could not be saved'))

    useChat.getState().rateMessage('a', 'down')
    h.invoke.mockReset()
    h.invoke.mockImplementation(async (channel: string) => (channel === 'conversations:save' ? { id: 's1', title: 's1', folder: null, pinned: false, updatedAt: 1, messageCount: 2, modelId: null } : { outDir: 'x', files: ['a'], skipped: [] }))
    await useChat.getState().exportChats({ type: 'chat', id: 's1' }, 'json')
    expect(h.invoke.mock.calls.some((c) => c[0] === 'chatExport:docs')).toBe(true)
  })

  it('warns when the training export left out chats it could not read', async () => {
    useChat.setState({ current: null })
    h.invoke.mockResolvedValue({ outDir: 'x', train: 1, pairs: 0, chats: 1, dropped: {}, skipped: [{ id: 'bad', reason: 'locked' }] })
    await useChat.getState().exportTraining({ type: 'all' })
    expect(h.toast.warning).toHaveBeenCalledWith(expect.stringContaining('1 chat was left out'))
  })
})

describe('regenerate keeps the reply it removes', () => {
  it('saves it with the chat even when no reply follows (no model loaded)', async () => {
    const old = msg('a1', 'assistant', 'The first answer, long enough to keep.', { rating: 'down' })
    useChat.setState({ current: chat('r1', [msg('u1', 'user', 'question'), old]), generation: null })
    h.invoke.mockImplementation(async () => ({ id: 'r1', title: 'r1', folder: null, pinned: false, updatedAt: 1, messageCount: 1, modelId: null }))
    await useChat.getState().regenerate('a1')
    const saved = h.invoke.mock.calls.filter((c) => c[0] === 'conversations:save').map((c) => c[1] as Conversation)
    expect(saved.length).toBeGreaterThan(0)
    const last = saved.at(-1)!
    expect(last.messages.map((m) => m.id)).toEqual(['u1'])
    expect(last.pendingReplaced).toMatchObject({ afterId: 'u1', replies: [{ id: 'a1', content: 'The first answer, long enough to keep.', rating: 'down' }] })

    // A second try on the same prompt (Resend) keeps what was pending.
    h.invoke.mockClear()
    useChat.setState({ current: last })
    await useChat.getState().regenerate('u1')
    const again = h.invoke.mock.calls.filter((c) => c[0] === 'conversations:save').map((c) => c[1] as Conversation).at(-1)!
    expect(again.pendingReplaced?.replies.map((r) => r.id)).toEqual(['a1'])
  })
})
