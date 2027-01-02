/// <reference lib="dom" />
// The versions of a regenerated reply: their order, putting another one in place without mixing the two, and the "2 of 3" control.
import { createElement, type ComponentType, type ReactNode } from 'react'
import { renderToStaticMarkup } from 'react-dom/server'
import { describe, expect, it, vi } from 'vitest'
import { REPLACED_REPLIES_MAX, editedReply, replacedRepliesOf, replyVersions, versionOf, withVersion, type ChatMessage, type ReplacedReply } from '@shared/types'
import type { RagSource } from '@shared/rag'
import { versionSpot } from '../src/renderer/src/lib/replyVersions'

vi.stubGlobal('localStorage', { getItem: () => null, setItem: () => undefined, removeItem: () => undefined })
vi.stubGlobal('window', { rulz: { invoke: async () => undefined, on: () => () => undefined }, addEventListener: () => undefined, matchMedia: () => ({ matches: true, addEventListener: () => undefined }) })

const source = (file: string): RagSource => ({ folder: 'docs', file, score: 0.5 }) as unknown as RagSource
const reply = (id: string, createdAt: number, extra: Partial<ChatMessage> = {}): ChatMessage => ({ id, role: 'assistant', content: `Answer ${id}.`, createdAt, ...extra })

const fullA = reply('a', 10, {
  reasoning: 'Thinking of a.',
  reasoningMs: 111,
  rating: 'up',
  originalContent: 'The model wrote a.',
  stats: { modelName: 'Model A', stopReason: 'stop', tokensPerSecond: 11 },
  ragSources: [source('a.md')],
  ragNote: 'The folder "b" was not searched.'
})
const fullB = reply('b', 20, { reasoning: 'Thinking of b.', reasoningMs: 222, rating: 'down', stats: { modelName: 'Model B', stopReason: 'length' }, ragSources: [source('b.md')], error: 'boom b', interrupted: true })
const bare: ReplacedReply = { id: 'c', content: 'Answer c.', createdAt: 5 }

describe('the versions of a reply', () => {
  it('keep what belongs to them, but not token probabilities', () => {
    const { role: _a, ...a } = fullA
    const { role: _b, ...b } = fullB
    expect(replacedRepliesOf({ ...fullA, tokenProbs: [{ t: 'x', p: 1 }] })).toStrictEqual([a])
    expect(versionOf(fullB)).toStrictEqual({ ...b, incomplete: true })
  })

  it('are listed oldest first with the reply itself, wherever that stands', () => {
    const m = reply('b', 20, { replacedReplies: [versionOf(reply('d', 30)), bare, versionOf(fullA)] })
    expect(replyVersions(m).map((v) => v.id)).toEqual(['c', 'a', 'b', 'd'])
    expect(replyVersions(reply('e', 40, { content: ' ', error: 'boom', replacedReplies: [bare] })).map((v) => v.id)).toEqual(['c'])
    // A reply with only thinking has text.
    expect(replyVersions(reply('f', 50, { content: '', reasoning: 'Hm.' })).map((v) => v.id)).toEqual(['f'])
  })

  it('swap without mixing: nothing of the one that leaves stays on the message', () => {
    const m = { ...fullB, tokenProbs: [{ t: 'x', p: 1 }], replacedReplies: [bare, versionOf(fullA)] }
    // The bare version takes no stats, sources, thinking, rating, error or probabilities from the full one.
    expect(withVersion(m, 'c')).toStrictEqual({ id: 'c', role: 'assistant', content: 'Answer c.', createdAt: 5, replacedReplies: [versionOf(fullA), versionOf(fullB)] })
    expect(withVersion(m, 'a')).toStrictEqual({ ...fullA, replacedReplies: [bare, versionOf(fullB)] })
    expect(withVersion(m, 'nope')).toBe(m)
    expect(withVersion(m, 'b')).toBe(m)
  })

  it('come back as they were after a swap away and back', () => {
    const start = { ...fullB, replacedReplies: [bare, versionOf(fullA)] }
    expect(withVersion(withVersion(start, 'a'), 'b')).toStrictEqual(start)
    expect(withVersion(withVersion(withVersion(start, 'c'), 'a'), 'b')).toStrictEqual(start)
    const edited = { ...editedReply(reply('x', 1), 'My text.'), replacedReplies: [versionOf(reply('y', 2))] }
    expect(withVersion(withVersion(edited, 'y'), 'x')).toMatchObject({ content: 'My text.', originalContent: 'Answer x.' })
  })

  it('drop an empty reply, and only that', () => {
    const failed = reply('f', 30, { content: '', error: 'boom', replacedReplies: [bare] })
    expect(withVersion(failed, 'c')).toStrictEqual({ ...bare, role: 'assistant' })
    const thinking = reply('t', 30, { content: '', reasoning: 'Half a thought', stats: { stopReason: 'stopped' }, replacedReplies: [bare] })
    expect(withVersion(thinking, 'c').replacedReplies).toMatchObject([{ id: 't', reasoning: 'Half a thought', incomplete: true }])
  })

  it('restore an old entry marked incomplete as a stopped reply, which stays incomplete when it is swapped away again', () => {
    const m = reply('b', 20, { replacedReplies: [{ ...bare, incomplete: true }] })
    const back = withVersion(m, 'c')
    expect(back).toStrictEqual({ id: 'c', role: 'assistant', content: 'Answer c.', createdAt: 5, stats: { stopReason: 'stopped' }, replacedReplies: [versionOf(m)] })
    expect(withVersion(back, 'b').replacedReplies).toMatchObject([{ id: 'c', incomplete: true }])
    // Other stats it has are kept; a reason that already says it is not changed.
    const withStats = reply('b', 20, { replacedReplies: [{ ...bare, incomplete: true, stats: { modelName: 'M', stopReason: 'stop' } }] })
    expect(withVersion(withStats, 'c').stats).toEqual({ modelName: 'M', stopReason: 'stopped' })
    const cut = reply('b', 20, { replacedReplies: [{ ...bare, incomplete: true, stats: { stopReason: 'length' } }] })
    expect(withVersion(cut, 'c').stats).toEqual({ stopReason: 'length' })
    expect(withVersion(cut, 'c')).not.toHaveProperty('incomplete')
  })

  it('lose the oldest one at the cap, also after a swap', () => {
    const others = Array.from({ length: REPLACED_REPLIES_MAX }, (_, i) => versionOf(reply(`v${i}`, 10 + i)))
    const newest = reply('new', 100, { replacedReplies: others })
    const swapped = withVersion(newest, 'v3')
    expect(swapped.replacedReplies).toHaveLength(REPLACED_REPLIES_MAX)
    expect(replacedRepliesOf(swapped).map((r) => r.id)).toEqual(['v1', 'v2', 'v3', 'v4', 'v5', 'v6', 'v7', 'new'])
    // A tool-call turn passes on the ones it carries in the same order.
    const calls = reply('t', 200, { toolCalls: [{ id: 't', name: 'n', arguments: '{}', status: 'done' }], replacedReplies: [versionOf(fullB), bare] })
    expect(replacedRepliesOf(calls).map((r) => r.id)).toEqual(['c', 'b'])
  })
})

describe('the version control', () => {
  const m = reply('b', 20, { replacedReplies: [bare, versionOf(reply('d', 30))] })

  it('gives the place of the version on screen and falls back to the reply in the chat', () => {
    expect(versionSpot(m, null)).toEqual({ n: 2, of: 3, previous: 'c', next: 'd', other: false })
    expect(versionSpot(m, 'c')).toEqual({ n: 1, of: 3, previous: undefined, next: 'b', other: true })
    expect(versionSpot(m, 'd')).toEqual({ n: 3, of: 3, previous: 'b', next: undefined, other: true })
    expect(versionSpot(m, 'gone')).toEqual(versionSpot(m, null))
    // A failed reply without text still has its place, the last one.
    expect(versionSpot(reply('f', 40, { content: '', error: 'boom', replacedReplies: [bare] }), null)).toEqual({ n: 2, of: 2, previous: 'c', next: undefined, other: false })
  })

  it('is not there for a single reply, a tool-call turn or a user message', () => {
    expect(versionSpot(reply('b', 20), null)).toBeNull()
    expect(versionSpot({ ...m, toolCalls: [{ id: 't', name: 'n', arguments: '{}', status: 'done' }] }, null)).toBeNull()
    expect(versionSpot({ ...m, role: 'user' }, null)).toBeNull()
  })

  it('shows "2 of 3" with labelled arrows under a finished reply only', async () => {
    // Loaded by a computed path: the node tsconfig has no JSX setting, so it cannot type-check a .tsx import.
    const load = async <T,>(path: string): Promise<T> => (await import(/* @vite-ignore */ path)) as T
    const { MessageItem } = await load<{ MessageItem: ComponentType<{ message: ChatMessage; isLast: boolean; streaming: boolean; promptProgress: null }> }>('../src/renderer/src/components/chat/MessageItem.tsx')
    const { TooltipProvider } = await load<{ TooltipProvider: ComponentType<{ children: ReactNode }> }>('../src/renderer/src/components/ui.tsx')
    const html = (message: ChatMessage, streaming = false): string =>
      renderToStaticMarkup(createElement(TooltipProvider, null, createElement(MessageItem, { message, isLast: true, streaming, promptProgress: null })))
    const shown = html(m)
    expect(shown).toContain('aria-label="Previous version"')
    expect(shown).toContain('aria-label="Next version"')
    expect(shown.replace(/<!-- -->/g, '')).toContain('2 of 3')
    expect(shown).not.toContain('Use this reply')
    expect(html(m, true)).not.toContain('Previous version')
    expect(html(reply('b', 20))).not.toContain('Previous version')
  })
})

describe('the reply the chat had, at the cap', () => {
  const at = (n: number): ReplacedReply => ({ id: `v${n}`, content: `text ${n}`, createdAt: n })
  const nine = (id: number): ChatMessage => ({ role: 'assistant', ...at(id), replacedReplies: Array.from({ length: 9 }, (_, i) => at(i + 1)).filter((r) => r.id !== `v${id}`) })
  it('is kept when it is the oldest version, brought back; the oldest other one goes', () => {
    expect(replacedRepliesOf(nine(1)).map((r) => r.id)).toEqual(['v1', 'v3', 'v4', 'v5', 'v6', 'v7', 'v8', 'v9'])
  })
  it('drops the oldest otherwise', () => {
    expect(replacedRepliesOf(nine(9)).map((r) => r.id)).toEqual(['v2', 'v3', 'v4', 'v5', 'v6', 'v7', 'v8', 'v9'])
  })
})
