// Search inside chats: what of a message is searched, how text is matched, and the words shown around a match.
import { describe, expect, it } from 'vitest'
import { SEARCH_MAX_CHARS, searchPattern, searchPlaces, snippetAt, spansIn } from '@shared/chatSearch'
import type { ChatMessage } from '@shared/types'

const msg = (role: ChatMessage['role'], content: string, extra: Partial<ChatMessage> = {}): ChatMessage => ({ id: 'm', role, content, createdAt: 1, ...extra })
const found = (query: string, text: string): string | undefined => searchPattern(query)!.exec(text)?.[0]

describe('searchPattern', () => {
  it('takes every character as it is written', () => {
    for (const q of ['llama-server', 'a.b*c', 'C++', '[x]', '^a$', '(a|b)', '{2}?', 'C:\\Users', 'a/b', '#&~`!@%=:;,<>"\'_']) expect(found(q, `before ${q} after`)).toBe(q)
    expect(found('a.b*c', 'aXbbc')).toBeUndefined()
    expect(found('[x]', 'x')).toBeUndefined()
  })

  it('ignores case, and gives the place in the original text where lower case has another length', () => {
    expect(found('LLAMA', 'a llama')).toBe('llama')
    expect(found('élan', 'ÉLAN')).toBe('ÉLAN')
    const text = 'İİİ Needle'
    expect(searchPattern('needle')!.exec(text)!.index).toBe(text.indexOf('Needle'))
  })

  it('needs two characters, not counting spaces around them', () => {
    expect(searchPattern('')).toBeNull()
    expect(searchPattern(' a ')).toBeNull()
    expect(found('  ab ', 'cab')).toBe('ab')
  })

  it('refuses a search so long that the pattern could not be used', () => {
    expect(searchPattern('a'.repeat(100_000))).toBeNull()
    expect(searchPattern('ab '.repeat(SEARCH_MAX_CHARS))).toBeNull()
    // The longest patterns that are allowed do work.
    for (const part of ['k', '.', 's ', '* ', 'İ', '🦙']) {
      const q = part.repeat(SEARCH_MAX_CHARS / part.length).trim()
      expect(found(q, `x ${q} y`)).toBe(q)
    }
  })

  it('finds words across a line break and across marks that are not drawn', () => {
    expect(found('soft wrapped', 'a soft\nwrapped line')).toBe('soft\nwrapped')
    expect(found('hello bold world', 'plus hello **bold** world')).toBe('hello **bold** world')
    expect(found('run llama-server now', 'run `llama-server`  now')).toBe('run `llama-server`  now')
    expect(found('all of it', '***all*** ~~of~~ _it_')).toBe('all*** ~~of~~ _it')
    // The words as drawn, and marks typed in the search.
    expect(found('hello bold world', 'plus hello bold world')).toBe('hello bold world')
    expect(found('hello **bold** world', 'plus hello **bold** world')).toBe('hello **bold** world')
    expect(found('a * b', 'a * b')).toBe('a * b')
    // Only between words, and nothing else in between.
    expect(found('hello world', 'helloworld')).toBeUndefined()
    expect(found('hello world', 'hello - world')).toBeUndefined()
  })

  it('stays quick in long runs of marks and spaces', () => {
    const text = `${'*'.repeat(50_000)}${' '.repeat(50_000)}`
    const from = performance.now()
    expect(found('* * x', text)).toBeUndefined()
    expect(performance.now() - from).toBeLessThan(2000)
  })
})

describe('searchPlaces', () => {
  it('splits thinking from the answer, stored or inline', () => {
    expect(searchPlaces(msg('assistant', 'answer', { reasoning: 'stored' }))).toEqual([{ field: 'thinking', text: 'stored' }, { field: 'content', text: 'answer' }])
    expect(searchPlaces(msg('assistant', '<think>inline</think>\nanswer'))).toEqual([{ field: 'thinking', text: 'inline' }, { field: 'content', text: 'answer' }])
    // With stored thinking the answer is shown whole, also when it starts by naming the tag.
    const answer = '<think> is the tag Qwen uses. More text'
    expect(searchPlaces(msg('assistant', answer, { reasoning: 'plan' }))).toEqual([{ field: 'thinking', text: 'plan' }, { field: 'content', text: answer }])
    // What a user wrote is shown as it is.
    expect(searchPlaces(msg('user', '<think>mine</think> hi'))).toEqual([{ field: 'content', text: '<think>mine</think> hi' }])
  })

  it('takes each tool call as one part, with the arguments as they are shown', () => {
    const call = (id: string, args: string, result?: string) => ({ id, name: 'files__read', arguments: args, status: 'done' as const, ...(result === undefined ? {} : { result }) })
    expect(searchPlaces(msg('assistant', '', { toolCalls: [call('c1', '{"path":"x"}', 'done it'), call('c2', 'not json')] }))).toEqual([
      { field: 'tool', block: 'c1', text: 'files__read\n{\n  "path": "x"\n}\ndone it' },
      { field: 'tool', block: 'c2', text: 'files__read\nnot json\n' }
    ])
  })

  it('takes the name and text of text files, and never images, token probabilities or replaced replies', () => {
    const m = msg('user', 'see these', {
      attachments: [
        { id: 'a', kind: 'text', name: 'notes.md', mime: 'text/markdown', sizeBytes: 1, text: 'inside' },
        { id: 'b', kind: 'image', name: 'p.png', mime: 'image/png', sizeBytes: 1, dataUrl: 'data:image/png;base64,SECRET' }
      ],
      tokenProbs: [{ t: 'SECRET', p: 1 }],
      replacedReplies: [{ id: 'r', content: 'SECRET', createdAt: 1 }],
      originalContent: 'SECRET'
    })
    expect(searchPlaces(m)).toEqual([{ field: 'attachment', block: 'a', text: 'notes.md\ninside' }, { field: 'content', text: 'see these' }])
  })

  it('does not fail on a damaged message', () => {
    expect(searchPlaces({ id: 'm', role: 'assistant', toolCalls: [null, { id: 'c' }], attachments: 'x' } as unknown as ChatMessage)).toEqual([{ field: 'tool', text: '\n\n', block: 'c' }])
  })
})

describe('snippetAt', () => {
  it('puts the words around the match on one line and marks what was cut', () => {
    expect(snippetAt('one\n\n  two three', 7, 3)).toEqual({ before: 'one ', match: 'two', after: ' three' })
    const text = `${'a'.repeat(100)}HIT${'b'.repeat(100)}`
    expect(snippetAt(text, 100, 3)).toEqual({ before: `…${'a'.repeat(40)}`, match: 'HIT', after: `${'b'.repeat(80)}…` })
  })

  it('never cuts an emoji in half', () => {
    const lone = /[\ud800-\udbff](?![\udc00-\udfff])|(?<![\ud800-\udbff])[\udc00-\udfff]/
    for (const shift of ['', 'x']) {
      const text = `${'🦙'.repeat(60)}${shift}HIT${shift}${'🦙'.repeat(60)}`
      const s = snippetAt(text, text.indexOf('HIT'), 3)
      expect(s.before + s.after).toContain('🦙')
      expect(lone.test(s.before) || lone.test(s.after)).toBe(false)
    }
    expect(found('🦙!', 'a 🦙! b')).toBe('🦙!')
  })
})

describe('spansIn', () => {
  const texts = (parts: string[], query: string): string[] =>
    spansIn(parts, searchPattern(query, true)!).map(([a, start, b, end]) => (a === b ? parts[a].slice(start, end) : parts[a].slice(start) + parts.slice(a + 1, b).join('') + parts[b].slice(0, end)))

  it('finds matches within and across text nodes', () => {
    expect(spansIn(['a fox, a fox'], searchPattern('fox', true)!)).toEqual([[0, 2, 0, 5], [0, 9, 0, 12]])
    expect(spansIn(['the fo', '', 'x runs', ' fox'], searchPattern('fox', true)!)).toEqual([[0, 4, 2, 1], [3, 1, 3, 4]])
    expect(texts(['ll', 'ama', '-', 'server llama-', 'server'], 'llama-server')).toEqual(['llama-server', 'llama-server'])
    // A match that starts where a node ends belongs to the next node.
    expect(spansIn(['ab', 'cd'], searchPattern('cd', true)!)).toEqual([[1, 0, 1, 2]])
    expect(spansIn([], searchPattern('cd', true)!)).toEqual([])
  })
})
