import { describe, expect, it } from 'vitest'
import {
  COMPACT_MIN_CHARS,
  compactToolResult,
  fullToolCallIds,
  resolveTool,
  searchTools,
  toolCatalogNote,
  toolSummary
} from '@shared/tools'
import { chatRoomOf } from '@shared/toolSession'
import type { ChatMessage, McpServerStatus, McpToolInfo } from '@shared/types'
import { buildWire } from '@shared/wire'
import { withSystemNote } from '../src/main/chat/service'

const tool = (server: string, name: string, description: string): McpToolInfo => ({
  qualifiedName: `${server}__${name}`,
  server,
  name,
  description,
  inputSchema: { type: 'object' }
})

const tools = [
  tool('rea', 'open_binary', 'Open a local executable for analysis. Validates the file first.'),
  tool('rea', 'procedure_pseudo_code', 'Decompile one analyzed procedure by symbol name.'),
  tool('rea', 'batch_decompile', 'Decompile each explicit procedure concurrently.'),
  tool('files', 'read_text_file', 'Read a text file.'),
  tool('other', 'read_text_file', 'Another server with the same tool name.')
]

describe('searchTools', () => {
  it('ranks name matches above description matches', () => {
    const hits = searchTools(tools, 'decompile')
    expect(hits[0].name).toBe('batch_decompile')
    expect(hits.map((h) => h.name)).toContain('procedure_pseudo_code')
    expect(searchTools(tools, 'zzz')).toEqual([])
  })
  it('summarizes to the first sentence', () => {
    expect(toolSummary('Open a file. Then more.\nSecond line')).toBe('Open a file.')
  })
})

describe('resolveTool', () => {
  it('accepts qualified, server-prefixed and unique bare names', () => {
    expect(resolveTool(tools, 'rea__open_binary')?.name).toBe('open_binary')
    expect(resolveTool(tools, 'rea.open_binary')?.name).toBe('open_binary')
    expect(resolveTool(tools, 'open_binary')?.qualifiedName).toBe('rea__open_binary')
    expect(resolveTool(tools, 'read_text_file')).toBeUndefined() // ambiguous
    expect(resolveTool(tools, 'files/read_text_file')?.server).toBe('files')
  })
})

describe('toolCatalogNote', () => {
  it('lists loaded tools and names by server', () => {
    const note = toolCatalogNote(tools, ['rea__open_binary'])
    expect(note).toContain('Loaded tools: rea__open_binary.')
    expect(note).toContain('- rea: open_binary, procedure_pseudo_code, batch_decompile')
  })
  it('stays the same when only the order of use changes, so the prompt cache still matches', () => {
    const a = toolCatalogNote(tools, ['rea__open_binary', 'files__read_text_file'])
    const b = toolCatalogNote(tools, ['files__read_text_file', 'rea__open_binary'])
    expect(a).toBe(b)
    expect(a).toContain('Loaded tools: files__read_text_file, rea__open_binary.')
  })
  it('caps a huge catalog and points to search', () => {
    const many = Array.from({ length: 800 }, (_, i) => tool(`s${i % 4}`, `some_long_tool_name_${i}`, 'x'))
    const note = toolCatalogNote(many, [])
    expect(note.length).toBeLessThan(7000)
    expect(note).toMatch(/more tools not listed; use rulz_search_tools/)
  })
})

describe('compactToolResult', () => {
  it('leaves short results alone', () => {
    expect(compactToolResult('ok')).toBe('ok')
    expect(compactToolResult('x'.repeat(COMPACT_MIN_CHARS))).toHaveLength(COMPACT_MIN_CHARS)
  })
  it('keeps the beginning and end of long results and says what was cut', () => {
    const lines = Array.from({ length: 400 }, (_, i) => `string ${i}: value`)
    const text = lines.join('\n')
    const out = compactToolResult(text)
    expect(out.length).toBeLessThan(1000)
    expect(out.startsWith('string 0: value')).toBe(true)
    expect(out.endsWith('string 399: value')).toBe(true)
    expect(out).toMatch(/characters of this older tool result omitted/)
    // Cuts land on line boundaries.
    expect(out.split('\n').every((l) => /^string \d+: value$|omitted/.test(l))).toBe(true)
  })
})

describe('fullToolCallIds', () => {
  const call = (id: string, size = 4000, name = 'rea__x') => ({ id, name, arguments: '{}', result: 'r'.repeat(size) })
  /** A turn of one call per step, as the history stands when request number `steps` + 1 goes out. */
  const turn = (steps: number, size = 4000) => [
    { role: 'user', content: 'go' },
    ...Array.from({ length: steps }, (_, i) => ({ role: 'assistant', content: '', toolCalls: [call(`c${i}`, size)] }))
  ]
  const shortened = (steps: number, keep: number, ctx: number, size?: number): number => steps - fullToolCallIds(turn(steps, size), keep, ctx).size

  it('keeps old results of the current turn until shortening them frees a fair share of the context', () => {
    // 20% of 32,768 tokens is about 19,660 characters: six results of about 3,200 saved characters each.
    expect(shortened(8, 3, 32_768)).toBe(0)
    expect(shortened(9, 3, 32_768)).toBe(0)
    expect(shortened(10, 3, 32_768)).toBe(7)
  })

  it('sends the same text again on most steps, and never un-shortens a result', () => {
    let changes = 0
    let before = 0
    for (let n = 1; n <= 60; n++) {
      const now = shortened(n, 3, 131_072)
      expect(now).toBeGreaterThanOrEqual(before)
      if (now !== before) changes++
      before = now
    }
    expect(changes).toBe(2)
  })

  it('keeps the newest results whole, whatever their size', () => {
    const full = fullToolCallIds(turn(12, 24_000), 3, 8192)
    expect([...full]).toEqual(['c9', 'c10', 'c11'])
  })

  it('shortens smaller batches once the chat fills most of the context', () => {
    const long = [{ role: 'user', content: 'x'.repeat(80_000) }, ...turn(6).slice(1)]
    expect(6 - fullToolCallIds(long, 3, 32_768).size).toBe(2)
    // So do attached files.
    const attached = [{ role: 'user', content: 'go', attachments: [{ kind: 'text', text: 'x'.repeat(80_000) }] }, ...turn(6).slice(1)]
    expect(6 - fullToolCallIds(attached, 3, 32_768).size).toBe(2)
    // The system prompt counts too.
    expect(6 - fullToolCallIds(turn(6), 3, 32_768, 80_000).size).toBe(2)
    expect(shortened(6, 3, 32_768)).toBe(0)
  })

  it('shortens everything from earlier turns, and the loader tools\' results at once', () => {
    const msgs = [...turn(2), { role: 'user', content: 'next' }, { role: 'assistant', content: '', toolCalls: [call('a'), call('meta', 4000, 'rulz_load_tools')] }]
    expect([...fullToolCallIds(msgs, 3, 32_768)]).toEqual(['a'])
    expect(fullToolCallIds([...turn(2), { role: 'user', content: 'next' }], 3, 32_768).size).toBe(0)
  })

  it('works without a known context size or finished results', () => {
    expect(fullToolCallIds(turn(10), 3).size).toBe(3)
    expect(fullToolCallIds([{ role: 'user' }, { role: 'assistant', toolCalls: [{ id: 'p', name: 'rea__x' }] }], 0, null).size).toBe(1)
  })
})

describe('chatRoomOf', () => {
  const server = (chars: number): McpServerStatus[] => [{ id: 's', name: 's', state: 'connected', tools: [tool('s', 'x', 'd'.repeat(chars))] }] as unknown as McpServerStatus[]
  const set = (toolMode: 'all' | 'dynamic', toolsEnabled = true) => ({ toolsEnabled, toolMode, toolBudgetTokens: 6000, disabledTools: [], re: { toolBudgetTokens: 10_000 } })
  it('takes off the tool descriptions and the reply', () => {
    expect(chatRoomOf(server(40), set('dynamic'), 32_000, null)).toBe(32_000 - 6000 - 2048)
    expect(chatRoomOf(server(40), set('dynamic'), 32_000, 4000, { re: true })).toBe(32_000 - 10_000 - 4000)
    expect(chatRoomOf(server(40), set('all', false), 32_000, null)).toBe(32_000 - 2048)
    expect(chatRoomOf(server(30_000), set('all'), 32_000, null)).toBeLessThan(26_000)
  })
  it('never falls below a fifth of the context, and is unknown without one', () => {
    expect(chatRoomOf(server(40), set('dynamic'), 8000, 100_000)).toBe(1600)
    expect(chatRoomOf(server(40), set('dynamic'), null, null)).toBeUndefined()
  })
})

describe('buildWire with shortened results', () => {
  it('keeps the text already sent the same from one step to the next', () => {
    const history: ChatMessage[] = [{ id: 'u', role: 'user', content: 'go', createdAt: 0 }]
    let before: string[] = []
    let changed = 0
    for (let n = 0; n < 40; n++) {
      const wire = buildWire(history, 'sys', false, 3, true, 131_072).map((m) => JSON.stringify(m))
      if (before.some((m, i) => m !== wire[i])) changed++
      before = wire
      const id = `c${n}`
      history.push({ id: `a${n}`, role: 'assistant', content: '', reasoning: 'hm', createdAt: 0, toolCalls: [{ id, name: 'rea__x', arguments: '{}', status: 'done', result: 'r'.repeat(4000) }] })
    }
    expect(changed).toBe(1)
  })
})

describe('withSystemNote', () => {
  it('appends to an existing system prompt or adds one', () => {
    expect(withSystemNote([{ role: 'system', content: 'Be brief.' }, { role: 'user', content: 'hi' }], 'NOTE')[0].content).toBe('Be brief.\n\nNOTE')
    expect(withSystemNote([{ role: 'user', content: 'hi' }], 'NOTE')[0]).toEqual({ role: 'system', content: 'NOTE' })
    const msgs = [{ role: 'user' as const, content: 'hi' }]
    expect(withSystemNote(msgs, undefined)).toBe(msgs)
  })
})
