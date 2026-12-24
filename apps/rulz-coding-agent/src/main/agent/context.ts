// Keeps each request under ~80% of the model's context: older tool results are shortened first,
// and when that isn't enough, older turns are summarised. The system prompt and the current
// task are never dropped.
import { contentText } from '@shared/content'
import { IMAGE_TOKENS } from '@shared/pdf'
import { withoutPointed } from '@shared/pointed'
import type { WireMessage, WireToolCall } from '@shared/types'

/** Code and command output run at roughly 3 characters per token; err on the safe side. */
export const CHARS_PER_TOKEN = 3.2
/** Share of the context a request may use; the rest is left for the reply. */
export const CONTEXT_SHARE = 0.8

export const estimateTokens = (text: string): number => Math.ceil(text.length / CHARS_PER_TOKEN)

/** Contexts this small fill up after a few files; the owner is told how to raise it. */
export const SMALL_CONTEXT = 16384

/** The most the estimate is corrected by (see tokenScale). */
export const MAX_TOKEN_SCALE = 2.5

/**
 * How far off the estimate was, from the server's exact count of the last request. Estimates
 * are multiplied by this; it is kept within limits so one odd request can't skew it far.
 */
export function tokenScale(estimated: number, actual: number): number {
  if (!(estimated > 0) || !(actual > 0)) return 1
  // Up to 2.5: text in Chinese or Japanese, minified code and base64 take far more tokens per
  // character than the estimate, and a lower cap left such conversations too long for the model.
  return Math.min(MAX_TOKEN_SCALE, Math.max(0.5, actual / estimated))
}

/** A message's content in tokens: its text, and IMAGE_TOKENS for each picture that is sent (the server's own count corrects it later). */
export function contentTokens(content: WireMessage['content']): number {
  if (typeof content === 'string') return estimateTokens(content)
  return content.reduce((n, p) => n + (p.type === 'text' ? estimateTokens(p.text) : IMAGE_TOKENS), 0)
}

export function messageTokens(m: WireMessage): number {
  const calls = m.tool_calls?.reduce((n, c) => n + c.function.name.length + c.function.arguments.length + 20, 0) ?? 0
  return contentTokens(m.content) + Math.ceil(calls / CHARS_PER_TOKEN) + 8
}

export const totalTokens = (messages: WireMessage[]): number => messages.reduce((n, m) => n + messageTokens(m), 0)

/** The first `n` characters, without cutting an emoji in half (the server refuses a request with half a character in it). */
export function headChars(text: string, n: number): string {
  const c = text.charCodeAt(n - 1)
  return text.slice(0, n < text.length && c >= 0xd800 && c <= 0xdbff ? n - 1 : n)
}

/** The last `n` characters, without cutting an emoji in half. */
export function tailChars(text: string, n: number): string {
  const from = Math.max(0, text.length - n)
  const c = text.charCodeAt(from)
  return text.slice(from > 0 && c >= 0xdc00 && c <= 0xdfff ? from + 1 : from)
}

/** Results at or below this size are always sent in full. */
export const COMPACT_MIN_CHARS = 800
const HEAD_CHARS = 500
const TAIL_CHARS = 200

/** Shortens a tool result to its beginning and end (adapted from RulZ LLM Suite). */
export function compactToolResult(text: string): string {
  if (text.length <= COMPACT_MIN_CHARS) return text
  let head = headChars(text, HEAD_CHARS)
  const nl = head.lastIndexOf('\n')
  if (nl > HEAD_CHARS * 0.6) head = head.slice(0, nl)
  let tail = tailChars(text, TAIL_CHARS)
  const tnl = tail.indexOf('\n')
  if (tnl >= 0 && tnl < TAIL_CHARS * 0.4) tail = tail.slice(tnl + 1)
  const omitted = text.length - head.length - tail.length
  return `${head}\n[… ${omitted.toLocaleString('en-US')} characters of this older result omitted to save space; run the tool again if you need them …]\n${tail}`
}

/** File contents in the arguments of older write_file / edit_file calls, shortened like tool results. */
const BULKY_ARGS = ['content', 'new_text', 'old_text']

function compactArgText(text: string): string {
  if (text.length <= COMPACT_MIN_CHARS) return text
  const head = headChars(text, HEAD_CHARS)
  const tail = tailChars(text, TAIL_CHARS)
  const omitted = text.length - head.length - tail.length
  return `${head}\n[… ${omitted.toLocaleString('en-US')} characters omitted to save space; read the file if you need them …]\n${tail}`
}

/** A call's arguments with the file contents in them shortened (still valid JSON); the same call when there is nothing to shorten. */
export function compactCallArgs(call: WireToolCall): WireToolCall {
  if (call.function.arguments.length <= COMPACT_MIN_CHARS) return call
  let args: unknown
  try {
    args = JSON.parse(call.function.arguments)
  } catch {
    return call
  }
  if (!args || typeof args !== 'object' || Array.isArray(args)) return call
  let changed = false
  const out: Record<string, unknown> = { ...(args as Record<string, unknown>) }
  for (const key of BULKY_ARGS) {
    const v = out[key]
    if (typeof v === 'string' && v.length > COMPACT_MIN_CHARS) {
      out[key] = compactArgText(v)
      changed = true
    }
  }
  return changed ? { ...call, function: { ...call.function, arguments: JSON.stringify(out) } } : call
}

/**
 * Compacts every tool result before the `keepRecent` most recent ones, and the file contents in
 * the tool calls before them. With `block`, the line between old and recent moves only every
 * `block` results (more are kept in between), so the server's prompt cache, which holds everything
 * up to the first change, keeps working for several steps instead of being redone at every step.
 */
export function compactOlderResults(messages: WireMessage[], keepRecent: number, block = 1): WireMessage[] {
  const toolIdx = messages.flatMap((m, i) => (m.role === 'tool' ? [i] : []))
  const count = Math.max(0, Math.floor((toolIdx.length - keepRecent) / block) * block)
  if (!count) return messages
  // Everything before the first result that is kept in full is old.
  const boundary = count < toolIdx.length ? toolIdx[count] : messages.length
  return messages.map((m, i) => {
    if (i >= boundary) return m
    if (m.role === 'tool') return { ...m, content: compactToolResult(contentText(m.content)) }
    if (m.role === 'assistant' && m.tool_calls?.length) {
      const calls = m.tool_calls.map(compactCallArgs)
      return calls.some((c, j) => c !== m.tool_calls![j]) ? { ...m, tool_calls: calls } : m
    }
    return m
  })
}

/** How many results the line between old and recent moves by at a time (see compactOlderResults). */
export const COMPACT_BLOCK = 8

/** Tries progressively stronger compaction; `fits` is false when only summarising will help. */
export function fitMessages(
  messages: WireMessage[],
  budget: number,
  fixedTokens: number
): { messages: WireMessage[]; fits: boolean; tokens: number } {
  let tokens = fixedTokens + totalTokens(messages)
  if (tokens <= budget) return { messages, fits: true, tokens }
  let out = messages
  for (const [keep, block] of [
    [6, COMPACT_BLOCK],
    [2, COMPACT_BLOCK],
    [0, COMPACT_BLOCK],
    // With fewer results than a block, the steps above shorten nothing: the newest results (often
    // the file the model just asked for) are kept whole as long as possible.
    [2, 1],
    [1, 1],
    [0, 1]
  ]) {
    out = compactOlderResults(messages, keep, block)
    tokens = fixedTokens + totalTokens(out)
    if (tokens <= budget) return { messages: out, fits: true, tokens }
  }
  return { messages: out, fits: false, tokens }
}

/**
 * Which messages to fold into the summary. Everything before the current task goes first;
 * if the task alone is too big, its older steps go, keeping the task message and the last
 * `keepTail` messages. Cuts land before an assistant message so calls and results stay paired.
 */
export function summaryRange(messages: WireMessage[], taskStart: number, keepTail = 6): { from: number; to: number } | null {
  if (taskStart > 0) return { from: 0, to: taskStart }
  let cut = messages.length - keepTail
  while (cut > 1 && messages[cut]?.role !== 'assistant') cut--
  return cut > 1 ? { from: 1, to: cut } : null
}

const clip = (s: string, n: number): string => (s.length > n ? `${headChars(s, n)}…` : s)

/** Plain-text transcript of messages for the summariser, sized to fit `maxChars`. */
export function transcript(messages: WireMessage[], maxChars: number): string {
  const parts = messages.map((m) => {
    if (m.role === 'tool') return `RESULT: ${compactToolResult(contentText(m.content))}`
    const calls = m.tool_calls?.map((c) => `CALL ${c.function.name}(${clip(c.function.arguments, 400)})`).join('\n') ?? ''
    // A message made up to carry a page screenshot is the app's, not the owner's. Pictures are never sent for a summary.
    const who = m.synthetic ? 'SCREENSHOT' : m.role === 'user' ? 'OWNER' : m.role === 'assistant' ? 'AGENT' : m.role.toUpperCase()
    return `${who}: ${contentText(m.content)}${calls ? `\n${calls}` : ''}`
  })
  let text = parts.join('\n\n')
  if (text.length > maxChars) text = `[…earlier part omitted…]\n${tailChars(text, maxChars)}`
  return text
}

const OLDER_LEFT_OUT = '[…older notes left out to save space…]'

/** The most the project's summary may hold: a share of the model's context, since every request carries it. A summary the model wrote (at most 1500 tokens) always fits. */
export const summaryCap = (nCtx: number): number => Math.min(12000, Math.max(6000, Math.floor(nCtx * CHARS_PER_TOKEN * 0.15)))

/** The summary cut to `max` characters by leaving out its oldest lines. */
export function trimSummary(summary: string, max: number): string {
  if (summary.length <= max) return summary
  const tail = tailChars(summary, Math.max(0, max - OLDER_LEFT_OUT.length - 1))
  const nl = tail.indexOf('\n')
  // From the start of a line, unless that would throw much away.
  return `${OLDER_LEFT_OUT}\n${nl >= 0 && nl < tail.length / 2 ? tail.slice(nl + 1) : tail}`
}

/** The summary when the summary request failed: the one before and the new part's own notes, never longer than `max`. */
export function fallbackSummary(before: string, part: WireMessage[], max: number): string {
  const added = mechanicalSummary(part, Math.min(6000, Math.floor(max / 2)))
  const kept = trimSummary(before.trim(), max - added.length - 1)
  return [kept, added].filter(Boolean).join('\n')
}

/** Summary without the model, used when the summary request fails. When it gets too long, the owner's requests and the newest steps stay. */
export function mechanicalSummary(messages: WireMessage[], max = 6000): string {
  const lines: string[] = []
  const asked = new Set<number>()
  for (const m of messages) {
    const text = contentText(m.content).trim()
    if (m.synthetic) continue
    if (m.role === 'user') {
      // (The app's own notes to the model start with a bracket.)
      if (m.task || !text.startsWith('[')) asked.add(lines.length)
      // What a page says must not stand here as the owner's words, nor take their place.
      lines.push(`- The owner asked: ${clip(withoutPointed(text), 300)}`)
    }
    else if (m.role === 'assistant') {
      if (text) lines.push(`- Agent: ${clip(text, 200)}`)
      for (const c of m.tool_calls ?? []) lines.push(`  - ${c.function.name} ${clip(c.function.arguments, 120)}`)
    }
  }
  if (lines.join('\n').length <= max) return lines.join('\n')
  // The newest first: requests up to half of the room, then whatever still fits.
  const keep = new Set<number>()
  let room = max - OLDER_LEFT_OUT.length
  const take = (i: number, floor: number): boolean => {
    if (room - lines[i].length - 1 < floor) return false
    keep.add(i)
    room -= lines[i].length + 1
    return true
  }
  const newest = lines.map((_, i) => lines.length - 1 - i)
  for (const i of newest) if (asked.has(i) && !take(i, max / 2)) break
  for (const i of newest) if (!keep.has(i) && !take(i, 0)) break
  return [OLDER_LEFT_OUT, ...lines.filter((_, i) => keep.has(i))].join('\n')
}

export const SUMMARY_PROMPT =
  'You summarise a coding session so the work can continue with less text. Write a compact summary of the ' +
  'transcript below: what the owner asked for, what was built (files and their purpose), commands that work ' +
  '(how to install, run and test), problems found and how they were fixed, and anything still unfinished. ' +
  'Keep exact file names, commands and error messages. Use short bullet points. Do not invent anything.'
