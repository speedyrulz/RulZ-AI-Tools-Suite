// Search inside chats: what of a message is searched, and how text is matched. Used by the main process (all saved chats) and the window (the open chat).
import { cutAt, prettyJson } from './tools'
import type { ChatMessage } from './types'
import { partialReply } from './wire'

/** Where in a message a match is. Only 'content' is always in sight. */
export type SearchField = 'content' | 'thinking' | 'tool' | 'attachment'

/** One searched part of a message. A tool call is one part: its name, arguments and result. */
export interface SearchPlace {
  field: SearchField
  text: string
  /** The id of the tool call or the attachment: a message can have several. */
  block?: string
}

/** Points at one part of one message of a chat. */
export interface PlaceRef {
  messageId: string
  field: SearchField
  block?: string
}

export interface Snippet {
  before: string
  match: string
  after: string
}

export type ChatSearchHit = PlaceRef & Snippet

export interface ChatSearchChat {
  chatId: string
  title: string
  updatedAt: number
  /** Matching places in the chat; `hits` holds the newest of them. */
  total: number
  hits: ChatSearchHit[]
}

export interface ChatSearchResult {
  /** Newest chat first. */
  results: ChatSearchChat[]
  /** More chats match than are listed. */
  truncated: boolean
  /** Chats whose file could not be read. */
  unreadable: number
}

/** Shorter searches match nearly everything. */
export const SEARCH_MIN_CHARS = 2
/** A much longer one makes a pattern the browser refuses, with an error. */
export const SEARCH_MAX_CHARS = 1000
export const SEARCH_MAX_CHATS = 100
export const SEARCH_HITS_PER_CHAT = 3
const BEFORE_CHARS = 40
const AFTER_CHARS = 80

/** Between two words: any space or line break, and the marks of bold, italic, struck out or code text that starts or ends there. */
const GAP = '[*_~`]{0,3}\\s+[*_~`]{0,3}'

/**
 * Finds `query` as it is written, in any case; null when it is too short or too long. Only true regex characters are
 * escaped: with the u flag an escaped "-" is an error. Matched on the original text, as toLowerCase can change its length.
 */
export function searchPattern(query: string, all = false): RegExp | null {
  const q = query.trim()
  if (q.length < SEARCH_MIN_CHARS || q.length > SEARCH_MAX_CHARS) return null
  const words = q.split(/\s+/).map((w) => w.replace(/[\\^$.*+?()[\]{}|]/g, '\\$&'))
  return new RegExp(words.join(GAP), all ? 'giu' : 'iu')
}

/** Text of a chat file, which may be damaged or from another version. */
const str = (v: unknown): string => (typeof v === 'string' ? v : '')
const list = <T>(v: T[] | undefined): T[] => (Array.isArray(v) ? v.filter(Boolean) : [])

/** The searched parts of a message, in the order they are on screen. Image data, token probabilities and replaced replies are left out. */
export function searchPlaces(m: ChatMessage): SearchPlace[] {
  const places: SearchPlace[] = []
  for (const a of list(m.attachments)) {
    if (a.kind === 'text') places.push({ field: 'attachment', text: `${str(a.name)}\n${str(a.text)}`, block: str(a.id) })
  }
  const content = str(m.content)
  const stored = str(m.reasoning)
  // The same split as on screen: only a reply without stored thinking can start with inline thinking.
  const { reasoning, answer } = m.role === 'user' ? { reasoning: '', answer: content } : stored ? { reasoning: stored, answer: content } : partialReply({ ...m, content, reasoning: '' })
  if (reasoning) places.push({ field: 'thinking', text: reasoning })
  if (answer) places.push({ field: 'content', text: answer })
  // The arguments as they are shown, so what is found can also be highlighted.
  for (const c of list(m.toolCalls)) places.push({ field: 'tool', text: `${str(c.name)}\n${prettyJson(str(c.arguments))}\n${str(c.result)}`, block: str(c.id) })
  return places
}

/** The words around a match, on one line. */
export function snippetAt(text: string, index: number, length: number): Snippet {
  const from = cutAt(text, Math.max(0, index - BEFORE_CHARS))
  const end = index + length
  const to = cutAt(text, Math.min(text.length, end + AFTER_CHARS))
  const line = (s: string): string => s.replace(/\s+/g, ' ')
  return {
    before: (from > 0 ? '…' : '') + line(text.slice(from, index)),
    match: line(text.slice(index, end)),
    after: line(text.slice(end, to)) + (to < text.length ? '…' : '')
  }
}

/** A match over text nodes: the first node and the offset in it, the last node and the offset in it. */
export type NodeSpan = [startNode: number, start: number, endNode: number, end: number]

/** Finds the matches in texts that follow each other without a break, such as words in bold or coloured code. `pattern` needs the g flag. */
export function spansIn(texts: string[], pattern: RegExp): NodeSpan[] {
  const out: NodeSpan[] = []
  let node = 0
  /** Where `node` starts in the joined text. */
  let from = 0
  for (const m of texts.join('').matchAll(pattern)) {
    while (from + texts[node].length <= m.index) from += texts[node++].length
    const start = m.index - from
    const startNode = node
    const end = m.index + m[0].length
    while (from + texts[node].length < end) from += texts[node++].length
    out.push([startNode, start, node, end - from])
  }
  return out
}

export const samePlace = (a: PlaceRef | null | undefined, b: PlaceRef | null | undefined): boolean =>
  !!a && !!b && a.messageId === b.messageId && a.field === b.field && a.block === b.block
