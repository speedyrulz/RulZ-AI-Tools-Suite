// Search and Replace across a project: pure functions, so they can be tested.
//
// - The query is literal text: every regex character in it is escaped.
// - One regex with the u flag does all the matching, with the i flag when the case does not matter. Its match indices
//   are used as they are: lowercasing both strings instead would shift every index after a character whose lowercase is
//   longer ('İ').
// - Whole words: the match may not have a letter, a combining mark, a digit or _ right before or after it (Unicode
//   classes, not \b, which knows only ASCII). A mark counts as part of a word, so "cafe" is not found inside a
//   decomposed "café" (replacing it would leave the accent on the replacement).
// - Matches do not overlap: left to right, each one starts where the last one ended.
// - A replacement is spliced in by match index, never through String.replace (its $& and $1 would expand).

export interface SearchOptions {
  matchCase: boolean
  wholeWord: boolean
}

export interface Match {
  from: number
  to: number
}

export interface Snippet {
  before: string
  match: string
  after: string
}

/** Escapes the characters that mean something in a u-flag regex (only those: `\-` is an error with the u flag). */
export function escapeRegExp(s: string): string {
  return s.replace(/[\\^$.*+?()[\]{}|/]/g, '\\$&')
}

const WORD = '[\\p{L}\\p{M}\\p{N}_]'

/** The regex for a query (global, u flag), or null for an empty query. */
export function matcher(query: string, opts: SearchOptions): RegExp | null {
  if (!query) return null
  const body = escapeRegExp(query)
  const source = opts.wholeWord ? `(?<!${WORD})${body}(?!${WORD})` : body
  return new RegExp(source, opts.matchCase ? 'gu' : 'giu')
}

/** Every match of the query in the text, left to right, not overlapping. */
export function findMatches(text: string, query: string, opts: SearchOptions): Match[] {
  const re = matcher(query, opts)
  if (!re || !text) return []
  const out: Match[] = []
  let m: RegExpExecArray | null
  while ((m = re.exec(text))) {
    const to = m.index + m[0].length
    // An empty match cannot happen with a non-empty escaped query; guard the loop anyway.
    if (to === m.index) {
      re.lastIndex = m.index + 1
      continue
    }
    out.push({ from: m.index, to })
  }
  return out
}

/** The text with each match replaced by `replacement`, inserted as it is. `matches` must be sorted and not overlap. */
export function replaceMatches(text: string, matches: Match[], replacement: string): string {
  if (!matches.length) return text
  const parts: string[] = []
  let at = 0
  for (const m of matches) {
    parts.push(text.slice(at, m.from), replacement)
    at = m.to
  }
  parts.push(text.slice(at))
  return parts.join('')
}

const LONE_SURROGATE = /[\uD800-\uDBFF](?![\uDC00-\uDFFF])|(?<![\uD800-\uDBFF])[\uDC00-\uDFFF]/g

/** The text as the computer keeps it after a save: LF line ends (it reads files that way), and UTF-8 has no lone surrogates. */
export function computerText(t: string): string {
  return t.replace(/\r\n/g, '\n').replace(LONE_SURROGATE, '�')
}

const isHigh = (c: number): boolean => c >= 0xd800 && c <= 0xdbff
const isLow = (c: number): boolean => c >= 0xdc00 && c <= 0xdfff
const oneLine = (s: string): string => s.replace(/\s+/g, ' ')

const amount = (n: number, one: string, many: string): string => `${n.toLocaleString('en-US')} ${n === 1 ? one : many}`

/**
 * The line over the search results: the scenes and the story bible are counted apart. `incomplete`: some text could not
 * be searched, so finding nothing does not mean there is nothing.
 */
export function resultLine(r: { total: number; scenes: { length: number }; entryTotal: number; entries: { length: number }; query: string; incomplete: boolean }): string {
  if (!r.total && !r.entryTotal) return r.incomplete ? `Nothing found for “${r.query}” in what could be searched. See below.` : `Nothing found for “${r.query}”.`
  const scenes = r.total ? `${amount(r.total, 'match', 'matches')} in ${amount(r.scenes.length, 'scene', 'scenes')}` : ''
  const where = amount(r.entries.length, 'story bible entry', 'story bible entries')
  if (!r.entryTotal) return `${scenes} for “${r.query}”.`
  if (!r.total) return `${amount(r.entryTotal, 'match', 'matches')} in ${where} for “${r.query}”.`
  return `${scenes}, and ${r.entryTotal.toLocaleString('en-US')} in ${where}, for “${r.query}”.`
}

/** The match with up to `radius` characters of text on each side, on one line, with … where it was cut. */
export function snippet(text: string, from: number, to: number, radius = 40): Snippet {
  let start = Math.max(0, from - radius)
  let end = Math.min(text.length, to + radius)
  // Never start on the second half of a pair, nor end after the first half of one.
  if (start > 0 && isLow(text.charCodeAt(start)) && isHigh(text.charCodeAt(start - 1))) start++
  if (end < text.length && isLow(text.charCodeAt(end)) && isHigh(text.charCodeAt(end - 1))) end--
  return {
    before: (start > 0 ? '…' : '') + oneLine(text.slice(start, from)),
    match: oneLine(text.slice(from, to)),
    after: oneLine(text.slice(to, end)) + (end < text.length ? '…' : '')
  }
}

/**
 * A long list whose items are made when they are asked for. A search for a letter finds a match in every other word of a
 * book: kept as numbers, those take a fraction of what an object each takes.
 */
export class LazyList<T> {
  constructor(
    readonly length: number,
    /** The item at `i` (0 to length - 1). */
    readonly at: (i: number) => T
  ) {}

  /** The first `n` items, or all of them. */
  first(n = this.length): T[] {
    return Array.from({ length: Math.min(n, this.length) }, (_, i) => this.at(i))
  }
}

/** Matches as numbers: where each starts, then where it ends. */
export function packed(matches: Match[]): Uint32Array {
  const out = new Uint32Array(matches.length * 2)
  matches.forEach((m, i) => out.set([m.from, m.to], i * 2))
  return out
}

export interface ReplacePlan {
  /** The new text, as the computer will keep it once saved. */
  text: string
  /** How many matches change (a match that already reads as the replacement is no change). */
  count: number
  changes: LazyList<Change>
}

/** One change of a plan. Its snippets are made when they are asked for: few of them are shown. */
export class Change {
  constructor(
    private readonly text: string,
    private readonly match: Match,
    private readonly next: string,
    private readonly placed: Match,
    private readonly radius: number
  ) {}

  /** The match in the text as it is. */
  get before(): Snippet {
    return snippet(this.text, this.match.from, this.match.to, this.radius)
  }

  /** The replacement in the new text. */
  get after(): Snippet {
    return snippet(this.next, this.placed.from, this.placed.to, this.radius)
  }
}

const NO_CHANGES = new LazyList<Change>(0, () => undefined as never)

/**
 * What Replace all does to one text: the new text (the replacement normalised once, the way the computer saves text),
 * how many matches change, and a before and after snippet for each change.
 */
export function planReplace(text: string, query: string, opts: SearchOptions, replacement: string, radius = 40): ReplacePlan {
  const rep = computerText(replacement)
  const changing = findMatches(text, query, opts).filter((m) => text.slice(m.from, m.to) !== rep)
  if (!changing.length) return { text, count: 0, changes: NO_CHANGES }
  const next = replaceMatches(text, changing, rep)
  const places = packed(changing)
  // Where each one is in the new text.
  const placed = new Uint32Array(changing.length)
  let shift = 0
  changing.forEach((m, i) => {
    placed[i] = m.from + shift
    shift += rep.length - (m.to - m.from)
  })
  const changes = new LazyList(changing.length, (i) => new Change(text, { from: places[i * 2], to: places[i * 2 + 1] }, next, { from: placed[i], to: placed[i] + rep.length }, radius))
  return { text: computerText(next), count: changes.length, changes }
}
