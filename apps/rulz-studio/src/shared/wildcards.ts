// Wildcards: `{beach|city|forest}` picks one of its options and `__hair__` picks a line of a saved list, once per picture
// of a batch. Pure code with no node imports: the window and the main process use the same rules.
//
// The picks are made by a small seeded generator, never Math.random: the same pattern, lists, seed and picture number
// always give the same text, so a batch can be made again from what its pictures keep (LibraryItem.promptPattern).
import type { PickMode, PromptPattern } from './types'

export type { PickMode, PromptPattern }

/** Jobs one queue.submitList of the window may hold (the same as the Create page's largest batch). */
export const PROMPT_BATCH_MAX = 64

export const WILDCARD_NAME_MAX = 40
export const WILDCARD_LINES_MAX = 2000
export const WILDCARD_LINE_MAX = 1000
export const MAX_WILDCARD_LISTS = 200

export interface WildcardList {
  id: string
  name: string
  lines: string[]
}

export interface ParsedGroup {
  /** What the group looked like in the text: `{a|b}` or `__hair__`. */
  label: string
  /** The options, each once, in the order they first appear. */
  options: string[]
}
export type ParsedPattern = { parts: (string | ParsedGroup)[] }

// A list name is written between double underscores: letters (any script), digits, spaces, `-` and a single `_` inside;
// it starts and ends with a letter or digit.
const NAME_BODY = String.raw`[\p{L}\p{N}](?:(?:[\p{L}\p{N} \-]|_(?!_))*[\p{L}\p{N}])?`
const NAME_RE = new RegExp(`^${NAME_BODY}$`, 'u')
const nameTokenRe = (): RegExp => new RegExp(`__(${NAME_BODY})__`, 'gu')

const OFF_NOTE = 'If the braces belong to your prompt, turn wildcards off.'

function short(s: string, max = 40): string {
  const chars = Array.from(s.replace(/\s+/g, ' '))
  return chars.length > max ? `${chars.slice(0, max - 3).join('')}...` : chars.join('')
}

/** The text of a list line, as it is kept: trimmed, empty lines dropped. */
export function cleanLines(lines: readonly string[]): string[] {
  return lines.map((l) => l.trim()).filter((l) => l !== '')
}

/** One plain sentence when the list name cannot be used, else null. The name is checked as given (no trimming). */
export function wildcardNameProblem(name: string): string | null {
  if (typeof name !== 'string' || name === '') return 'Give the list a name.'
  if (Array.from(name).length > WILDCARD_NAME_MAX) return `A list name is at most ${WILDCARD_NAME_MAX} characters.`
  if (!NAME_RE.test(name)) {
    return 'A list name has letters, digits, spaces, - and _ only, and starts and ends with a letter or digit.'
  }
  return null
}

/** One plain sentence when the lines of a list cannot be kept, else null. Lines are trimmed and empty ones dropped first. */
export function wildcardLinesProblem(lines: readonly string[]): string | null {
  const clean = cleanLines(lines)
  if (clean.length === 0) return 'Write at least one line.'
  if (clean.length > WILDCARD_LINES_MAX) return `A list holds at most ${WILDCARD_LINES_MAX.toLocaleString('en-US')} lines.`
  for (let i = 0; i < clean.length; i++) {
    const line = clean[i]
    if (Array.from(line).length > WILDCARD_LINE_MAX) return `Line ${i + 1} is longer than ${WILDCARD_LINE_MAX.toLocaleString('en-US')} characters.`
    if (/[{}]/.test(line) || nameTokenRe().test(line)) {
      return `Line ${i + 1} has a { or } or a __name__ in it. A line cannot hold another wildcard.`
    }
  }
  return null
}

function unique(options: string[]): string[] {
  return [...new Set(options)]
}

/** Splits a prompt into plain text and groups. Throws an Error with one plain sentence for anything it cannot use. */
export function parsePattern(text: string, lists: readonly WildcardList[]): ParsedPattern {
  const byName = new Map<string, WildcardList>()
  for (const l of lists) if (!byName.has(l.name.toLowerCase())) byName.set(l.name.toLowerCase(), l)
  const parts: (string | ParsedGroup)[] = []
  const pushText = (s: string): void => {
    if (s === '') return
    const last = parts[parts.length - 1]
    if (typeof last === 'string') parts[parts.length - 1] = last + s
    else parts.push(s)
  }
  /** Plain text between braces: finds the `__name__` groups in it. */
  const pushPlain = (s: string): void => {
    const re = nameTokenRe()
    let at = 0
    for (let m = re.exec(s); m; m = re.exec(s)) {
      pushText(s.slice(at, m.index))
      const name = m[1]
      const list = byName.get(name.toLowerCase())
      if (!list) throw new Error(`There is no wildcard list named "${short(name)}".`)
      const lines = cleanLines(list.lines)
      if (lines.length === 0) throw new Error(`The wildcard list "${short(list.name)}" has no lines.`)
      if (lines.some((l) => /[{}]/.test(l) || nameTokenRe().test(l))) {
        throw new Error(`The wildcard list "${short(list.name)}" has a line with a { or } or a __name__ in it. A line cannot hold another wildcard.`)
      }
      parts.push({ label: m[0], options: unique(lines) })
      at = m.index + m[0].length
    }
    pushText(s.slice(at))
  }

  let plain = 0
  for (let i = 0; i < text.length; i++) {
    const c = text[i]
    if (c === '}') {
      throw new Error(`There is a } with no { before it, near "${short(text.slice(Math.max(0, i - 15), i + 15))}". ${OFF_NOTE}`)
    }
    if (c !== '{') continue
    // a group: up to the first } (a { before it is a nested group)
    let end = -1
    for (let j = i + 1; j < text.length; j++) {
      if (text[j] === '}') {
        end = j
        break
      }
      if (text[j] === '{') {
        throw new Error(`A { inside braces is not allowed, near "${short(text.slice(i, j + 15))}". ${OFF_NOTE}`)
      }
    }
    if (end < 0) throw new Error(`The { at "${short(text.slice(i))}" is never closed with a }. ${OFF_NOTE}`)
    const inner = text.slice(i + 1, end)
    if (!inner.includes('|')) {
      throw new Error(`"${short(text.slice(i, end + 1))}" has no | in it. Braces need at least two options with a | between them, like {a|b}. ${OFF_NOTE}`)
    }
    if (nameTokenRe().test(inner)) {
      throw new Error(`A list name cannot go inside braces, near "${short(text.slice(i, end + 1))}". Put it outside the braces. ${OFF_NOTE}`)
    }
    pushPlain(text.slice(plain, i))
    parts.push({ label: text.slice(i, end + 1), options: unique(inner.split('|')) })
    plain = end + 1
    i = end
  }
  pushPlain(text.slice(plain))
  return { parts }
}

const groupsOf = (p: ParsedPattern): ParsedGroup[] => p.parts.filter((x): x is ParsedGroup => typeof x !== 'string')

/** How many groups the pattern has (none: the text is just text). */
export function groupCount(p: ParsedPattern): number {
  return groupsOf(p).length
}

/** The number of different texts the groups can make: the product of each group's distinct options. Saturates at
 *  Number.MAX_SAFE_INTEGER instead of overflowing. */
export function combinationCount(p: ParsedPattern): number {
  let total = 1
  for (const g of groupsOf(p)) total = Math.min(Number.MAX_SAFE_INTEGER, total * g.options.length)
  return total
}

function render(p: ParsedPattern, pick: (g: ParsedGroup, n: number) => string): string {
  let n = 0
  return p.parts.map((x) => (typeof x === 'string' ? x : pick(x, n++))).join('')
}

// ---- the generator --------------------------------------------------------------------------------------------------------
/** A 32-bit hash of a string (xmur3). */
function hashString(s: string): number {
  let h = 1779033703 ^ s.length
  for (let i = 0; i < s.length; i++) {
    h = Math.imul(h ^ s.charCodeAt(i), 3432918353)
    h = (h << 13) | (h >>> 19)
  }
  h = Math.imul(h ^ (h >>> 16), 2246822507)
  h = Math.imul(h ^ (h >>> 13), 3266489909)
  return (h ^ (h >>> 16)) >>> 0
}

/** mulberry32: numbers in 0 <= x < 1 from a 32-bit state. */
function mulberry32(state: number): () => number {
  let a = state >>> 0
  return () => {
    a = (a + 0x6d2b79f5) >>> 0
    let t = a
    t = Math.imul(t ^ (t >>> 15), t | 1)
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61)
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296
  }
}

/** The generator of picture `index` of a batch with this first seed. The seed and the index are hashed as decimal
 *  text, so a seed above 2^32 counts fully and (seed 5, picture 1) is not (seed 6, picture 0). */
export function pickerFor(seed: number, index: number): () => number {
  return mulberry32(hashString(`${seed}:${index}`))
}

/** `count` texts, one per picture, each group picking by chance: picture i always gets the same picks for the same seed. */
export function expandRandom(p: ParsedPattern, seed: number, count: number): string[] {
  const out: string[] = []
  for (let i = 0; i < count; i++) {
    const rand = pickerFor(seed, i)
    out.push(render(p, (g) => g.options[Math.floor(rand() * g.options.length)]))
  }
  return out
}

/** Every combination once; the last group changes fastest. Throws above PROMPT_BATCH_MAX, naming the count. */
export function expandEvery(p: ParsedPattern): string[] {
  const total = combinationCount(p)
  if (total > PROMPT_BATCH_MAX) {
    const many = total > 1_000_000 ? 'over a million' : String(total)
    throw new Error(
      `This makes ${many} different prompts, but one batch holds at most ${PROMPT_BATCH_MAX}. Take out some options, or choose Random.`
    )
  }
  const groups = groupsOf(p)
  const at = groups.map(() => 0)
  const out: string[] = []
  for (let k = 0; k < total; k++) {
    out.push(render(p, (g, n) => g.options[at[n]]))
    // the odometer: the last group moves first
    for (let n = groups.length - 1; n >= 0; n--) {
      if (++at[n] < groups[n].options.length) break
      at[n] = 0
    }
  }
  return out
}

/** The text of one picture of a random batch: the same as expandRandom(p, seed, index + 1)[index], made without the others. */
export function expandOne(p: ParsedPattern, seed: number, index: number): string {
  const rand = pickerFor(seed, index)
  return render(p, (g) => g.options[Math.floor(rand() * g.options.length)])
}

/** The first combination (each group's first option): what an "every combination" batch starts with. No limit applies. */
export function expandFirst(p: ParsedPattern): string {
  return render(p, (g) => g.options[0])
}
