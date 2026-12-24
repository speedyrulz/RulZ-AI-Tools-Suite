import type { NovelAction } from '@shared/novel'
import type { WritingAlt, WritingJob } from '@shared/phone'
import { diffTokens } from './wordDiff'

// Keeping only parts of an AI result (docs/PLAN-ten-features.md, F4). Pure. These always hold:
// 1. Everything ticked gives exactly the text the computer made (alt.text).
// 2. Nothing ticked gives exactly the original scene.
// 3. The text before and after the changed place is never touched.
// 4. A draft is only split when the scene was blank: it replaces the whole scene.
// 5. What can't be put together again exactly is not split at all.

/** Where a result goes in the scene: `before + lead + gen + tail + after` is the scene as the computer made it. */
export interface Region {
  original: string
  before: string
  /** The line breaks the computer puts between the scene and the new text. */
  lead: string
  /** What the new text replaces (rewrite, expand, condense); '' when it is only put in. */
  old: string
  gen: string
  tail: string
  after: string
  /** The new text is the whole scene (Draft scene). */
  whole: boolean
}

/**
 * The place of a result, by the same rule as applyResult in the desktop's src/shared/novelRun.ts. Null unless it gives
 * the computer's text to the letter.
 */
export function regionOf(request: Pick<WritingJob['request'], 'action' | 'cursor' | 'selection'>, alt: Pick<WritingAlt, 'text' | 'generated'>, original: string): Region | null {
  const { action } = request
  const gen = alt.generated.trim()
  const clamp = (n: number, from = 0): number => Math.max(from, Math.min(n, original.length))
  let r: Region
  if (action === 'draftScene') {
    r = { original, before: '', lead: '', old: original, gen, tail: '', after: '', whole: true }
  } else if (isPassageAction(action)) {
    if (!request.selection) return null
    const from = clamp(request.selection.from)
    const to = clamp(request.selection.to, from)
    r = { original, before: original.slice(0, from), lead: '', old: original.slice(from, to), gen, tail: '', after: original.slice(to), whole: false }
  } else {
    const cursor = clamp(Math.round(request.cursor) || 0)
    const before = original.slice(0, cursor)
    const after = original.slice(cursor)
    const lead = before.length === 0 || before.endsWith('\n\n') ? '' : before.endsWith('\n') ? '\n' : '\n\n'
    const tail = after.length === 0 || after.startsWith('\n\n') ? '' : after.startsWith('\n') ? '\n' : '\n\n'
    r = { original, before, lead, old: '', gen, tail, after, whole: false }
  }
  return gen && r.before + r.lead + r.gen + r.tail + r.after === alt.text ? r : null
}

/** Actions that replace the selected passage. */
const isPassageAction = (action: NovelAction): boolean => action === 'rewrite' || action === 'expand' || action === 'condense'

/** The scene with `part` as the new text. A blank part changes nothing. */
export function sceneWith(r: Region, part: string): string {
  return part.trim() ? r.before + r.lead + part + r.tail + r.after : r.original
}

// ---- parts to tick -------------------------------------------------------------------------------------------------

/** A paragraph of the new text and the line breaks after it. */
export interface Paragraph {
  text: string
  gap: string
}

/** A stretch of the passage: the same in both (`part` null), or a change with its own tick. */
export interface Stretch {
  part: number | null
  old: string
  new: string
}

export type Split = { kind: 'paragraphs'; count: number; paragraphs: Paragraph[] } | { kind: 'sentences'; count: number; stretches: Stretch[]; head: string; tail: string }

/** The parts of a result, or null when there is nothing to choose between (or it can't be split safely). */
export function splitRegion(r: Region): Split | null {
  if (r.whole ? r.original.trim() !== '' : r.old !== '') return r.whole ? null : splitPassage(r)
  const paragraphs = splitParagraphs(r.gen)
  return paragraphs.length > 1 ? { kind: 'paragraphs', count: paragraphs.length, paragraphs } : null
}

/** Splits at blank lines. An indent stays with its paragraph; `text + gap` joined gives the text back. */
export function splitParagraphs(text: string): Paragraph[] {
  const out: Paragraph[] = []
  let at = 0
  for (const m of text.matchAll(/(?:[^\S\n]*\n){2,}/g)) {
    // (Blank lines at the very start or end belong to no paragraph of their own.)
    if (m.index === at || m.index + m[0].length === text.length) continue
    out.push({ text: text.slice(at, m.index), gap: m[0] })
    at = m.index + m[0].length
  }
  if (at < text.length) out.push({ text: text.slice(at), gap: '' })
  return out
}

function splitPassage(r: Region): Split | null {
  const core = r.old.trim()
  const head = r.old.slice(0, r.old.length - r.old.trimStart().length)
  const tail = core ? r.old.slice(head.length + core.length) : ''
  const { runs, tooBig } = diffTokens(splitSentences(core), splitSentences(r.gen))
  if (tooBig) return null
  const stretches: Stretch[] = []
  let count = 0
  for (const run of runs) {
    const text = run.items.join('')
    if (run.kind === 'same') {
      stretches.push({ part: null, old: text, new: text })
      continue
    }
    let last = stretches[stretches.length - 1]
    if (!last || last.part === null) stretches.push((last = { part: count++, old: '', new: '' }))
    if (run.kind === 'del') last.old += text
    else last.new += text
  }
  return count > 1 ? { kind: 'sentences', count, stretches, head, tail } : null
}

/**
 * The new text with only the ticked parts; '' (paragraphs) or the old passage (sentences) when nothing is ticked.
 *
 * Sentences keep the white space after them, and a change is always swapped as a whole, so what meets in the result also
 * met in the old or in the new passage: nothing is glued together, and no line break is lost or doubled.
 */
export function partWith(r: Region, split: Split, ticks: readonly boolean[]): string {
  const on = (i: number): boolean => ticks[i] !== false
  const all = Array.from({ length: split.count }, (_, i) => on(i))
  if (all.every(Boolean)) return r.gen
  if (split.kind === 'paragraphs') {
    const kept = split.paragraphs.filter((_, i) => on(i))
    return kept.map((p, i) => (i < kept.length - 1 ? p.text + p.gap : p.text)).join('')
  }
  if (!all.some(Boolean)) return r.old
  // The white space around the old passage stays: only the whole result, as the computer made it, goes without it.
  return split.head + split.stretches.map((s) => (s.part === null || on(s.part) ? s.new : s.old)).join('') + split.tail
}

/** What a change does to the line breaks after it, which the marked words don't show. */
export function breakChange(before: string, after: string): string {
  if (!before.trim() || !after.trim()) return ''
  const breaks = (s: string): number => (s.slice(s.trimEnd().length).match(/\r\n?|\n/g) ?? []).length
  const [was, is] = [breaks(before), breaks(after)]
  return was > is ? (is ? 'Fewer line breaks after this' : 'No line break after this') : was < is ? (was ? 'More line breaks after this' : 'Line break after this') : ''
}

// ---- sentences -----------------------------------------------------------------------------------------------------

const ENDS = '.!?…‽؟۔।॥'
const CJK_ENDS = '。！？｡'
const CLOSERS = '"\'”’»›)]}*_」』）》】〉'
const OPENERS = '"\'“‘„«‹([{*_「『（《【〈¿¡'
/** What opens speech, and what ends it. No sentence ends inside speech, so a quotation mark never loses its pair. */
const SPEECH: Record<string, string> = { '"': '"', "'": "'", '‘': '’', '‚': '‘’', '“': '”', '„': '“”', '«': '»', '»': '«', '「': '」', '『': '』' }
/** Single quotation marks are apostrophes too: these open speech only before a word, and end it only after one. */
const SINGLE = '\'‘’'
const opensSpeech = (text: string, i: number): boolean => {
  if (!SPEECH[text[i]]) return false
  if (text[i] !== "'" && text[i] !== '‘') return true
  const [before, next] = [text[i - 1] ?? ' ', text[i + 1] ?? ' ']
  return (/\s/.test(before) || OPENERS.includes(before) || before === '—' || before === '–') && !/\s/.test(next)
}
const endsSpeech = (text: string, i: number, marks: string): boolean => marks.includes(text[i]) && !(SINGLE.includes(text[i]) && /[\p{L}\p{N}]/u.test(text[i + 1] ?? ''))
const ABBREVIATIONS = new Set(
  'mr mrs ms mx dr prof st sr jr rev hon capt cpt lt col gen sgt cmdr maj pvt gov sen rep pres supt insp messrs mme mlle mt ft vs etc al approx dept est inc ltd co corp vol ch pg pp fig ca cf eg ie bzw usw nr hr fr abb bd ggf evtl sog sra srta ud uds dña av bld blvd ave jan feb mar apr jun jul aug sep sept oct nov dec'.split(' ')
)

/** A full stop that may not end a sentence: after an abbreviation, or an initial ("J. R. Smith", "z. B."). */
function isAbbreviation(text: string, dot: number): boolean {
  if (text[dot] !== '.' || text[dot - 1] === '.') return false
  const word = /[\p{L}.]+$/u.exec(text.slice(Math.max(0, dot - 20), dot))?.[0] ?? ''
  return /(?:^|\.)\p{L}$/u.test(word) || ABBREVIATIONS.has(word.toLowerCase())
}

/**
 * Splits a text in sentences, each with the white space after it, so joined they are the text again. Where it is not
 * clear that a sentence ends, two stay together: that only makes the parts larger.
 */
export function splitSentences(text: string): string[] {
  const out: string[] = []
  let from = 0
  const cut = (at: number): void => {
    if (at > from) out.push(text.slice(from, at))
    from = at
  }
  let speechEnd = ''
  let i = 0
  while (i < text.length) {
    const c = text[i]
    if (/\s/.test(c)) {
      let j = i + 1
      while (j < text.length && /\s/.test(text[j])) j++
      if (/[\n\r\u2028\u2029]/.test(text.slice(i, j))) {
        // A speech that goes on in the next paragraph is not closed in this one.
        speechEnd = ''
        cut(j)
      } else if (!speechEnd && endsHere(text, from, i) && !goesOn(text, j)) cut(j)
      i = j
      continue
    }
    if (speechEnd) {
      if (endsSpeech(text, i, speechEnd)) {
        speechEnd = ''
        // 「…。」「…」: one speech right after another.
        if (CJK_ENDS.includes(text[i - 1]) && '「『“'.includes(text[i + 1] ?? ' ')) cut(i + 1)
      }
    } else if (opensSpeech(text, i)) speechEnd = SPEECH[c]
    else if (CJK_ENDS.includes(c)) {
      // These end a sentence without a space after them.
      const next = text[i + 1] ?? ''
      if (next && !/\s/.test(next) && !CJK_ENDS.includes(next) && !ENDS.includes(next) && !CLOSERS.includes(next)) cut(i + 1)
    }
    i++
  }
  cut(text.length)
  return out
}

/** Whether the text up to `at` (white space follows) ends a sentence. */
function endsHere(text: string, from: number, at: number): boolean {
  let i = at - 1
  while (i > from && CLOSERS.includes(text[i])) i--
  return i >= from && (CJK_ENDS.includes(text[i]) || (ENDS.includes(text[i]) && !isAbbreviation(text, i)))
}

/** Whether what starts at `at` goes on with the sentence before: a small letter ("“Go!” she said", "well... maybe"). */
function goesOn(text: string, at: number): boolean {
  let i = at
  while (i < text.length && OPENERS.includes(text[i])) i++
  return /^\p{Ll}/u.test(text.slice(i, i + 2))
}

// ---- what the owner chose ------------------------------------------------------------------------------------------

/** What is kept of a choice: the parts left out (of how many), and the text typed over them. */
export interface PickState {
  off: number[]
  of: number
  edit?: string
}

/** An alternative as it can be chosen from. `region` null: only as a whole, as the computer made it. */
export interface Parts {
  alt: WritingAlt
  original: string | null
  region: Region | null
  split: Split | null
}

export function partsOf(request: WritingJob['request'], alt: WritingAlt, original: string | null): Parts {
  const region = original === null ? null : regionOf(request, alt, original)
  return { alt, original, region, split: region && splitRegion(region) }
}

export interface Choice {
  ticks: boolean[]
  /** The new text by the ticks alone: what Edit starts from. */
  ticked: string
  edited: boolean
  /** The new text that goes in: typed by hand, or else by the ticks. */
  part: string
  /** The whole scene once this is accepted. */
  text: string
  /** The scene would stay as it is. */
  unchanged: boolean
}

export function choose({ alt, original, region, split }: Parts, pick: PickState | undefined): Choice {
  if (!region) return { ticks: [], ticked: alt.generated, edited: false, part: alt.generated, text: alt.text, unchanged: alt.text === original }
  // (Counted differently by another version of the app: those ticks mean nothing here.)
  const off = new Set(pick && split && pick.of === split.count ? pick.off : [])
  const ticks = Array.from({ length: split?.count ?? 0 }, (_, i) => !off.has(i))
  const ticked = split ? partWith(region, split, ticks) : region.gen
  const edited = pick?.edit !== undefined
  const part = pick?.edit ?? ticked
  const text = edited || ticks.length === 0 || ticks.some(Boolean) ? sceneWith(region, part) : region.original
  return { ticks, ticked, edited, part, text, unchanged: text === region.original }
}
