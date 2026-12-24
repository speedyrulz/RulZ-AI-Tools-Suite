// The pure rules of reading aloud: what the voice is given, and how paragraphs are counted. No state, no engine.

export const SPEECH_RATES = [0.8, 1, 1.25, 1.5] as const
export const DEFAULT_SPEECH_RATE = 1
/** Android refuses longer text (TextToSpeech.getMaxSpeechInputLength() is 4000); this is the fallback and the ceiling. */
export const DEFAULT_MAX_CHUNK = 3900

export function parseRate(value: unknown): number {
  return typeof value === 'number' && (SPEECH_RATES as readonly number[]).includes(value) ? value : DEFAULT_SPEECH_RATE
}

export function rateLabel(rate: number): string {
  return `${rate}x`
}

export type ReadingKind = 'scene' | 'chapter' | 'adventure' | 'other'

/** One part of a reading: a scene, a passage, a selection. */
export interface ReadingSection {
  /** Unique within the reading; an id already in it is not appended again. */
  id: string
  /** Spoken first, as a paragraph of its own. */
  title?: string | null
  /** Shown in the bar, and remembered in `skipped` when the section can't be loaded. */
  label: string
  /** Markdown allowed. A function is called when the reading gets near the section; throwing means "can't be read". */
  text: string | (() => Promise<string>)
  /** A 'scene' reading ends when another scene is opened; only 'adventure' readings outlive the project. */
  kind: ReadingKind
}

/** Plain text for the voice: the markers the voice would read out (or stumble on) are removed. */
export function stripMarkdown(text: string): string {
  return text
    .replace(/\r\n?/g, '\n')
    .replace(/```[^\n]*\n?/g, '')
    .replace(/!?\[([^\]\n]*)\]\([^)\n]*\)/g, '$1')
    .replace(/^[ \t]*(?:[-*_][ \t]*){3,}$/gm, '')
    .replace(/^[ \t]*#{1,6}[ \t]*/gm, '')
    .replace(/^[ \t]*(?:>[ \t]?)+/gm, '')
    .replace(/^[ \t]*[-*+][ \t]+/gm, '')
    .replace(/[*`~]+/g, '')
    // An underscore only counts as a marker at the edge of a word: snake_case stays as it is.
    .replace(/(^|[\s([{"'“”‘’«»„—–…])_+/g, '$1')
    .replace(/_+(?=$|[\s)\]}.,;:!?"'“”‘’«»—–…])/g, '')
    .replace(/[ \t]+/g, ' ')
    .replace(/[ \t]*\n[ \t]*/g, '\n')
    .replace(/\n{3,}/g, '\n\n')
    .trim()
}

/** Cuts one over-long piece at spaces (or, with none, anywhere) so that no part is longer than max. */
function hardSplit(piece: string, max: number): string[] {
  const out: string[] = []
  let rest = piece.trim()
  while (rest.length > max) {
    let cut = rest.lastIndexOf(' ', max)
    if (cut < max / 2) cut = max
    out.push(rest.slice(0, cut).trim())
    rest = rest.slice(cut).trim()
  }
  if (rest) out.push(rest)
  return out
}

/** A paragraph that is too long, in pieces of whole sentences, each no longer than max. */
function splitParagraph(paragraph: string, max: number): string[] {
  const sentences = paragraph.match(/[^.!?\u2026]+(?:[.!?\u2026]+["'\u201d\u2019)\]]*\s*|$)/g) ?? [paragraph]
  const out: string[] = []
  let current = ''
  const flush = (): void => {
    if (current.trim()) out.push(current.trim())
    current = ''
  }
  for (const s of sentences) {
    if (s.length > max) {
      flush()
      out.push(...hardSplit(s, max))
    } else if (current.length + s.length > max) {
      flush()
      current = s
    } else {
      current += s
    }
  }
  flush()
  return out
}

/** The paragraphs of a plain text, each as the pieces the voice takes: a paragraph over max is split at sentence ends. */
export function splitParagraphs(text: string, max: number = DEFAULT_MAX_CHUNK): string[][] {
  const limit = Math.max(50, Math.floor(max))
  const out: string[][] = []
  for (const paragraph of text.split(/\n\s*\n/)) {
    const p = paragraph.replace(/\s*\n\s*/g, ' ').trim()
    if (!p) continue
    out.push(p.length <= limit ? [p] : splitParagraph(p, limit))
  }
  return out
}

/** The pieces to queue, in order. Text must already be plain. */
export function splitIntoChunks(text: string, max: number = DEFAULT_MAX_CHUNK): string[] {
  return splitParagraphs(text, max).flat()
}

/** What gets queued for a text: markers removed, then chunks. */
export function prepareSpeech(text: string, max: number = DEFAULT_MAX_CHUNK): string[] {
  return splitIntoChunks(stripMarkdown(text), max)
}

/** The part of the text to read: the selection if there is one, else everything. */
export function textToRead(text: string, start: number, end: number): string {
  const a = Math.max(0, Math.min(start, end))
  const b = Math.min(text.length, Math.max(start, end))
  return b > a && text.slice(a, b).trim() ? text.slice(a, b) : text
}

/** A section as it is read: the title, then the text, markers removed, by paragraph. */
export function sectionParagraphs(title: string | null | undefined, text: string, max: number): string[][] {
  return [...splitParagraphs(stripMarkdown(title ?? ''), max), ...splitParagraphs(stripMarkdown(text), max)]
}
