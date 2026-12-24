// Document folders (0.80.0): splits a file's text into chunks of about CHUNK_CHARS characters at natural breaks
// (headings, blank lines), keeps the lines each came from, and repeats a little of the previous chunk so a passage cut at a
// boundary is still found. Markdown chunks start with the headings they sit under.
import { cutAt } from '@shared/tools'
import type { OfficeKind, OfficePart } from '../pdf/office'

export const CHUNK_CHARS = 1200
export const CHUNK_MAX = 1800
const OVERLAP_CHARS = 200

export interface TextChunk {
  text: string
  /** 1-based first and last line. */
  line0: number
  line1: number
}

export interface PageChunk {
  text: string
  page: number
}

interface Block {
  lines: string[]
  start: number
  /** The Markdown heading path in force (for the chunk's first line). */
  heading: string
  /** A heading starts here: never carry overlap across it. */
  hard: boolean
}

const HEADING = /^(#{1,6})\s+(.+?)\s*#*\s*$/

/** Splits lines into blocks at blank lines (and, in Markdown, before headings). */
function blocksOf(lines: string[], markdown: boolean): Block[] {
  const blocks: Block[] = []
  const path: string[] = []
  let cur: Block | null = null
  let fence = false
  const close = (): void => {
    if (cur && cur.lines.some((l) => l.trim())) blocks.push(cur)
    cur = null
  }
  lines.forEach((line, i) => {
    if (markdown && /^\s*(```|~~~)/.test(line)) fence = !fence
    const h = markdown && !fence ? line.match(HEADING) : null
    if (h) {
      close()
      const level = h[1].length
      path.length = level - 1
      path[level - 1] = h[2]
      cur = { lines: [line], start: i + 1, heading: path.filter(Boolean).slice(0, -1).join(' > '), hard: true }
      return
    }
    if (!line.trim() && !fence) {
      close()
      return
    }
    cur ??= { lines: [], start: i + 1, heading: path.filter(Boolean).join(' > '), hard: false }
    cur.lines.push(line)
  })
  close()
  return blocks
}

/** Cuts one very long line into pieces of at most `max` characters, at a space when there is one. */
function cutLine(line: string, max: number): string[] {
  const out: string[] = []
  let rest = line
  while (rest.length > max) {
    let at = rest.lastIndexOf(' ', max)
    if (at < max / 2) at = cutAt(rest, max)
    out.push(rest.slice(0, at))
    rest = rest.slice(at).replace(/^ /, '')
  }
  out.push(rest)
  return out
}

/** Chunks of a text file. `ext` decides whether Markdown headings count. */
export function chunkText(text: string, ext: string): TextChunk[] {
  const markdown = ['md', 'markdown', 'mdx', 'rst', 'org', 'adoc'].includes(ext)
  const lines = text.replace(/\r\n?/g, '\n').split('\n')
  const chunks: TextChunk[] = []
  // The chunk being built: its lines with their numbers.
  let buf: { line: string; n: number }[] = []
  let heading = ''
  let size = 0
  const flush = (): void => {
    if (!buf.some((l) => l.line.trim())) {
      buf = []
      size = 0
      return
    }
    const body = buf.map((l) => l.line).join('\n')
    chunks.push({ text: heading ? `${heading}\n${body}` : body, line0: buf[0].n, line1: buf[buf.length - 1].n })
    buf = []
    size = 0
  }
  /** Starts the next chunk with the last lines of the one just closed. */
  const carry = (prev: { line: string; n: number }[]): void => {
    const keep: { line: string; n: number }[] = []
    let n = 0
    for (let i = prev.length - 1; i >= 0 && n + prev[i].line.length <= OVERLAP_CHARS; i--) {
      keep.unshift(prev[i])
      n += prev[i].line.length + 1
    }
    if (keep.length === prev.length) return
    buf = keep
    size = n
  }
  for (const b of blocksOf(lines, markdown)) {
    const blockSize = b.lines.reduce((a, l) => a + l.length + 1, 0)
    if (b.hard || (size && size + blockSize > CHUNK_CHARS)) {
      const prev = buf
      flush()
      if (!b.hard && blockSize <= CHUNK_CHARS) carry(prev)
      heading = b.heading
    }
    if (!buf.length) heading = b.heading
    else if (size) {
      buf.push({ line: '', n: b.start - 1 })
      size += 1
    }
    for (let j = 0; j < b.lines.length; j++) {
      const n = b.start + j
      for (const piece of cutLine(b.lines[j], CHUNK_MAX)) {
        if (size && size + piece.length > CHUNK_MAX) {
          const prev = buf
          flush()
          carry(prev)
          heading = b.heading
        }
        buf.push({ line: piece, n })
        size += piece.length + 1
      }
    }
  }
  flush()
  return chunks
}

/** Chunks of a PDF, page by page (a page longer than CHUNK_MAX is split at paragraphs). */
export function chunkPages(pages: { page: number; text: string }[]): PageChunk[] {
  const out: PageChunk[] = []
  for (const p of pages) {
    const t = p.text.trim()
    if (!t || t.startsWith('(no readable text') || t.startsWith('(this page could not')) continue
    for (const c of chunkText(t, 'txt')) out.push({ text: c.text, page: p.page })
  }
  return out
}

/**
 * Chunks of an Office file: slide by slide with the slide number as the page, sheet by sheet with the sheet's name
 * on every chunk, a Word document as one text. No line numbers: these files have none to open at.
 */
export function chunkOffice(kind: OfficeKind, parts: OfficePart[]): { text: string; page?: number }[] {
  return parts.flatMap((p, i) =>
    chunkText(p.text, 'txt').map((c) => {
      if (kind === 'pptx') return { text: c.text, page: i + 1 }
      return { text: kind === 'xlsx' ? `[sheet ${p.label}]\n${c.text}` : c.text }
    })
  )
}
