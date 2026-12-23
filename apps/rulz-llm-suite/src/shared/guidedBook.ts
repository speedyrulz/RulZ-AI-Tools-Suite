// Guided writing S4 (12.7): the book model and the four writers. Pure: no Node or Electron imports, and this file is not
// synced to the phone. The zipping and the file publishing live in src/main/guided/bookFiles.ts.

import type { GuidedBookFormat, GuidedBookPreview } from './guided'

// ---------------------------------------------------------------------------------------------
// Types
// ---------------------------------------------------------------------------------------------

export const BOOK_MAX_CHARS = 20_000_000
export const BOOK_TOO_LONG_MESSAGE = 'The book is too long to export in one file.'

export interface BookScene {
  /** "Chapter 3, Scene 2": for messages only, never printed in the book. */
  label: string
  /** The chosen text, LF line endings. */
  text: string
}

export interface BookChapter {
  /** "Chapter 3: Night crossing" or "Chapter 3". */
  heading: string
  scenes: BookScene[]
}

export interface Book {
  title: string
  author: string | null
  language: string
  identifier: string
  chapters: BookChapter[]
  chars: number
  words: number
  /** Characters XML cannot hold, over title, author, headings and scene texts (Word and EPUB drop them). */
  illegalChars: number
}

/** Both versions of a scene's text, as main read them. null = could not be read. */
export interface BookSceneTexts {
  approved: string | null
  file: string | null
}

export interface BuildBookOptions {
  author: string | null
  language: string
  /** The request's choice for scenes that are 'changed' or 'unreadable'. */
  changed: 'approved' | 'file'
  /** guided.json's createdAt, for the stable identifier. */
  createdAt: string
}

export type BuildBookResult = { ok: true; book: Book } | { ok: false; error: string }

// ---------------------------------------------------------------------------------------------
// Pure SHA-256 (for the identifier; no Node crypto here)
// ---------------------------------------------------------------------------------------------

const PRIMES: number[] = (() => {
  const out: number[] = []
  for (let n = 2; out.length < 64; n++) {
    if (out.every((p) => n % p !== 0)) out.push(n)
  }
  return out
})()
const frac32 = (x: number): number => Math.floor((x - Math.floor(x)) * 4294967296) >>> 0
const SHA_K = PRIMES.map((p) => frac32(Math.cbrt(p)))
const SHA_H0 = PRIMES.slice(0, 8).map((p) => frac32(Math.sqrt(p)))

export function sha256Bytes(data: Uint8Array): Uint8Array {
  const h = SHA_H0.slice()
  const bitLen = data.length * 8
  const padded = new Uint8Array(((data.length + 9 + 63) >> 6) << 6)
  padded.set(data)
  padded[data.length] = 0x80
  const view = new DataView(padded.buffer)
  view.setUint32(padded.length - 8, Math.floor(bitLen / 4294967296))
  view.setUint32(padded.length - 4, bitLen >>> 0)
  const w = new Uint32Array(64)
  const rotr = (x: number, n: number): number => (x >>> n) | (x << (32 - n))
  for (let off = 0; off < padded.length; off += 64) {
    for (let i = 0; i < 16; i++) w[i] = view.getUint32(off + i * 4)
    for (let i = 16; i < 64; i++) {
      const s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >>> 3)
      const s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >>> 10)
      w[i] = (w[i - 16] + s0 + w[i - 7] + s1) >>> 0
    }
    let [a, b, c, d, e, f, g, hh] = h
    for (let i = 0; i < 64; i++) {
      const S1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25)
      const ch = (e & f) ^ (~e & g)
      const t1 = (hh + S1 + ch + SHA_K[i] + w[i]) >>> 0
      const S0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22)
      const maj = (a & b) ^ (a & c) ^ (b & c)
      const t2 = (S0 + maj) >>> 0
      hh = g
      g = f
      f = e
      e = (d + t1) >>> 0
      d = c
      c = b
      b = a
      a = (t1 + t2) >>> 0
    }
    h[0] = (h[0] + a) >>> 0
    h[1] = (h[1] + b) >>> 0
    h[2] = (h[2] + c) >>> 0
    h[3] = (h[3] + d) >>> 0
    h[4] = (h[4] + e) >>> 0
    h[5] = (h[5] + f) >>> 0
    h[6] = (h[6] + g) >>> 0
    h[7] = (h[7] + hh) >>> 0
  }
  const out = new Uint8Array(32)
  const ov = new DataView(out.buffer)
  h.forEach((v, i) => ov.setUint32(i * 4, v))
  return out
}

/** "urn:uuid:..." from a hash of the story's createdAt and the words "rulz-book": stable, holds no path or name. */
export function bookIdentifier(createdAt: string): string {
  const bytes = sha256Bytes(new TextEncoder().encode(`${createdAt}\nrulz-book`)).slice(0, 16)
  bytes[6] = (bytes[6] & 0x0f) | 0x50
  bytes[8] = (bytes[8] & 0x3f) | 0x80
  const hex = Array.from(bytes, (b) => b.toString(16).padStart(2, '0')).join('')
  return `urn:uuid:${hex.slice(0, 8)}-${hex.slice(8, 12)}-${hex.slice(12, 16)}-${hex.slice(16, 20)}-${hex.slice(20)}`
}

// ---------------------------------------------------------------------------------------------
// XML text
// ---------------------------------------------------------------------------------------------

function illegalXmlChar(code: number, lone: boolean): boolean {
  if (lone) return true
  if (code < 0x20) return code !== 0x09 && code !== 0x0a && code !== 0x0d
  return code === 0xfffe || code === 0xffff
}

/** Counts the characters XML 1.0 cannot hold (controls except tab/LF/CR, U+FFFE, U+FFFF, lone surrogates). */
export function countXmlIllegal(s: string): number {
  let n = 0
  for (const ch of s) {
    const code = ch.codePointAt(0) ?? 0
    if (illegalXmlChar(code, code >= 0xd800 && code <= 0xdfff)) n++
  }
  return n
}

/** Escapes & < > " ' and drops the characters XML cannot hold. `counter.n` is raised by the number dropped. */
export function xmlText(s: string, counter?: { n: number }): string {
  let out = ''
  for (const ch of s) {
    const code = ch.codePointAt(0) ?? 0
    if (illegalXmlChar(code, code >= 0xd800 && code <= 0xdfff)) {
      if (counter) counter.n++
      continue
    }
    switch (ch) {
      case '&':
        out += '&amp;'
        break
      case '<':
        out += '&lt;'
        break
      case '>':
        out += '&gt;'
        break
      case '"':
        out += '&quot;'
        break
      case "'":
        out += '&apos;'
        break
      default:
        out += ch
    }
  }
  return out
}

/** The one warning for Word and EPUB, or none. */
export function bookWarnings(book: Book, formats: readonly GuidedBookFormat[]): string[] {
  if (book.illegalChars <= 0) return []
  if (!formats.includes('docx') && !formats.includes('epub')) return []
  const n = book.illegalChars
  return [`${n} character${n === 1 ? '' : 's'} that Word and EPUB cannot hold ${n === 1 ? 'was' : 'were'} left out.`]
}

// ---------------------------------------------------------------------------------------------
// Blocks and the inline subset
// ---------------------------------------------------------------------------------------------

export interface Run {
  t: string
  b: boolean
  i: boolean
}

export type BookBlock =
  /** lines: each line is a list of runs. */
  | { kind: 'p'; lines: Run[][] }
  | { kind: 'h'; level: number; runs: Run[] }
  /** A break inside a scene. */
  | { kind: 'break' }

const ALNUM = /[\p{L}\p{N}]/u
const isAlnum = (ch: string | undefined): boolean => ch !== undefined && ALNUM.test(ch)
const isSpace = (ch: string | undefined): boolean => ch === undefined || /\s/.test(ch)

/** The index of the closing double marker, taking the last two of a run, or -1. The caller has checked that
 * s[from] is not a space; the other conditions do not depend on where the opener was. */
function findDouble(s: string, from: number, c: string): number {
  for (let k = from; k < s.length; k++) {
    if (s[k] === '\\') {
      k++
      continue
    }
    if (s[k] === c && s[k + 1] === c) {
      let e = k
      while (s[e + 2] === c) e++
      // a longer run: the closer is its last two characters
      k = e
      if (k > from && !isSpace(s[k - 1]) && (c === '*' || !isAlnum(s[k + 2]))) return k
      k = e + 1
    }
  }
  return -1
}

/** The index of the closing single marker, or -1. Same caller rule as findDouble. A double marker is stepped over;
 * a run of three that closes a double opened since `from` closes both, and its last character is the closer. */
function findSingle(s: string, from: number, c: string): number {
  let inDouble = false
  for (let k = from; k < s.length; k++) {
    if (s[k] === '\\') {
      k++
      continue
    }
    if (s[k] !== c) continue
    let after = k + 1
    while (s[after] === c) after++
    const run = after - k
    const closes = k > from && !isSpace(s[k - 1]) && (c === '*' || !isAlnum(s[after]))
    if (run === 1 && closes) return k
    if (run === 3 && inDouble && closes) return k + 2
    if (run === 2) {
      if (inDouble && closes) inDouble = false
      else if (!isSpace(s[after]) && (c === '*' || !isAlnum(s[k - 1]))) inDouble = true
    }
    k = after - 1
  }
  return -1
}

/** Beyond this depth of nested emphasis the rest is literal text (keeps the work linear and the stack small). */
const MAX_INLINE_DEPTH = 6

function walkInline(s: string, b: boolean, i: boolean, out: Run[], depth = 0): void {
  if (depth > MAX_INLINE_DEPTH) {
    if (s) out.push({ t: s, b, i })
    return
  }
  let buf = ''
  const flush = (): void => {
    if (buf) {
      out.push({ t: buf, b, i })
      buf = ''
    }
  }
  // "No valid closer at or after this position": once a search that could succeed has failed, a later opener of the
  // same kind cannot succeed either, so the line is scanned a bounded number of times, not once per marker.
  const dead: Record<string, number> = {}
  const search = (key: string, from: number, fn: () => number): number => {
    if (isSpace(s[from])) return -1
    if (key in dead && from >= dead[key]) return -1
    const r = fn()
    if (r < 0) dead[key] = key in dead ? Math.min(dead[key], from) : from
    return r
  }
  let p = 0
  while (p < s.length) {
    const c = s[p]
    if (c === '\\' && p + 1 < s.length && (s[p + 1] === '*' || s[p + 1] === '_' || s[p + 1] === '#')) {
      buf += s[p + 1]
      p += 2
      continue
    }
    if (c === '*' || c === '_') {
      const openOk = c === '*' || !isAlnum(s[p - 1])
      if (s[p + 1] === c) {
        const close = openOk ? search(c + c, p + 2, () => findDouble(s, p + 2, c)) : -1
        // "***No** he said*": the double closes first, so the single is the outer one.
        if (close >= 0 && s[p + 2] === c && s[p + 3] !== c && s[close - 1] !== c) {
          const outer = search(c, p + 1, () => findSingle(s, p + 1, c))
          if (outer > close) {
            flush()
            walkInline(s.slice(p + 1, outer), b, true, out, depth + 1)
            p = outer + 1
            continue
          }
        }
        if (close >= 0) {
          flush()
          walkInline(s.slice(p + 2, close), true, i, out, depth + 1)
          p = close + 2
          continue
        }
        buf += c + c
        p += 2
        continue
      }
      const close = openOk ? search(c, p + 1, () => findSingle(s, p + 1, c)) : -1
      if (close >= 0) {
        flush()
        walkInline(s.slice(p + 1, close), b, true, out, depth + 1)
        p = close + 1
        continue
      }
    }
    buf += c
    p++
  }
  flush()
}
/** `**bold**`, `__bold__`, `*italic*`, `_italic_` (word edges), `\*` `\_` `\#`; unmatched markers stay literal. */
export function parseInline(s: string): Run[] {
  const raw: Run[] = []
  walkInline(s, false, false, raw)
  const merged: Run[] = []
  for (const r of raw) {
    const last = merged[merged.length - 1]
    if (last && last.b === r.b && last.i === r.i) last.t += r.t
    else merged.push({ ...r })
  }
  return merged
}

export function normalizeLineEndings(text: string): string {
  return text.replace(/\r\n?/g, '\n')
}

const BREAK_BLOCK = /^(?:\*\*\*|\* \* \*|---|___)$/
const HEADING_LINE = /^(#{1,6}) +(.*)$/

/** Splits scene text into blocks by blank lines and understands the fixed subset of 12.7. */
export function bookBlocks(text: string): BookBlock[] {
  const lines = normalizeLineEndings(text).replace(/^﻿/, '').split('\n')
  const groups: string[][] = []
  let cur: string[] = []
  for (const line of lines) {
    if (line.trim() === '') {
      if (cur.length) groups.push(cur)
      cur = []
    } else {
      cur.push(line)
    }
  }
  if (cur.length) groups.push(cur)
  const blocks: BookBlock[] = []
  for (const g of groups) {
    if (g.length === 1 && BREAK_BLOCK.test(g[0].trim())) {
      blocks.push({ kind: 'break' })
      continue
    }
    let rest = g
    const hm = HEADING_LINE.exec(g[0])
    if (hm) {
      blocks.push({ kind: 'h', level: hm[1].length, runs: parseInline(hm[2].trim()) })
      rest = g.slice(1)
    }
    if (rest.length) blocks.push({ kind: 'p', lines: rest.map((l) => parseInline(l)) })
  }
  return blocks
}

/** A scene text as it goes into Markdown: as written, LF, without leading or trailing blank lines. */
export function markdownSceneText(text: string): string {
  return normalizeLineEndings(text)
    .replace(/^﻿/, '')
    .replace(/^(?:[ \t]*\n)+/, '')
    .replace(/(?:\n[ \t]*)+$/, '')
}

// ---------------------------------------------------------------------------------------------
// buildBook
// ---------------------------------------------------------------------------------------------

function countWords(s: string): number {
  const m = s.trim().match(/\S+/g)
  return m ? m.length : 0
}

export function buildBook(
  preview: Pick<GuidedBookPreview, 'title' | 'chapters'>,
  texts: Record<string, BookSceneTexts>,
  opts: BuildBookOptions
): BuildBookResult {
  const author = opts.author && opts.author.trim() ? opts.author.trim() : null
  const chapters: BookChapter[] = []
  let chars = 0
  let words = 0
  let illegal = countXmlIllegal(preview.title) + (author ? countXmlIllegal(author) : 0)
  for (const ch of preview.chapters) {
    illegal += countXmlIllegal(ch.heading)
    const scenes: BookScene[] = []
    for (const sc of ch.scenes) {
      const t = texts[sc.sceneId]
      const useApproved = sc.source === 'approved' || (sc.source === 'changed' && opts.changed === 'approved')
      const chosen = t ? (useApproved ? t.approved : t.file) : null
      if (chosen === null || chosen === undefined) {
        return {
          ok: false,
          error: useApproved
            ? `The approved text of ${sc.label} cannot be read.`
            : `The text of ${sc.label} cannot be read.`
        }
      }
      const text = normalizeLineEndings(chosen).replace(/^﻿/, '')
      chars += text.length
      if (chars > BOOK_MAX_CHARS) return { ok: false, error: BOOK_TOO_LONG_MESSAGE }
      words += countWords(text)
      illegal += countXmlIllegal(text)
      scenes.push({ label: sc.label, text })
    }
    chapters.push({ heading: ch.heading, scenes })
  }
  if (chapters.length === 0) return { ok: false, error: 'The book has no chapters.' }
  return {
    ok: true,
    book: {
      title: preview.title,
      author,
      language: opts.language,
      identifier: bookIdentifier(opts.createdAt),
      chapters,
      chars,
      words,
      illegalChars: illegal
    }
  }
}

// ---------------------------------------------------------------------------------------------
// Markdown and plain text
// ---------------------------------------------------------------------------------------------

const SCENE_BREAK = '* * *'

/** Scene texts of a chapter that are not empty. */
function nonEmptyScenes(ch: BookChapter): string[] {
  return ch.scenes.map((s) => markdownSceneText(s.text)).filter((t) => t.trim() !== '')
}

export function markdownBook(book: Book): string {
  const parts: string[] = []
  parts.push(book.author ? `# ${book.title}\nby ${book.author}` : `# ${book.title}`)
  for (const ch of book.chapters) {
    const sceneTexts = nonEmptyScenes(ch)
    const body = sceneTexts.join(`\n\n${SCENE_BREAK}\n\n`)
    parts.push(body ? `## ${ch.heading}\n\n${body}` : `## ${ch.heading}`)
  }
  return parts.join('\n\n') + '\n'
}

function runsPlain(runs: Run[]): string {
  return runs.map((r) => r.t).join('')
}

function plainScene(text: string): string {
  return bookBlocks(text)
    .map((b) => {
      if (b.kind === 'break') return SCENE_BREAK
      if (b.kind === 'h') return runsPlain(b.runs)
      return b.lines.map(runsPlain).join('\n')
    })
    .join('\n\n')
}

export function plainTextBook(book: Book): string {
  const parts: string[] = []
  parts.push(book.author ? `${book.title}\nby ${book.author}` : book.title)
  for (const ch of book.chapters) {
    const scenes = ch.scenes.map((s) => plainScene(s.text)).filter((t) => t !== '')
    const body = scenes.join(`\n\n${SCENE_BREAK}\n\n`)
    parts.push(body ? `${ch.heading}\n\n${body}` : ch.heading)
  }
  return parts.join('\n\n') + '\n'
}

// ---------------------------------------------------------------------------------------------
// Parts of a zip file
// ---------------------------------------------------------------------------------------------

export interface BookPart {
  name: string
  data: Uint8Array
  /** true = stored, not compressed (EPUB mimetype). */
  stored?: boolean
}

const enc = new TextEncoder()
const bytes = (s: string): Uint8Array => enc.encode(s)
const XML_DECL = '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>\n'

export function isoSeconds(d: Date): string {
  return d.toISOString().replace(/\.\d{3}Z$/, 'Z')
}

// ---------------------------------------------------------------------------------------------
// Word (.docx)
// ---------------------------------------------------------------------------------------------

const W_NS = 'http://schemas.openxmlformats.org/wordprocessingml/2006/main'

function wRun(r: Run): string {
  if (r.t === '') return ''
  const props = r.b || r.i ? `<w:rPr>${r.b ? '<w:b/>' : ''}${r.i ? '<w:i/>' : ''}</w:rPr>` : ''
  let inner = ''
  r.t.split('\t').forEach((piece, idx) => {
    if (idx > 0) inner += '<w:tab/>'
    if (piece !== '') inner += `<w:t xml:space="preserve">${xmlText(piece)}</w:t>`
  })
  return `<w:r>${props}${inner}</w:r>`
}

function wPara(style: string | null, content: string, extraPPr = ''): string {
  const ppr = style || extraPPr ? `<w:pPr>${style ? `<w:pStyle w:val="${style}"/>` : ''}${extraPPr}</w:pPr>` : ''
  return `<w:p>${ppr}${content}</w:p>`
}

function wBlocks(text: string): string {
  return bookBlocks(text)
    .map((b) => {
      if (b.kind === 'break') return wPara('SceneBreak', `<w:r><w:t>${SCENE_BREAK}</w:t></w:r>`)
      if (b.kind === 'h') return wPara('Heading2', b.runs.map(wRun).join(''))
      return wPara(null, b.lines.map((l) => l.map(wRun).join('')).join('<w:r><w:br/></w:r>'))
    })
    .join('')
}

export function docxDocumentXml(book: Book): string {
  let body = wPara('Title', wRun({ t: book.title, b: false, i: false }))
  if (book.author) body += wPara('Subtitle', wRun({ t: `by ${book.author}`, b: false, i: false }))
  for (const ch of book.chapters) {
    body += wPara('Heading1', wRun({ t: ch.heading, b: false, i: false }), '<w:pageBreakBefore/>')
    const scenes = ch.scenes.map((s) => wBlocks(s.text)).filter((x) => x !== '')
    body += scenes.join(wPara('SceneBreak', `<w:r><w:t>${SCENE_BREAK}</w:t></w:r>`))
  }
  return `${XML_DECL}<w:document xmlns:w="${W_NS}"><w:body>${body}</w:body></w:document>\n`
}

export function docxStylesXml(language: string): string {
  const lang = xmlText(language)
  const style = (id: string, name: string, ppr: string, rpr: string, extra = ''): string =>
    `<w:style w:type="paragraph" w:styleId="${id}"><w:name w:val="${name}"/>${extra}` +
    `${ppr ? `<w:pPr>${ppr}</w:pPr>` : ''}${rpr ? `<w:rPr>${rpr}</w:rPr>` : ''}</w:style>`
  return (
    `${XML_DECL}<w:styles xmlns:w="${W_NS}">` +
    `<w:docDefaults><w:rPrDefault><w:rPr><w:rFonts w:ascii="Georgia" w:hAnsi="Georgia" w:cs="Georgia"/>` +
    `<w:sz w:val="24"/><w:szCs w:val="24"/><w:lang w:val="${lang}"/></w:rPr></w:rPrDefault>` +
    `<w:pPrDefault><w:pPr><w:spacing w:after="160" w:line="276" w:lineRule="auto"/></w:pPr></w:pPrDefault></w:docDefaults>` +
    `<w:style w:type="paragraph" w:default="1" w:styleId="Normal"><w:name w:val="Normal"/><w:qFormat/>` +
    `<w:pPr><w:spacing w:after="160" w:line="276" w:lineRule="auto"/></w:pPr><w:rPr><w:sz w:val="24"/></w:rPr></w:style>` +
    style('Title', 'Title', '<w:keepNext/><w:spacing w:before="2400" w:after="240"/><w:jc w:val="center"/>', '<w:b/><w:sz w:val="56"/>', '<w:basedOn w:val="Normal"/><w:next w:val="Normal"/><w:qFormat/>') +
    style('Subtitle', 'Subtitle', '<w:spacing w:after="480"/><w:jc w:val="center"/>', '<w:i/><w:sz w:val="28"/>', '<w:basedOn w:val="Normal"/><w:next w:val="Normal"/><w:qFormat/>') +
    style('Heading1', 'heading 1', '<w:keepNext/><w:pageBreakBefore/><w:spacing w:before="480" w:after="240"/><w:outlineLvl w:val="0"/>', '<w:b/><w:sz w:val="36"/>', '<w:basedOn w:val="Normal"/><w:next w:val="Normal"/><w:qFormat/>') +
    style('Heading2', 'heading 2', '<w:keepNext/><w:spacing w:before="320" w:after="160"/><w:outlineLvl w:val="1"/>', '<w:b/><w:sz w:val="28"/>', '<w:basedOn w:val="Normal"/><w:next w:val="Normal"/><w:qFormat/>') +
    style('SceneBreak', 'Scene Break', '<w:spacing w:before="240" w:after="240"/><w:jc w:val="center"/>', '', '<w:basedOn w:val="Normal"/><w:next w:val="Normal"/>') +
    `</w:styles>\n`
  )
}

export function docxContentTypesXml(): string {
  return (
    `${XML_DECL}<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">` +
    `<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>` +
    `<Default Extension="xml" ContentType="application/xml"/>` +
    `<Override PartName="/word/document.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/>` +
    `<Override PartName="/word/styles.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.styles+xml"/>` +
    `<Override PartName="/docProps/core.xml" ContentType="application/vnd.openxmlformats-package.core-properties+xml"/>` +
    `</Types>\n`
  )
}

export function docxRootRelsXml(): string {
  return (
    `${XML_DECL}<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">` +
    `<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="word/document.xml"/>` +
    `<Relationship Id="rId2" Type="http://schemas.openxmlformats.org/package/2006/relationships/metadata/core-properties" Target="docProps/core.xml"/>` +
    `</Relationships>\n`
  )
}

export function docxDocumentRelsXml(): string {
  return (
    `${XML_DECL}<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">` +
    `<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/styles" Target="styles.xml"/>` +
    `</Relationships>\n`
  )
}

export function docxCoreXml(book: Book, now: Date): string {
  const t = isoSeconds(now)
  return (
    `${XML_DECL}<cp:coreProperties xmlns:cp="http://schemas.openxmlformats.org/package/2006/metadata/core-properties" ` +
    `xmlns:dc="http://purl.org/dc/elements/1.1/" xmlns:dcterms="http://purl.org/dc/terms/" ` +
    `xmlns:dcmitype="http://purl.org/dc/dcmitype/" xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance">` +
    `<dc:title>${xmlText(book.title)}</dc:title>` +
    (book.author ? `<dc:creator>${xmlText(book.author)}</dc:creator>` : '') +
    `<dc:language>${xmlText(book.language)}</dc:language>` +
    `<dcterms:created xsi:type="dcterms:W3CDTF">${t}</dcterms:created>` +
    `<dcterms:modified xsi:type="dcterms:W3CDTF">${t}</dcterms:modified>` +
    `</cp:coreProperties>\n`
  )
}

/** The parts of the .docx in zip order. */
export function docxParts(book: Book, now: Date): BookPart[] {
  return [
    { name: '[Content_Types].xml', data: bytes(docxContentTypesXml()) },
    { name: '_rels/.rels', data: bytes(docxRootRelsXml()) },
    { name: 'word/document.xml', data: bytes(docxDocumentXml(book)) },
    { name: 'word/_rels/document.xml.rels', data: bytes(docxDocumentRelsXml()) },
    { name: 'word/styles.xml', data: bytes(docxStylesXml(book.language)) },
    { name: 'docProps/core.xml', data: bytes(docxCoreXml(book, now)) }
  ]
}

// ---------------------------------------------------------------------------------------------
// EPUB 3
// ---------------------------------------------------------------------------------------------

const XHTML_NS = 'http://www.w3.org/1999/xhtml'
const EPUB_NS = 'http://www.idpf.org/2007/ops'

function hRun(r: Run): string {
  if (r.t === '') return ''
  let s = xmlText(r.t.replace(/\t/g, ' '))
  if (r.i) s = `<em>${s}</em>`
  if (r.b) s = `<strong>${s}</strong>`
  return s
}

function hBlocks(text: string): string {
  return bookBlocks(text)
    .map((b) => {
      if (b.kind === 'break') return '<hr class="break"/>'
      if (b.kind === 'h') return `<h3>${b.runs.map(hRun).join('')}</h3>`
      return `<p>${b.lines.map((l) => l.map(hRun).join('')).join('<br/>')}</p>`
    })
    .join('\n')
}

function xhtmlPage(book: Book, title: string, body: string): string {
  const lang = xmlText(book.language)
  return (
    `${XML_DECL}<!DOCTYPE html>\n<html xmlns="${XHTML_NS}" xmlns:epub="${EPUB_NS}" xml:lang="${lang}" lang="${lang}">\n` +
    `<head>\n<meta charset="utf-8"/>\n<title>${xmlText(title)}</title>\n<link rel="stylesheet" type="text/css" href="style.css"/>\n</head>\n` +
    `<body>\n${body}\n</body>\n</html>\n`
  )
}

export function chapterFileName(index: number): string {
  return `chapter-${String(index + 1).padStart(3, '0')}.xhtml`
}

export function epubTitleXhtml(book: Book): string {
  const by = book.author ? `\n<p class="author">by ${xmlText(book.author)}</p>` : ''
  return xhtmlPage(book, book.title, `<h1 class="title">${xmlText(book.title)}</h1>${by}`)
}

export function epubChapterXhtml(book: Book, index: number): string {
  const ch = book.chapters[index]
  const scenes = ch.scenes.map((s) => hBlocks(s.text)).filter((x) => x !== '')
  const body = `<h2>${xmlText(ch.heading)}</h2>\n` + scenes.join('\n<hr class="break"/>\n')
  return xhtmlPage(book, ch.heading, body)
}

export function epubNavXhtml(book: Book): string {
  const items = book.chapters
    .map((ch, i) => `<li><a href="${chapterFileName(i)}">${xmlText(ch.heading)}</a></li>`)
    .join('\n')
  return xhtmlPage(book, book.title, `<nav epub:type="toc" id="toc">\n<h1>Contents</h1>\n<ol>\n${items}\n</ol>\n</nav>`)
}

export function epubContainerXml(): string {
  return (
    `${XML_DECL}<container version="1.0" xmlns="urn:oasis:names:tc:opendocument:xmlns:container">\n` +
    `<rootfiles>\n<rootfile full-path="OEBPS/content.opf" media-type="application/oebps-package+xml"/>\n</rootfiles>\n</container>\n`
  )
}

export function epubOpf(book: Book, now: Date): string {
  const items = book.chapters
    .map((_, i) => `<item id="ch${String(i + 1).padStart(3, '0')}" href="${chapterFileName(i)}" media-type="application/xhtml+xml"/>`)
    .join('\n')
  const refs = book.chapters.map((_, i) => `<itemref idref="ch${String(i + 1).padStart(3, '0')}"/>`).join('\n')
  return (
    `${XML_DECL}<package xmlns="http://www.idpf.org/2007/opf" version="3.0" unique-identifier="bookid" xml:lang="${xmlText(book.language)}">\n` +
    `<metadata xmlns:dc="http://purl.org/dc/elements/1.1/">\n` +
    `<dc:identifier id="bookid">${xmlText(book.identifier)}</dc:identifier>\n` +
    `<dc:title>${xmlText(book.title)}</dc:title>\n` +
    (book.author ? `<dc:creator>${xmlText(book.author)}</dc:creator>\n` : '') +
    `<dc:language>${xmlText(book.language)}</dc:language>\n` +
    `<meta property="dcterms:modified">${isoSeconds(now)}</meta>\n</metadata>\n` +
    `<manifest>\n<item id="nav" href="nav.xhtml" media-type="application/xhtml+xml" properties="nav"/>\n` +
    `<item id="css" href="style.css" media-type="text/css"/>\n` +
    `<item id="title" href="title.xhtml" media-type="application/xhtml+xml"/>\n${items}\n</manifest>\n` +
    `<spine>\n<itemref idref="title"/>\n${refs}\n</spine>\n</package>\n`
  )
}

export const EPUB_CSS =
  'body { font-family: serif; line-height: 1.4; margin: 5%; }\n' +
  'p { margin: 0 0 0.8em 0; text-align: left; }\n' +
  'h1.title { text-align: center; margin-top: 30%; }\n' +
  'p.author { text-align: center; font-style: italic; }\n' +
  'h2 { margin: 2em 0 1em 0; }\n' +
  'h3 { margin: 1.4em 0 0.8em 0; }\n' +
  'hr.break { border: none; text-align: center; margin: 1.5em 0; }\n' +
  'hr.break::after { content: "* * *"; }\n'

export const EPUB_MIMETYPE = 'application/epub+zip'

/** The parts of the EPUB in zip order: `mimetype` first and stored. */
export function epubParts(book: Book, now: Date): BookPart[] {
  const parts: BookPart[] = [
    { name: 'mimetype', data: bytes(EPUB_MIMETYPE), stored: true },
    { name: 'META-INF/container.xml', data: bytes(epubContainerXml()) },
    { name: 'OEBPS/content.opf', data: bytes(epubOpf(book, now)) },
    { name: 'OEBPS/nav.xhtml', data: bytes(epubNavXhtml(book)) },
    { name: 'OEBPS/title.xhtml', data: bytes(epubTitleXhtml(book)) }
  ]
  book.chapters.forEach((_, i) => parts.push({ name: `OEBPS/${chapterFileName(i)}`, data: bytes(epubChapterXhtml(book, i)) }))
  parts.push({ name: 'OEBPS/style.css', data: bytes(EPUB_CSS) })
  return parts
}
