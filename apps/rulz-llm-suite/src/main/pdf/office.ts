// Reads the text of Word, PowerPoint and Excel files (.docx, .pptx, .xlsx): zip archives of XML parts. Text only: no
// pictures, charts, comments or notes. It runs in the PDF worker thread, so a huge or hostile file can only stop its
// own read. Every size is checked against what the archive claims before anything is unpacked, and unpacking never
// writes past that claim.
import { unzipSync, type UnzipFileInfo } from 'fflate'
import { MAX_PAGE_CHARS, PdfProblem } from './text'

export type OfficeKind = 'docx' | 'pptx' | 'xlsx'

export interface OfficeText {
  kind: OfficeKind
  text: string
  /** Slides of a presentation or sheets of a workbook. */
  count?: number
  /** The text was longer than a document may be and stops early. */
  cut?: boolean
  /** The text by part, without the markers: one per slide or sheet, one for a Word document. Only when asked for. */
  parts?: OfficePart[]
}

export interface OfficePart {
  /** The slide number or sheet name; '' for Word. */
  label: string
  text: string
}

export const OFFICE_NAMES: Record<OfficeKind, string> = { docx: 'Word (.docx)', pptx: 'PowerPoint (.pptx)', xlsx: 'Excel (.xlsx)' }

/** One XML part, unpacked. */
const MAX_PART_BYTES = 64 * 1024 * 1024
/** All XML parts read from one file together, unpacked. */
const MAX_OFFICE_BYTES = 128 * 1024 * 1024
/** Entries an archive may list: a real document has a few hundred. */
const MAX_ENTRIES = 10_000
/** Slides or sheets read from one file. */
const MAX_PARTS = 1000
/** Characters of text one document gives; the rest is left out and the text says so. */
export const MAX_OFFICE_CHARS = MAX_PAGE_CHARS

const bad = (message: string): PdfProblem => new PdfProblem('damaged', message)

/** A zip file starts with a local file header (or, when empty, with the end record). */
export const hasZipMagic = (data: Uint8Array): boolean => data.length >= 4 && data[0] === 0x50 && data[1] === 0x4b && data[2] === 0x03 && data[3] === 0x04

/** The old binary Office formats (.doc, .xls, .ppt), which are not read. */
export const hasOle2Magic = (data: Uint8Array): boolean => data.length >= 8 && [0xd0, 0xcf, 0x11, 0xe0, 0xa1, 0xb1, 0x1a, 0xe1].every((b, i) => data[i] === b)

/** The entries of the archive by name with the size each claims, without unpacking any. */
function listEntries(data: Uint8Array): Map<string, number> {
  const entries = new Map<string, number>()
  try {
    unzipSync(data, {
      filter: (f: UnzipFileInfo) => {
        if (entries.size >= MAX_ENTRIES) throw bad(`This Office file lists more than ${MAX_ENTRIES.toLocaleString('en-US')} parts, so it was not read.`)
        entries.set(f.name, f.originalSize)
        return false
      }
    })
  } catch (e) {
    if (e instanceof PdfProblem) throw e
    throw bad('This file is not a readable Office file (its archive is damaged).')
  }
  return entries
}

class Archive {
  private readonly entries: Map<string, number>
  private used = 0

  constructor(private readonly data: Uint8Array) {
    this.entries = listEntries(data)
  }

  has(name: string): boolean {
    return this.entries.has(name)
  }

  /** The text of the named XML parts, unpacked in one pass. A part the archive does not hold is left out. */
  read(names: string[]): Map<string, string> {
    const wanted = new Set(names.filter((n) => this.entries.has(n)))
    for (const n of wanted) {
      const size = this.entries.get(n) ?? 0
      if (size > MAX_PART_BYTES) throw bad(`A part of this Office file is larger than ${MAX_PART_BYTES >> 20} MB unpacked, so it was not read.`)
      this.used += size
      if (this.used > MAX_OFFICE_BYTES) throw bad(`This Office file is larger than ${MAX_OFFICE_BYTES >> 20} MB unpacked, so it was not read.`)
    }
    const out = new Map<string, string>()
    if (!wanted.size) return out
    let files: Record<string, Uint8Array>
    try {
      files = unzipSync(this.data, { filter: (f) => wanted.has(f.name) })
    } catch {
      throw bad('This Office file could not be unpacked; it may be damaged.')
    }
    for (const [name, bytes] of Object.entries(files)) out.set(name, decodeXml(bytes))
    return out
  }
}

function decodeXml(bytes: Uint8Array): string {
  if (bytes.length >= 2 && bytes[0] === 0xff && bytes[1] === 0xfe) return new TextDecoder('utf-16le').decode(bytes.subarray(2))
  if (bytes.length >= 2 && bytes[0] === 0xfe && bytes[1] === 0xff) return new TextDecoder('utf-16be').decode(bytes.subarray(2))
  return new TextDecoder('utf-8').decode(bytes)
}

// ---------- a small XML reader ----------

const ENTITIES: Record<string, string> = { amp: '&', lt: '<', gt: '>', quot: '"', apos: "'" }

/** Character and the five built-in entities; anything else (a document's own entities are never expanded) stays as written. */
export function decodeEntities(s: string): string {
  if (!s.includes('&')) return s
  return s.replace(/&(#x[0-9a-fA-F]{1,6}|#[0-9]{1,7}|[a-zA-Z]+);/g, (whole, body: string) => {
    if (body[0] !== '#') return ENTITIES[body] ?? whole
    const code = body[1] === 'x' ? parseInt(body.slice(2), 16) : parseInt(body.slice(1), 10)
    // Control characters other than tab and line ends are not allowed in XML, and would only confuse a prompt.
    if (!Number.isFinite(code) || code > 0x10ffff || (code < 0x20 && code !== 9 && code !== 10 && code !== 13)) return ''
    return String.fromCodePoint(code)
  })
}

export interface XmlEvents {
  /** `name` is the element's name without its namespace prefix; `attrs` gives the attribute text as written (entities decoded). */
  open?(name: string, attrs: (attr: string) => string | undefined): void
  close?(name: string): void
  text?(text: string): void
}

const localName = (qname: string): string => {
  const colon = qname.indexOf(':')
  return colon < 0 ? qname : qname.slice(colon + 1)
}

/** The value of `attr` in the inside of a start tag: the attribute with that full name, or else one with that local name. */
function attributeOf(tag: string, attr: string): string | undefined {
  const re = /([^\s=/]+)\s*=\s*(?:"([^"]*)"|'([^']*)')/g
  let byLocal: string | undefined
  for (let m = re.exec(tag); m; m = re.exec(tag)) {
    const value = decodeEntities(m[2] ?? m[3] ?? '')
    if (m[1] === attr) return value
    if (byLocal === undefined && localName(m[1]) === attr) byLocal = value
  }
  return byLocal
}

/**
 * Walks XML and reports elements and text in order. It is a reader for the well-formed XML Office writes, not a
 * validator: comments, processing instructions and a DOCTYPE are skipped, and no entity a document declares is expanded.
 */
export function scanXml(xml: string, events: XmlEvents): void {
  let i = 0
  const n = xml.length
  while (i < n) {
    const lt = xml.indexOf('<', i)
    if (lt < 0) break
    if (lt > i && events.text) events.text(decodeEntities(xml.slice(i, lt)))
    if (xml.startsWith('<!--', lt)) {
      const end = xml.indexOf('-->', lt + 4)
      i = end < 0 ? n : end + 3
    } else if (xml.startsWith('<![CDATA[', lt)) {
      const end = xml.indexOf(']]>', lt + 9)
      events.text?.(xml.slice(lt + 9, end < 0 ? n : end))
      i = end < 0 ? n : end + 3
    } else if (xml.startsWith('<?', lt)) {
      const end = xml.indexOf('?>', lt + 2)
      i = end < 0 ? n : end + 2
    } else if (xml.startsWith('<!', lt)) {
      // A DOCTYPE, with an internal subset in [ ] that may hold '>'.
      let depth = 0
      let j = lt + 2
      for (; j < n; j++) {
        const ch = xml[j]
        if (ch === '[') depth++
        else if (ch === ']') depth--
        else if (ch === '>' && depth <= 0) break
      }
      i = j + 1
    } else {
      // A tag ends at the first '>' outside a quoted attribute value.
      let j = lt + 1
      let quote = ''
      for (; j < n; j++) {
        const ch = xml[j]
        if (quote) {
          if (ch === quote) quote = ''
        } else if (ch === '"' || ch === "'") quote = ch
        else if (ch === '>') break
      }
      if (j >= n) break
      const inside = xml.slice(lt + 1, j)
      i = j + 1
      if (inside[0] === '/') {
        events.close?.(localName(inside.slice(1).trim()))
        continue
      }
      const selfClosing = inside.endsWith('/')
      const body = selfClosing ? inside.slice(0, -1) : inside
      const space = body.search(/\s/)
      const name = localName(space < 0 ? body : body.slice(0, space))
      if (!name) continue
      const rest = space < 0 ? '' : body.slice(space)
      events.open?.(name, (attr) => attributeOf(rest, attr))
      if (selfClosing) events.close?.(name)
    }
  }
}

// ---------- the three formats ----------

/** Collects lines up to the character limit; after that it only remembers that text was left out. */
class Lines {
  readonly lines: string[] = []
  private chars = 0
  cut = false

  push(line: string): void {
    if (this.cut) return
    if (this.chars + line.length + 1 > MAX_OFFICE_CHARS) {
      this.cut = true
      return
    }
    this.lines.push(line)
    this.chars += line.length + 1
  }

  get full(): boolean {
    return this.cut
  }
}

function clean(text: string): string {
  return text
    .replace(/\r\n?/g, '\n')
    .replace(/\u0000/g, '')
    .split('\n')
    .map((l) => l.trimEnd())
    .join('\n')
    .replace(/\n{3,}/g, '\n\n')
    .trim()
}

/** A Word document: a line per paragraph, a table row as its cells joined by " | ". */
function docxText(xml: string, out: Lines): void {
  let inBody = false
  /**
   * Inside text that is there a second time or was deleted: mc:Fallback repeats a text box for programs that cannot draw
   * it, w:moveFrom holds what Track Changes moved to another place (its new place has it too), and w:del what it deleted.
   */
  let repeated = 0
  let inText = 0
  /** Inside w:tabs, where w:tab defines a tab stop instead of typing a tab. */
  let tabStops = 0
  const paras: string[] = []
  const rows: string[][] = []
  const cells: string[][] = []
  scanXml(xml, {
    open(name) {
      if (name === 'body') inBody = true
      if (!inBody) return
      if (name === 'Fallback' || name === 'moveFrom' || name === 'del') repeated++
      if (repeated) return
      if (name === 'p') paras.push('')
      else if (name === 't') inText++
      else if (name === 'tabs') tabStops++
      else if (name === 'tab' && !tabStops && paras.length) paras[paras.length - 1] += '\t'
      else if ((name === 'br' || name === 'cr') && paras.length) paras[paras.length - 1] += '\n'
      // Word keeps a non-breaking hyphen as an element, so "555-1234" would be read as "5551234".
      else if (name === 'noBreakHyphen' && paras.length) paras[paras.length - 1] += '-'
      else if (name === 'tr') rows.push([])
      else if (name === 'tc') cells.push([])
    },
    close(name) {
      if (name === 'body') inBody = false
      if (!inBody) return
      if (name === 'Fallback' || name === 'moveFrom' || name === 'del') {
        repeated = Math.max(0, repeated - 1)
        return
      }
      if (repeated) return
      if (name === 't') inText = Math.max(0, inText - 1)
      else if (name === 'tabs') tabStops = Math.max(0, tabStops - 1)
      else if (name === 'p') {
        const text = paras.pop() ?? ''
        if (cells.length) cells[cells.length - 1].push(text)
        else out.push(text)
      } else if (name === 'tc') {
        const cell = cells.pop()
        if (cell && rows.length) rows[rows.length - 1].push(cell.join(' ').trim())
      } else if (name === 'tr') {
        const row = rows.pop()
        if (!row) return
        const line = row.join(' | ')
        // A table inside a cell: its rows become lines of that cell.
        if (cells.length) cells[cells.length - 1].push(line)
        else out.push(line)
      }
    },
    text(text) {
      if (inBody && !repeated && inText && paras.length) paras[paras.length - 1] += text
    }
  })
}

/** The lines of a slide: one per paragraph that has text. */
function slideText(xml: string, out: Lines): void {
  let para: string | null = null
  let inText = 0
  scanXml(xml, {
    open(name) {
      if (name === 'p') para = ''
      else if (name === 't') inText++
      else if (name === 'br' && para !== null) para += '\n'
    },
    close(name) {
      if (name === 't') inText = Math.max(0, inText - 1)
      else if (name === 'p') {
        if (para !== null && para.trim()) out.push(para)
        para = null
      }
    },
    text(text) {
      if (inText && para !== null) para += text
    }
  })
}

/** The text of each shared string of a workbook, in order. */
function sharedStrings(xml: string): string[] {
  const out: string[] = []
  let current: string | null = null
  let inText = 0
  /** Phonetic guides (furigana) repeat the reading of a string and are not part of it. */
  let phonetic = 0
  scanXml(xml, {
    open(name) {
      if (name === 'si') current = ''
      else if (name === 'rPh') phonetic++
      else if (name === 't') inText++
    },
    close(name) {
      if (name === 'si') {
        if (current !== null) out.push(current)
        current = null
      } else if (name === 'rPh') phonetic = Math.max(0, phonetic - 1)
      else if (name === 't') inText = Math.max(0, inText - 1)
    },
    text(text) {
      if (inText && !phonetic && current !== null) current += text
    }
  })
  return out
}

/** The 0-based column of a cell reference such as "C5", or -1 when it has none. */
function columnOf(ref: string | undefined): number {
  const m = /^([A-Za-z]{1,3})\d+$/.exec(ref ?? '')
  if (!m) return -1
  let col = 0
  for (const ch of m[1].toUpperCase()) col = col * 26 + (ch.charCodeAt(0) - 64)
  return col - 1
}

/** A sheet: a line per row that has a value, cells in their columns joined by " | ". Values are as stored (a date is its number). */
function sheetText(xml: string, shared: string[], out: Lines): void {
  let row: string[] | null = null
  let cellType = ''
  let cellCol = -1
  let value: string | null = null
  let inValue = false
  let inInline = 0
  scanXml(xml, {
    open(name, attrs) {
      if (name === 'row') row = []
      else if (name === 'c' && row) {
        cellType = attrs('t') ?? ''
        cellCol = columnOf(attrs('r'))
        value = null
      } else if (name === 'v') {
        inValue = true
        value = ''
      } else if (name === 'is') {
        inInline++
        value = ''
      }
    },
    close(name) {
      if (name === 'v') inValue = false
      else if (name === 'is') inInline = Math.max(0, inInline - 1)
      else if (name === 'c' && row) {
        let text = value ?? ''
        if (cellType === 's') {
          const at = /^\d+$/.test(text) ? Number(text) : -1
          text = at >= 0 && at < shared.length ? shared[at] : ''
        } else if (cellType === 'b') text = text === '1' ? 'TRUE' : 'FALSE'
        // Empty cells before this one keep the columns of every row lined up; a far-off column is not padded out to.
        if (cellCol > row.length && cellCol - row.length <= 256) while (row.length < cellCol) row.push('')
        row.push(text)
        value = null
      } else if (name === 'row') {
        if (row && row.some((c) => c !== '') && !out.full) out.push(row.join(' | '))
        row = null
      }
    },
    text(text) {
      if ((inValue || inInline) && value !== null) value += text
    }
  })
}

/** Resolves a relationship target against the folder of the part that names it; '' for one that leaves the archive. */
function resolveTarget(base: string, target: string): string {
  const t = target.replace(/\\/g, '/')
  const parts = (t.startsWith('/') ? t.slice(1) : base + t).split('/')
  const out: string[] = []
  for (const p of parts) {
    if (p === '' || p === '.') continue
    if (p === '..') {
      if (!out.length) return ''
      out.pop()
    } else out.push(p)
  }
  return out.join('/')
}

/** The parts of the archive a .rels part names: the id, the last word of the type (such as "sharedStrings") and the target. */
function relationships(rels: string): { id: string; type: string; target: string }[] {
  const out: { id: string; type: string; target: string }[] = []
  scanXml(rels, {
    open(name, attrs) {
      if (name !== 'Relationship' || (attrs('TargetMode') ?? '').toLowerCase() === 'external') return
      out.push({ id: attrs('Id') ?? '', type: (attrs('Type') ?? '').split('/').pop() ?? '', target: attrs('Target') ?? '' })
    }
  })
  return out
}

const MAIN_PARTS: [OfficeKind, string, string][] = [
  ['docx', 'word/', 'word/document.xml'],
  ['pptx', 'ppt/', 'ppt/presentation.xml'],
  ['xlsx', 'xl/', 'xl/workbook.xml']
]

/**
 * The part with the document itself. Almost every program gives it the usual name, but only the archive's own .rels part
 * says which it is: Word for the web writes "word/document2.xml".
 */
function mainPart(zip: Archive): { kind: OfficeKind; path: string } | null {
  for (const [kind, , path] of MAIN_PARTS) if (zip.has(path)) return { kind, path }
  for (const { type, target } of relationships(zip.read(['_rels/.rels']).get('_rels/.rels') ?? '')) {
    if (type !== 'officeDocument') continue
    const path = resolveTarget('', target)
    const known = MAIN_PARTS.find(([, folder]) => path.startsWith(folder))
    if (known && path.endsWith('.xml') && zip.has(path)) return { kind: known[0], path }
  }
  return null
}

/** The slides or sheets a main part lists, in its order: [name, part path]. */
function listedParts(main: string, rels: string, base: string, listTag: string, itemTag: string): [string, string][] {
  const targets = new Map<string, string>()
  for (const { id, target } of relationships(rels)) if (id) targets.set(id, target)
  const out: [string, string][] = []
  let inList = false
  scanXml(main, {
    open(name, attrs) {
      if (name === listTag) inList = true
      else if (inList && name === itemTag && out.length < MAX_PARTS) {
        // The relationship id is the attribute r:id; a slide's other id attribute is a number, never a relationship.
        const target = targets.get(attrs('r:id') ?? '')
        const path = target ? resolveTarget(base, target) : ''
        if (path) out.push([attrs('name') ?? '', path])
      }
    },
    close(name) {
      if (name === listTag) inList = false
    }
  })
  return out
}

/** The text of a Word, PowerPoint or Excel file. Throws a PdfProblem for anything else or a damaged file. */
export function readOffice(data: Uint8Array, opts: { parts?: boolean } = {}): OfficeText {
  // A password-protected .docx, .xlsx or .pptx is stored in the same container as the old formats.
  if (hasOle2Magic(data)) throw bad('This is an old Word, Excel or PowerPoint file (.doc, .xls, .ppt) or a password-protected one, so it cannot be read. Save it as .docx, .xlsx or .pptx without a password to have it read.')
  if (!hasZipMagic(data)) throw bad('This file is not a Word, PowerPoint or Excel file.')
  const zip = new Archive(data)
  const out = new Lines()
  const parted: OfficePart[] = []
  /** The lines since `from` as one part, taken here because a line of text can look like a marker. */
  const addPart = (label: string, from: number): void => {
    if (opts.parts) parted.push({ label, text: clean(out.lines.slice(from).join('\n')) })
  }
  const rest = (): { cut?: boolean; parts?: OfficePart[] } => ({ ...(out.cut ? { cut: true } : {}), ...(opts.parts ? { parts: parted } : {}) })
  const found = mainPart(zip)
  if (!found) throw bad('This zip file is not a Word, PowerPoint or Excel file.')
  const { kind, path: mainPath } = found
  if (kind === 'docx') {
    docxText(zip.read([mainPath]).get(mainPath) ?? '', out)
    addPart('', 0)
    return { kind: 'docx', text: clean(out.lines.join('\n')), ...rest() }
  }
  const base = mainPath.slice(0, mainPath.lastIndexOf('/') + 1)
  const relsPath = `${base}_rels/${mainPath.slice(base.length)}.rels`
  if (kind === 'pptx') {
    const main = zip.read([mainPath, relsPath])
    const slides = listedParts(main.get(mainPath) ?? '', main.get(relsPath) ?? '', base, 'sldIdLst', 'sldId')
    const parts = zip.read(slides.map(([, path]) => path))
    slides.forEach(([, path], i) => {
      if (out.full) return
      if (i) out.push('')
      out.push(`[slide ${i + 1}]`)
      const from = out.lines.length
      slideText(parts.get(path) ?? '', out)
      addPart(String(i + 1), from)
    })
    return { kind: 'pptx', text: clean(out.lines.join('\n')), count: slides.length, ...rest() }
  }
  const main = zip.read([mainPath, relsPath])
  const rels = main.get(relsPath) ?? ''
  const sheets = listedParts(main.get(mainPath) ?? '', rels, base, 'sheets', 'sheet')
  const named = relationships(rels).find((r) => r.type === 'sharedStrings')
  const sharedPath = (named && resolveTarget(base, named.target)) || `${base}sharedStrings.xml`
  const shared = sharedStrings(zip.read([sharedPath]).get(sharedPath) ?? '')
  const parts = zip.read(sheets.map(([, path]) => path))
  sheets.forEach(([name, path], i) => {
    if (out.full) return
    if (i) out.push('')
    out.push(`[sheet ${name || i + 1}]`)
    const from = out.lines.length
    sheetText(parts.get(path) ?? '', shared, out)
    addPart(name || String(i + 1), from)
  })
  return { kind: 'xlsx', text: clean(out.lines.join('\n')), count: sheets.length, ...rest() }
}
