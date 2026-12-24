// Documents in API requests. llama-server reads text and pictures only: it drops an Anthropic `document` block without
// a word and refuses a Chat Completions `file` part and a Responses `input_file` part. So before a request goes to the
// model server, each document in it is replaced by what the model can read: the text of a PDF page by page (and, for a
// model that reads images, the picture of a page with little or no text), the text of a Word, PowerPoint or Excel file,
// or the text of a plain-text file. After the Basalt engine's serve/api/documents.py (MIT).
//
// The same bytes always give the same text, and a parsed document is remembered, so a client that resends a document
// on every turn of a conversation pays for one parse and keeps the model server's prompt cache.
import { createHash } from 'node:crypto'
import { OFFICE_NAMES, hasOle2Magic, hasZipMagic } from '../pdf/office'
import type { PdfReader } from '../pdf/reader'
import { FAILED_PAGE, NO_TEXT_PAGE, PdfProblem, formatPageList, type PageText } from '../pdf/text'

/** A document that cannot be read; the request is answered with 400 and this message. */
export class DocumentProblem extends Error {
  constructor(message: string) {
    super(message)
    this.name = 'DocumentProblem'
  }
}

export interface DocumentStats {
  documents: number
  /** PDF pages read. */
  pages: number
  /** Pages sent as pictures. */
  images: number
  /** Characters of text the documents became. */
  chars: number
}

export interface DocumentOptions {
  /** Reads PDFs and Office files off the main thread; without it only text documents are read. */
  reader?: PdfReader
  /** The model that answers reads images, so scanned pages are sent as pictures. */
  vision: boolean
  signal?: AbortSignal
  cache?: DocumentCache
}

type Shape = 'anthropic' | 'chat' | 'responses'

/** The requests whose messages can hold documents, and how their content parts are written. */
const SHAPES: Record<string, Shape> = {
  '/v1/messages': 'anthropic',
  '/v1/messages/count_tokens': 'anthropic',
  '/v1/chat/completions': 'chat',
  '/v1/chat/completions/input_tokens': 'chat',
  '/v1/responses': 'responses',
  '/v1/responses/input_tokens': 'responses'
}
export const DOCUMENT_PATHS: ReadonlySet<string> = new Set(Object.keys(SHAPES))

const DOCUMENT_TYPES = new Set(['document', 'file', 'input_file'])
/** One document's bytes. */
export const MAX_DOCUMENT_BYTES = 64 * 1024 * 1024
/** Pages read from one PDF; a longer one is refused with a hint to name pages. */
export const MAX_DOCUMENT_PAGES = 600
/** Pages of one PDF sent as pictures; later ones say they were left out. */
export const MAX_DOCUMENT_IMAGES = 50
/** Documents in one request. */
const MAX_DOCUMENTS = 64

const PDF_TYPE = 'application/pdf'
const OFFICE_TYPES = new Set([
  'application/vnd.openxmlformats-officedocument.wordprocessingml.document',
  'application/vnd.openxmlformats-officedocument.presentationml.presentation',
  'application/vnd.openxmlformats-officedocument.spreadsheetml.sheet'
])
const OLD_OFFICE_TYPES = new Set(['application/msword', 'application/vnd.ms-excel', 'application/vnd.ms-powerpoint'])
const TEXT_TYPES = new Set(['application/json', 'application/xml', 'application/x-yaml', 'application/yaml', 'application/csv', 'application/javascript', 'application/x-sh', 'application/x-ndjson', 'application/toml', 'application/sql'])
/** Types that say nothing, so the bytes decide. */
const UNKNOWN_TYPES = new Set(['', 'application/octet-stream', 'binary/octet-stream'])

/** What a document becomes, before it is written in the request's own shape. */
type Item = { kind: 'text'; text: string } | { kind: 'image'; mediaType: string; base64: string } | { kind: 'imageUrl'; url: string }

interface Parsed {
  /** The document's body, without its frame (the name and context of a document are the request's, not the file's). */
  items: Item[]
  /** Attributes for the frame's opening line, such as ` pages="12"`. */
  attrs: string
  pages: number
  images: number
}

/** Parsed documents by their bytes, the newest kept. Text and pictures are held as strings, so the limit is in characters. */
export class DocumentCache {
  private readonly entries = new Map<string, { parsed: Parsed; chars: number }>()
  private chars = 0

  constructor(
    private readonly maxEntries = 24,
    private readonly maxChars = 96 * 1024 * 1024
  ) {}

  get(key: string): Parsed | undefined {
    const hit = this.entries.get(key)
    if (!hit) return undefined
    // Asked for again: it is the newest now.
    this.entries.delete(key)
    this.entries.set(key, hit)
    return hit.parsed
  }

  set(key: string, parsed: Parsed): void {
    const chars = parsed.items.reduce((n, i) => n + (i.kind === 'text' ? i.text.length : i.kind === 'image' ? i.base64.length : i.url.length), 0)
    if (chars > this.maxChars) return
    const old = this.entries.get(key)
    if (old) {
      this.chars -= old.chars
      this.entries.delete(key)
    }
    this.entries.set(key, { parsed, chars })
    this.chars += chars
    for (const [k, v] of this.entries) {
      if (this.entries.size <= this.maxEntries && this.chars <= this.maxChars) break
      this.entries.delete(k)
      this.chars -= v.chars
    }
  }

  clear(): void {
    this.entries.clear()
    this.chars = 0
  }

  get size(): number {
    return this.entries.size
  }
}

const isObject = (v: unknown): v is Record<string, unknown> => typeof v === 'object' && v !== null && !Array.isArray(v)
const isDocument = (part: unknown): part is Record<string, unknown> => isObject(part) && typeof part.type === 'string' && DOCUMENT_TYPES.has(part.type)
const text = (v: unknown): string => (typeof v === 'string' ? v : '')

/** A name a client gave, on one line and safe inside the quotes of the frame. */
const quoted = (name: string): string => `"${name.replace(/[\u0000-\u001f\u007f]+/g, ' ').replace(/"/g, "'").trim().slice(0, 200) || 'document'}"`

/** The content lists of a request that may hold documents: every message's, and for Anthropic every tool result's. */
function contentLists(shape: Shape, json: Record<string, unknown>): { holder: Record<string, unknown>; list: unknown[] }[] {
  const out: { holder: Record<string, unknown>; list: unknown[] }[] = []
  const messages = shape === 'responses' ? json.input : json.messages
  if (!Array.isArray(messages)) return out
  for (const m of messages) {
    if (!isObject(m) || !Array.isArray(m.content)) continue
    out.push({ holder: m, list: m.content })
    if (shape !== 'anthropic') continue
    for (const block of m.content) {
      if (isObject(block) && block.type === 'tool_result' && Array.isArray(block.content)) out.push({ holder: block, list: block.content })
    }
  }
  return out
}

/** Whether a request has a document in it. Cheap: it only looks at part types. */
export function hasDocuments(path: string, json: Record<string, unknown>): boolean {
  const shape = SHAPES[path]
  return !!shape && contentLists(shape, json).some((c) => c.list.some(isDocument))
}

// ---------- reading the part ----------

interface Source {
  name: string
  context?: string
  pages: string | null
  /** The file's bytes with the type the client named, or what a text or content document holds already. */
  body: { bytes: Buffer; media: string } | { text: string } | { items: Item[] }
}

function base64Bytes(value: unknown, what: string): Buffer {
  if (typeof value !== 'string') throw new DocumentProblem(`${what} must be a base64 string.`)
  if (value.length > Math.ceil((MAX_DOCUMENT_BYTES * 4) / 3) + 1024) throw new DocumentProblem(`${what}: a document can be at most ${MAX_DOCUMENT_BYTES >> 20} MB.`)
  // Buffer.from reads what it can and ignores the rest, so the text is checked first. Whitespace may match in one place
  // only: two overlapping runs of it make the check take minutes on a long run of spaces before a wrong character.
  if (!/^[A-Za-z0-9+/\s]*(?:=\s*){0,2}$/.test(value)) throw new DocumentProblem(`${what} is not valid base64.`)
  return Buffer.from(value, 'base64')
}

/** file_data as bytes and type: a data: URL, or bare base64 as some clients send it. */
function dataUrl(value: unknown, what: string): { bytes: Buffer; media: string } {
  if (typeof value !== 'string') throw new DocumentProblem(`${what} must be a string.`)
  const m = /^data:([^;,]*)((?:;[^,]*)?),/i.exec(value.slice(0, 300))
  if (!m) return { bytes: base64Bytes(value, what), media: '' }
  const body = value.slice(m[0].length)
  if (m[2].toLowerCase().split(';').some((p) => p.trim() === 'base64')) return { bytes: base64Bytes(body, what), media: m[1] }
  if (body.length > MAX_DOCUMENT_BYTES * 3) throw new DocumentProblem(`${what}: a document can be at most ${MAX_DOCUMENT_BYTES >> 20} MB.`)
  let bytes: Buffer
  try {
    bytes = Buffer.from(decodeURIComponent(body), 'utf8')
  } catch {
    throw new DocumentProblem(`${what} is not a valid data: URL.`)
  }
  return { bytes, media: m[1] }
}

const NO_FILES = "this server keeps no files, so a file id cannot be read. Send the file's bytes instead"
const NO_FETCH = "this server does not download documents. Send the file's bytes instead"

function pagesOf(value: unknown, name: string): string | null {
  if (value === undefined || value === null || value === '') return null
  if (typeof value === 'number' && Number.isInteger(value)) return String(value)
  if (typeof value === 'string' && value.trim()) return value.trim()
  throw new DocumentProblem(`Document ${quoted(name)}: pages must name pages and ranges such as "1-5,8".`)
}

/** An Anthropic image block of a content document, kept for any request shape. */
function imageItem(block: Record<string, unknown>): Item {
  const src = isObject(block.source) ? block.source : {}
  if (src.type === 'base64' && typeof src.data === 'string') return { kind: 'image', mediaType: text(src.media_type) || 'image/jpeg', base64: src.data }
  if (src.type === 'url' && typeof src.url === 'string') return { kind: 'imageUrl', url: src.url }
  throw new DocumentProblem("A content document's image block needs a base64 or url source.")
}

function sourceOf(part: Record<string, unknown>): Source {
  if (part.type === 'document') {
    // Anthropic Messages.
    const src = part.source
    if (!isObject(src)) throw new DocumentProblem('A document block needs a source object.')
    const name = text(part.title) || 'document'
    const base = { name, context: typeof part.context === 'string' && part.context ? part.context : undefined }
    if (src.type === 'base64') {
      if (src.media_type !== undefined && typeof src.media_type !== 'string') throw new DocumentProblem("A document's source.media_type must be a string.")
      return { ...base, pages: pagesOf(part.pages, name), body: { bytes: base64Bytes(src.data, "A document's source.data"), media: text(src.media_type) } }
    }
    if (src.type === 'text') {
      if (typeof src.data !== 'string') throw new DocumentProblem("A text document's source.data must be a string.")
      return { ...base, pages: null, body: { text: src.data } }
    }
    if (src.type === 'content') {
      if (typeof src.content === 'string') return { ...base, pages: null, body: { text: src.content } }
      if (!Array.isArray(src.content)) throw new DocumentProblem("A content document's source.content must be a string or a list of blocks.")
      const items = src.content.map((block): Item => {
        if (isObject(block) && block.type === 'text' && (block.text === undefined || typeof block.text === 'string')) return { kind: 'text', text: text(block.text) }
        if (isObject(block) && block.type === 'image') return imageItem(block)
        throw new DocumentProblem('A content document holds text and image blocks only.')
      })
      return { ...base, pages: null, body: { items } }
    }
    if (src.type === 'file') throw new DocumentProblem(`A document with a file source: ${NO_FILES} as a base64 source.`)
    if (src.type === 'url') throw new DocumentProblem(`A document with a url source: ${NO_FETCH} as a base64 source.`)
    throw new DocumentProblem(`The document source type ${JSON.stringify(src.type ?? null)} is not read (base64, text and content are).`)
  }
  // Chat Completions nests the fields under "file"; Responses has them on the part.
  const kind = String(part.type)
  const spec = kind === 'file' ? part.file : part
  if (!isObject(spec)) throw new DocumentProblem('A file part needs a "file" object with file_data.')
  const name = text(spec.filename) || 'document'
  if (spec.file_data) return { name, pages: pagesOf(spec.pages ?? part.pages, name), body: dataUrl(spec.file_data, `The file_data of ${quoted(name)}`) }
  if (spec.file_id) throw new DocumentProblem(`A ${kind} part with a file_id: ${NO_FILES} as file_data (a data: URL).`)
  if (spec.file_url) throw new DocumentProblem(`A ${kind} part with a file_url: ${NO_FETCH} as file_data (a data: URL).`)
  throw new DocumentProblem(`A ${kind} part needs file_data: a data: URL with the file's bytes.`)
}

// ---------- reading the file ----------

const clean = (s: string): string =>
  s
    .replace(/\r\n?/g, '\n')
    .replace(/\u0000/g, '')
    .split('\n')
    .map((l) => l.trimEnd())
    .join('\n')
    .replace(/\n{3,}/g, '\n\n')
    .trim()

const startsWithPdf = (bytes: Uint8Array): boolean => Buffer.from(bytes.buffer, bytes.byteOffset, Math.min(bytes.byteLength, 1024)).toString('latin1').trimStart().startsWith('%PDF-')

function decodeText(bytes: Buffer, name: string): string {
  if (bytes.length >= 2 && bytes[0] === 0xff && bytes[1] === 0xfe) return new TextDecoder('utf-16le').decode(bytes.subarray(2))
  if (bytes.length >= 2 && bytes[0] === 0xfe && bytes[1] === 0xff) return new TextDecoder('utf-16be').decode(bytes.subarray(2))
  try {
    return new TextDecoder('utf-8', { fatal: true }).decode(bytes)
  } catch {
    throw new DocumentProblem(`Document ${quoted(name)} is not a PDF, a Word, PowerPoint or Excel file, or UTF-8 text, so it cannot be read.`)
  }
}

/** The label line of a page and what follows it. */
function pageLines(p: PageText, vision: boolean): { head: string; body: string } {
  const body = p.failed ? FAILED_PAGE : p.text.trim()
  if (p.image) return body ? { head: `--- Page ${p.page} --- (little text on this page: its picture follows the text)`, body } : { head: `--- Page ${p.page} --- (no text on this page: it is sent as a picture)`, body: '' }
  if (p.imageLeftOut) {
    return { head: `--- Page ${p.page} ---`, body: `${body ? `${body}\n` : ''}(This page may be a picture. A document's pictures are sent up to a limit, and this page is past it.)` }
  }
  if (body) return { head: `--- Page ${p.page} ---`, body }
  return { head: `--- Page ${p.page} ---`, body: vision ? NO_TEXT_PAGE : `${NO_TEXT_PAGE.slice(0, -1)}, and the model in use does not read pictures)` }
}

async function parsePdf(bytes: Buffer, src: Source, opts: DocumentOptions): Promise<Parsed> {
  if (!opts.reader) throw new DocumentProblem(`Document ${quoted(src.name)}: PDF reading is not available here.`)
  let result
  try {
    // No copy: the worker reader may take over the buffer, and nothing reads these bytes after this.
    result = await opts.reader.run(bytes, { type: 'document', pages: src.pages, maxPages: MAX_DOCUMENT_PAGES, images: opts.vision, maxImages: MAX_DOCUMENT_IMAGES }, opts.signal)
  } catch (e) {
    if (e instanceof PdfProblem) throw new DocumentProblem(`Document ${quoted(src.name)}: ${e.message}`)
    throw e
  }
  const pages = result.pages ?? []
  const items: Item[] = []
  let run: string[] = []
  let images = 0
  for (const p of pages) {
    const { head, body } = pageLines(p, opts.vision)
    run.push(body ? `${head}\n${body}` : head)
    if (p.image) {
      items.push({ kind: 'text', text: `${run.join('\n\n')}\n` })
      items.push({ kind: 'image', mediaType: p.image.mediaType, base64: p.image.base64 })
      run = []
      images++
    }
  }
  if (run.length) items.push({ kind: 'text', text: run.join('\n\n') })
  if (!pages.length) items.push({ kind: 'text', text: '(This PDF has no pages.)' })
  const read = src.pages ? ` read="${formatPageList(pages.map((p) => p.page))}"` : ''
  return { items, attrs: ` pages="${result.pageCount}"${read}`, pages: pages.length, images }
}

async function parseOffice(bytes: Buffer, src: Source, opts: DocumentOptions): Promise<Parsed> {
  if (!opts.reader) throw new DocumentProblem(`Document ${quoted(src.name)}: Office files cannot be read here.`)
  let office
  try {
    office = (await opts.reader.run(bytes, { type: 'office' }, opts.signal)).office
  } catch (e) {
    if (e instanceof PdfProblem) throw new DocumentProblem(`Document ${quoted(src.name)}: ${e.message}`)
    throw e
  }
  if (!office) throw new DocumentProblem(`Document ${quoted(src.name)} could not be read.`)
  const attrs = office.kind === 'pptx' ? ` slides="${office.count ?? 0}"` : office.kind === 'xlsx' ? ` sheets="${office.count ?? 0}"` : ''
  const body = office.text || `(This ${OFFICE_NAMES[office.kind]} file has no text.)`
  const cut = office.cut ? `\n\n[The text stops here: this file has more text than one document may give, so the rest is left out.]` : ''
  return { items: [{ kind: 'text', text: body + cut }], attrs, pages: 0, images: 0 }
}

async function parseBytes(bytes: Buffer, mediaGiven: string, src: Source, opts: DocumentOptions): Promise<Parsed> {
  if (bytes.length > MAX_DOCUMENT_BYTES) throw new DocumentProblem(`Document ${quoted(src.name)} is larger than ${MAX_DOCUMENT_BYTES >> 20} MB.`)
  const media = mediaGiven.split(';')[0].trim().toLowerCase()
  const unknown = UNKNOWN_TYPES.has(media)
  const pdf = startsWithPdf(bytes)
  const isPdf = media === PDF_TYPE || (pdf && unknown)
  if (isPdf && !pdf) throw new DocumentProblem(`Document ${quoted(src.name)} is not a PDF (it does not start with %PDF-).`)
  if (!isPdf && src.pages !== null) throw new DocumentProblem(`Document ${quoted(src.name)}: pages can be named for PDF documents only.`)
  const zip = hasZipMagic(bytes)
  const office = !isPdf && (OFFICE_TYPES.has(media) || (zip && (unknown || media === 'application/zip')))
  if (!isPdf && (OLD_OFFICE_TYPES.has(media) || hasOle2Magic(bytes))) {
    throw new DocumentProblem(`Document ${quoted(src.name)} is an old Word, Excel or PowerPoint file (.doc, .xls, .ppt) or a password-protected one. Save it as .docx, .xlsx or .pptx without a password to have it read.`)
  }
  const textual = !isPdf && !office && (media.startsWith('text/') || TEXT_TYPES.has(media) || media.endsWith('+json') || media.endsWith('+xml') || unknown)
  if (!isPdf && !office && !textual) {
    throw new DocumentProblem(`Document ${quoted(src.name)}: the type ${JSON.stringify(media)} is not read. PDF, Word, PowerPoint, Excel and text documents are.`)
  }
  if (textual) {
    const body = clean(decodeText(bytes, src.name))
    return { items: [{ kind: 'text', text: body || '(This document is empty.)' }], attrs: '', pages: 0, images: 0 }
  }
  // The same file read the same way is read once. Whether pictures are wanted is part of "the same way".
  const key = `${createHash('sha256').update(bytes).digest('hex')}|${isPdf ? 'pdf' : 'office'}|${src.pages ?? ''}|${isPdf && opts.vision ? 'v' : ''}`
  const hit = opts.cache?.get(key)
  if (hit) return hit
  const parsed = isPdf ? await parsePdf(bytes, src, opts) : await parseOffice(bytes, src, opts)
  opts.cache?.set(key, parsed)
  return parsed
}

/** A document's items inside its frame: `<document name="…">` … `</document>`, with the client's context first. */
async function documentItems(part: Record<string, unknown>, opts: DocumentOptions, stats: DocumentStats): Promise<Item[]> {
  const src = sourceOf(part)
  let parsed: Parsed
  if ('bytes' in src.body) parsed = await parseBytes(src.body.bytes, src.body.media, src, opts)
  else if ('text' in src.body) parsed = { items: [{ kind: 'text', text: clean(src.body.text) || '(This document is empty.)' }], attrs: '', pages: 0, images: 0 }
  else parsed = { items: src.body.items, attrs: '', pages: 0, images: 0 }
  const head = `<document name=${quoted(src.name)}${parsed.attrs}>\n${src.context ? `<context>${src.context}</context>\n` : ''}`
  const items: Item[] = [{ kind: 'text', text: head }, ...parsed.items, { kind: 'text', text: '\n</document>' }]
  stats.documents++
  stats.pages += parsed.pages
  stats.images += parsed.images
  return items
}

// ---------- writing it back ----------

function writeItem(shape: Shape, item: Item): Record<string, unknown> {
  if (item.kind === 'text') return shape === 'responses' ? { type: 'input_text', text: item.text } : { type: 'text', text: item.text }
  const url = item.kind === 'image' ? `data:${item.mediaType};base64,${item.base64}` : item.url
  if (shape === 'responses') return { type: 'input_image', image_url: url }
  if (shape === 'chat') return { type: 'image_url', image_url: { url } }
  return item.kind === 'image' ? { type: 'image', source: { type: 'base64', media_type: item.mediaType, data: item.base64 } } : { type: 'image', source: { type: 'url', url: item.url } }
}

/** Neighbouring text items as one, so a document is a few parts and not one per page. */
function mergeText(items: Item[]): Item[] {
  const out: Item[] = []
  for (const item of items) {
    const last = out[out.length - 1]
    if (item.kind === 'text' && last?.kind === 'text') out[out.length - 1] = { kind: 'text', text: last.text + item.text }
    else out.push(item)
  }
  return out
}

async function expandList(shape: Shape, list: unknown[], opts: DocumentOptions, stats: DocumentStats): Promise<unknown[]> {
  const out: unknown[] = []
  for (let k = 0; k < list.length; k++) {
    const part = list[k]
    if (!isDocument(part)) {
      out.push(part)
      continue
    }
    if (stats.documents >= MAX_DOCUMENTS) throw new DocumentProblem(`A request can hold at most ${MAX_DOCUMENTS} documents.`)
    const items = mergeText(await documentItems(part, opts, stats))
    // Blank lines set a document off from the parts beside it, whatever the chat template puts between parts.
    const first = items[0]
    const last = items[items.length - 1]
    if (k > 0 && first.kind === 'text') first.text = `\n\n${first.text}`
    if (k < list.length - 1 && last.kind === 'text') last.text += '\n\n'
    for (const item of items) {
      if (item.kind === 'text') stats.chars += item.text.length
      out.push(writeItem(shape, item))
    }
  }
  return out
}

/**
 * The request with every document replaced by text and pictures, or null when it has none. The request given is not
 * changed. Throws a DocumentProblem for a document that cannot be read.
 */
export async function expandDocuments(path: string, json: Record<string, unknown>, opts: DocumentOptions): Promise<{ json: Record<string, unknown>; stats: DocumentStats } | null> {
  const shape = SHAPES[path]
  if (!shape || !hasDocuments(path, json)) return null
  const stats: DocumentStats = { documents: 0, pages: 0, images: 0, chars: 0 }
  const key = shape === 'responses' ? 'input' : 'messages'
  const messages: unknown[] = []
  for (const m of json[key] as unknown[]) {
    if (!isObject(m) || !Array.isArray(m.content)) {
      messages.push(m)
      continue
    }
    let content: unknown[] = m.content
    if (shape === 'anthropic') {
      // Documents inside a tool result first, so the block around them is rebuilt once.
      const inner: unknown[] = []
      for (const block of content) {
        if (isObject(block) && block.type === 'tool_result' && Array.isArray(block.content) && block.content.some(isDocument)) {
          inner.push({ ...block, content: await expandList(shape, block.content, opts, stats) })
        } else inner.push(block)
      }
      content = inner
    }
    messages.push(content.some(isDocument) ? { ...m, content: await expandList(shape, content, opts, stats) } : content === m.content ? m : { ...m, content })
  }
  return { json: { ...json, [key]: messages }, stats }
}

/** What reading the documents of a request came to, for the request log. */
export function documentNote(stats: DocumentStats): string {
  const n = (count: number, one: string, many = `${one}s`): string => `${count.toLocaleString('en-US')} ${count === 1 ? one : many}`
  const parts = [n(stats.documents, 'document')]
  if (stats.pages) parts.push(n(stats.pages, 'page'))
  if (stats.images) parts.push(`${n(stats.images, 'picture')}`)
  return `${parts.join(', ')} read`
}
