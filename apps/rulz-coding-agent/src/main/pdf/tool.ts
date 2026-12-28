// The read_pdf tool's work and the attachment read, both on top of a PdfReader. fileTools.ts checks and expands the
// path first; this file takes the path as it is.
import { promises as fs } from 'node:fs'
import { basename, join, parse, resolve } from 'node:path'
import type { PdfJob } from './extract'
import type { PdfReader } from './reader'
import {
  MAX_PAGE_CHARS,
  MAX_QUERY_CHARS,
  parsePageRange,
  PdfProblem,
  renderPages,
  renderSearch,
  RESULT_BUDGET
} from './text'
import { MAX_KEPT_CHARS, type PdfTextCache } from './textCache'

export const MAX_PDF_BYTES = 200 * 1024 * 1024

const mb = (bytes: number): string => `${Math.round(bytes / 1024 / 1024)} MB`

/** PDFs start with "%PDF-", within the first 1024 bytes (some files have a little junk in front). */
export function hasPdfMagic(bytes: Uint8Array): boolean {
  const head = bytes.subarray(0, 1024)
  for (let i = 0; i + 5 <= head.length; i++) {
    if (head[i] === 0x25 && head[i + 1] === 0x50 && head[i + 2] === 0x44 && head[i + 3] === 0x46 && head[i + 4] === 0x2d) return true
  }
  return false
}

type Out = { text: string; isError: boolean }
const fail = (text: string): Out => ({ text, isError: true })

function describe(err: unknown, path: string): string {
  const code = (err as NodeJS.ErrnoException).code
  if (code === 'ENOENT') return `"${path}" does not exist.`
  if (code === 'EPERM' || code === 'EACCES') return `Access to "${path}" is denied.`
  if (code === 'EBUSY') return `"${path}" is in use by another program.`
  return `Couldn't read "${path}": ${(err as Error).message}`
}

const problemText = (e: unknown): string => (e instanceof PdfProblem ? e.message : `This PDF could not be read: ${(e as Error)?.message ?? String(e)}`)

const NETWORK_OR_DEVICE = /^[\\/]{2}/
const MAX_LINKS = 40

/**
 * Follows the links in a path one at a time, reading only where each one points. realpath alone would contact a share
 * a link leads to (\\host\share) before it could be refused, and contacting it signs in to that host.
 */
async function followLinks(full: string, refuse: (target: string) => Error): Promise<string> {
  let path = full
  for (let hop = 0; hop <= MAX_LINKS; hop++) {
    let at = parse(path).root
    const rest = path.slice(at.length).split(/[\\/]+/).filter(Boolean)
    let next: string | null = null
    for (let i = 0; i < rest.length && next === null; i++) {
      const here = join(at, rest[i])
      if ((await fs.lstat(here)).isSymbolicLink()) {
        // "\\?\C:\..." is a local path in its long form.
        const target = (await fs.readlink(here)).replace(/^\\\\\?\\(?=[a-z]:[\\/])/i, '')
        if (NETWORK_OR_DEVICE.test(target)) throw refuse(target)
        next = resolve(at, target, ...rest.slice(i + 1))
        if (NETWORK_OR_DEVICE.test(next)) throw refuse(next)
      }
      at = here
    }
    if (next === null) return path
    path = next
  }
  throw new Error(`"${full}" goes through too many links.`)
}

/** A path made safe to read: no data streams, and no link that leads to a network share or device. Returns the real file. */
export async function localFile(full: string): Promise<string> {
  if (NETWORK_OR_DEVICE.test(full)) throw new Error(`"${full}" is a network or device path; only files on this computer can be read.`)
  if (/^[a-z]:/i.test(full) && full.indexOf(':', 2) >= 0) throw new Error(`"${full}" names a data stream; give the file's own path.`)
  const refuse = (to: string): Error => new Error(`"${full}" leads to a network or device path (${to}); only files on this computer can be read.`)
  // A drive letter that stands for a share only shows up here.
  const real = await fs.realpath(await followLinks(full, refuse))
  if (NETWORK_OR_DEVICE.test(real)) throw refuse(real)
  return real
}

/** Whole-number option, or the default when it is missing. */
function wholeNumber(v: unknown, what: string): number | undefined {
  if (v === undefined || v === null || v === '') return undefined
  const n = Number(v)
  if (!Number.isInteger(n) || n < 0) throw new PdfProblem('range', `${what} must be a whole number of 0 or more.`)
  return n
}

/** `texts`: keeps what was read, so that another look into the same file, as long as it is unchanged, doesn't read it again. */
export async function readPdfTool(
  full: string,
  args: { pages?: unknown; query?: unknown; offset?: unknown },
  reader: PdfReader | undefined,
  signal?: AbortSignal,
  texts?: PdfTextCache
): Promise<Out> {
  if (!reader) return fail('PDF reading is not available here.')
  let real: string
  let size: number
  /** This file as it is now. */
  let version: string
  try {
    real = await localFile(full)
    const st = await fs.stat(real)
    if (st.isDirectory()) return fail(`"${full}" is a folder, not a PDF; use list_files.`)
    if (!st.isFile()) return fail(`"${full}" is not a regular file.`)
    size = st.size
    version = [real, size, st.mtimeMs, st.ctimeMs].join('\0')
  } catch (e) {
    return fail(e instanceof Error && !(e as NodeJS.ErrnoException).code ? e.message : describe(e, full))
  }
  if (size > MAX_PDF_BYTES) return fail(`"${full}" is ${mb(size)}; read_pdf reads PDFs of up to ${mb(MAX_PDF_BYTES)}.`)

  let offset: number | undefined
  let query = ''
  try {
    offset = wholeNumber(args.offset, 'offset')
    query = typeof args.query === 'string' ? args.query.trim() : args.query === undefined || args.query === null ? '' : String(args.query).trim()
    const spec = args.pages === undefined || args.pages === null || args.pages === '' ? null : String(args.pages).trim()
    if (offset && query) throw new PdfProblem('range', 'offset and query cannot be combined: offset continues reading a long page.')
    if (query.length > MAX_QUERY_CHARS) throw new PdfProblem('range', `query can be at most ${MAX_QUERY_CHARS} characters long.`)
    const job: PdfJob = query
      ? { type: 'search', pages: spec, query, ...(texts ? { keepChars: MAX_KEPT_CHARS } : {}) }
      : { type: 'pages', pages: spec, maxChars: RESULT_BUDGET + Math.min(offset ?? 0, MAX_PAGE_CHARS) }
    let r = signal?.aborted ? null : (texts?.answer(version, job) ?? null)
    if (!r) {
      const bytes = await fs.readFile(real)
      if (bytes.length > MAX_PDF_BYTES) return fail(`"${full}" is larger than ${mb(MAX_PDF_BYTES)}; read_pdf reads PDFs of up to ${mb(MAX_PDF_BYTES)}.`)
      if (!hasPdfMagic(bytes)) return fail(`"${full}" is not a PDF file (it does not start with %PDF-).`)
      r = await reader.run(bytes, job, signal)
      texts?.keep(version, r)
    }
    const name = basename(full)
    if (query) {
      return { text: renderSearch({ name, pageCount: r.pageCount, title: r.title }, query, spec ?? '', r.hits ?? [], r.searched ?? 0), isError: false }
    }
    const asked = parsePageRange(spec, r.pageCount)
    const out = renderPages({ name, pageCount: r.pageCount, title: r.title }, asked, r.pages ?? [], { offset })
    return { text: out.text, isError: false }
  } catch (e) {
    if (signal?.aborted) return fail('The tool call was stopped.')
    if (e instanceof PdfProblem || (e as NodeJS.ErrnoException).code === undefined) return fail(problemText(e))
    return fail(describe(e, full))
  }
}

/** Validate a PDF without requiring any readable text. */
export async function pdfInfo(bytes: Uint8Array, reader: PdfReader): Promise<{ pages: number; title?: string }> {
  if (!hasPdfMagic(bytes)) throw new Error('This file is not a PDF file.')
  try {
    const r = await reader.run(bytes, { type: 'pages', pages: '1', maxChars: 0 })
    return { pages: r.pageCount, ...(r.title ? { title: r.title } : {}) }
  } catch (e) {
    throw new Error(problemText(e))
  }
}
