// File tools for the model. Every path goes through the project path guard.
import { promises as fs, type Dirent } from 'node:fs'
import { basename, dirname, join } from 'node:path'
import type { ChangedFile } from '@shared/types'
import { textEncoding } from '../github/secrets'
import { PathError, resolveInProject, toRel } from './pathGuard'

export interface ToolOutcome {
  text: string
  isError: boolean
  /** Files this call created, changed or deleted. */
  changed?: ChangedFile[]
  /** A page screenshot this call took (stored in the attachment store): the session sends it in the message after the step's results. */
  screenshot?: { id: string; name: string }
}

/** Folders that are generated or huge: listed but never walked into. */
export const SKIP_DIRS = new Set([
  'node_modules',
  '.git',
  '.venv',
  'venv',
  '__pycache__',
  'dist',
  'out',
  '.next',
  '.cache',
  '.parcel-cache',
  'coverage',
  '.pytest_cache',
  '.mypy_cache'
])

/** Build folders the file search doesn't walk into either: restore points leave them out as well (see SNAPSHOT_EXCLUDES). */
const SEARCH_SKIP_DIRS = new Set([...SKIP_DIRS, '.gradle', '.tox', '.nox', '.turbo', '.svelte-kit', '.nuxt', '.angular', '.terraform'])

/** Whether a folder inside the project is one. "target" only next to the file of a tool that builds there (Rust, Maven): elsewhere it can be the project's own. */
function searchSkips(name: string, beside: Dirent[]): boolean {
  const n = name.toLowerCase()
  return SEARCH_SKIP_DIRS.has(n) || (n === 'target' && beside.some((e) => ['cargo.toml', 'pom.xml'].includes(e.name.toLowerCase())))
}

const MAX_LIST_ENTRIES = 400
const MAX_READ_BYTES = 2 * 1024 * 1024
const MAX_READ_LINES = 2000
const MAX_READ_CHARS = 100_000
const MAX_SEARCH_FILE_BYTES = 1024 * 1024
/** Files above this size are looked at before they are read whole (see binaryFromStart). */
const PEEK_ABOVE_BYTES = 64 * 1024
const MAX_SEARCH_HITS = 200
const MAX_SCANNED = 50_000

const ok = (text: string, changed?: ChangedFile[]): ToolOutcome => ({ text, isError: false, changed })
const fail = (text: string): ToolOutcome => ({ text, isError: true })

export function formatSize(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`
  const units = ['KB', 'MB', 'GB']
  let v = bytes / 1024
  let i = 0
  while (v >= 1024 && i < units.length - 1) {
    v /= 1024
    i++
  }
  return `${v < 10 ? v.toFixed(1) : Math.round(v)} ${units[i]}`
}

/** Wildcard (* and ?) or plain-text name matcher, case-insensitive. */
export function nameMatcher(pattern: string): (name: string) => boolean {
  const p = pattern.trim().toLowerCase()
  if (!p) return () => true
  if (!/[*?]/.test(p)) return (n) => n.toLowerCase().includes(p)
  const re = new RegExp(`^${p.replace(/[.+^${}()|[\]\\]/g, '\\$&').replace(/\*/g, '.*').replace(/\?/g, '.')}$`, 'i')
  return (n) => re.test(n)
}

/** "a/{b,c}/*.{js,ts}" -> every combination ("a/b/*.js", ...); stops growing at 200 results. */
function expandBraces(g: string): string[] {
  const out: string[] = []
  const walk = (s: string): void => {
    if (out.length >= 200) return
    const m = s.match(/^(.*?)\{([^{}]*)\}(.*)$/)
    if (!m) {
      out.push(s)
      return
    }
    for (const b of m[2].split(',')) walk(m[1] + b.trim() + m[3])
  }
  walk(g)
  return out
}

/**
 * Glob for search_text: "*.js", "src/**\/*.ts", or "*.{js,ts}". Matched against the relative path or the name.
 * With `folders`, also the ways a folder is meant: "./src/*.js", "/src/*.js", "src/", and "src" for all that is in it.
 */
export function globMatcher(glob: string | undefined, folders = false): (rel: string) => boolean {
  if (!glob?.trim()) return () => true
  const alts = glob
    .split(/,(?![^{]*\})/)
    .map((g) => g.trim())
    .filter(Boolean)
    .flatMap((g) => expandBraces(g))
    .flatMap((g) => {
      if (!folders) return [g]
      const p = g.replace(/\\/g, '/').replace(/^(\.?\/)+/, '').replace(/\/+$/, '/**')
      if (!p || p === '.') return ['**']
      return /[*?]/.test(p) ? [p] : [p, `${p}/**`]
    })
  const res = alts.map((g) => {
    const body = g
      .replace(/\\/g, '/')
      .replace(/[.+^${}()|[\]]/g, '\\$&')
      .replace(/\*\*\//g, '\u0000')
      .replace(/\*\*/g, '\u0001')
      .replace(/\*/g, '[^/]*')
      .replace(/\?/g, '[^/]')
      .replace(/\u0000/g, '(?:.*/)?')
      .replace(/\u0001/g, '.*')
    return new RegExp(`^${body}$`, 'i')
  })
  return (rel) => {
    const name = rel.split('/').pop() ?? rel
    return res.some((re) => re.test(rel) || re.test(name))
  }
}

const clampInt = (v: unknown, def: number, min: number, max: number): number => {
  const n = Math.round(Number(v))
  return v !== undefined && v !== null && v !== '' && Number.isFinite(n) ? Math.min(max, Math.max(min, n)) : def
}

function explain(err: unknown, rel: string): string {
  if (err instanceof PathError) return err.message
  const code = (err as NodeJS.ErrnoException).code
  const shown = rel || 'the project folder'
  if (code === 'ENOENT') return `"${shown}" does not exist.`
  if (code === 'ENOTDIR') return `"${shown}" is a file, not a folder.`
  if (code === 'EISDIR') return `"${shown}" is a folder, not a file.`
  if (code === 'ENOSPC') return `There is not enough disk space to write "${shown}".`
  if (code === 'EPERM' || code === 'EACCES' || code === 'EBUSY') return `"${shown}" is locked or access is denied (is it open in another program?).`
  return `Couldn't use "${shown}": ${(err as Error).message}`
}

async function readDir(dir: string): Promise<Dirent[]> {
  const entries = await fs.readdir(dir, { withFileTypes: true })
  return entries.sort((a, b) => Number(b.isDirectory()) - Number(a.isDirectory()) || a.name.localeCompare(b.name))
}

/** Walks the project breadth-first, skipping generated folders (`skips` says which), at most `most` files and folders. */
async function* walkFiles(
  start: string,
  skipped?: { folders: number; capped: boolean },
  most = MAX_SCANNED,
  skips: (name: string, beside: Dirent[]) => boolean = searchSkips
): AsyncGenerator<{ abs: string; entry: Dirent }> {
  let level = [start]
  let scanned = 0
  while (level.length) {
    const next: string[] = []
    for (const dir of level) {
      let entries: Dirent[]
      try {
        entries = await readDir(dir)
      } catch {
        continue
      }
      for (const entry of entries) {
        if (++scanned > most) {
          if (skipped) skipped.capped = true
          return
        }
        const abs = join(dir, entry.name)
        yield { abs, entry }
        if (entry.isDirectory() && !entry.isSymbolicLink()) {
          if (skips(entry.name, entries)) {
            if (skipped) skipped.folders++
          } else next.push(abs)
        }
      }
    }
    level = next
  }
}

export async function listFiles(root: string, args: { path?: unknown; depth?: unknown }): Promise<ToolOutcome> {
  let target
  try {
    target = await resolveInProject(root, args.path)
  } catch (e) {
    return fail(explain(e, String(args.path ?? '')))
  }
  const depth = clampInt(args.depth, 2, 1, 4)
  const lines: string[] = []
  let truncated = false

  const walk = async (dir: string, level: number): Promise<void> => {
    const entries = await readDir(dir)
    // The folder's file sizes are read together rather than one after another.
    const files = entries.filter((e) => !e.isDirectory()).slice(0, MAX_LIST_ENTRIES)
    const sizes = new Map(
      await Promise.all(files.map(async (e) => [e.name, await fs.stat(join(dir, e.name)).then((s) => formatSize(s.size), () => '?')] as const))
    )
    for (const e of entries) {
      if (lines.length >= MAX_LIST_ENTRIES) {
        truncated = true
        return
      }
      const indent = '  '.repeat(level - 1)
      const full = join(dir, e.name)
      if (e.isDirectory()) {
        const skipped = SKIP_DIRS.has(e.name.toLowerCase())
        lines.push(`${indent}${e.name}/${skipped ? '  (generated or installed files, not listed)' : ''}`)
        if (!skipped && level < depth) {
          try {
            await walk(full, level + 1)
          } catch (err) {
            lines.push(`${indent}  (${explain(err, toRel(root, full))})`)
          }
        }
      } else {
        lines.push(`${indent}${e.name}  (${sizes.get(e.name) ?? '?'})`)
      }
    }
  }

  try {
    const st = await fs.stat(target.abs)
    if (!st.isDirectory()) return fail(`"${target.rel}" is a file, not a folder. Use read_file to read it.`)
    await walk(target.abs, 1)
  } catch (e) {
    return fail(explain(e, target.rel))
  }
  const title = target.rel ? `${target.rel}/` : 'Project folder'
  if (!lines.length) return ok(`${title} is empty.`)
  const note = truncated ? `\n(Stopped at ${MAX_LIST_ENTRIES} entries; list a subfolder for more.)` : ''
  return ok(`${title}\n${lines.join('\n')}${note}`)
}

/** find_files' pattern: a name, or a path when it has a slash ("src/*.js", "src/app.js"). */
function pathMatcher(pattern: string): (name: string, rel: string) => boolean {
  const p = pattern.trim().replace(/\\/g, '/').replace(/^(\.?\/)+/, '').replace(/\/+$/, '')
  if (!p.includes('/')) {
    // "*.{ts,tsx}" is each of its names, and a name that really has the braces in it is still found as written.
    const names = [p, ...(/\{[^{}]*,[^{}]*\}/.test(p) ? expandBraces(p) : [])].map(nameMatcher)
    return (name) => names.some((byName) => byName(name))
  }
  if (!/[*?{]/.test(p)) return (_name, rel) => rel.toLowerCase().includes(p.toLowerCase())
  const byPath = globMatcher(p)
  return (_name, rel) => byPath(rel)
}

const generatedFolders = (count: number): string => `${count} generated folder${count === 1 ? '' : 's'} such as node_modules, .git or target`

export async function findFiles(root: string, args: { pattern?: unknown; path?: unknown }): Promise<ToolOutcome> {
  if (typeof args.pattern !== 'string' || !args.pattern.trim()) return fail('A pattern is required, like "*.js" or "config".')
  let target
  try {
    target = await resolveInProject(root, args.path)
  } catch (e) {
    return fail(explain(e, String(args.path ?? '')))
  }
  try {
    if (!(await fs.stat(target.abs)).isDirectory()) return fail(`"${target.rel}" is a file, not a folder.`)
  } catch (e) {
    return fail(explain(e, target.rel))
  }
  const start = target.abs
  const match = pathMatcher(args.pattern)
  const hits: string[] = []
  const skipped = { folders: 0, capped: false }
  for await (const { abs, entry } of walkFiles(start, skipped)) {
    // A path is meant from the project folder, or from the folder searched in.
    if (!match(entry.name, toRel(root, abs)) && !(start !== root && match(entry.name, toRel(start, abs)))) continue
    hits.push(toRel(root, abs) + (entry.isDirectory() ? '/' : ''))
    if (hits.length >= MAX_SEARCH_HITS) break
  }
  const note = skipped.capped
    ? `\n(The search stopped after ${MAX_SCANNED.toLocaleString('en-US')} files and folders, so there may be more. Narrow it with "path".)`
    : ''
  // A built program is in one of the folders not walked into, so "none" must not read as "nowhere".
  if (!hits.length) return ok(`No files or folders named like "${args.pattern}" were found.${skipped.folders ? `\n(Not searched: ${generatedFolders(skipped.folders)}.)` : ''}${note}`)
  const more = hits.length >= MAX_SEARCH_HITS ? `\n(Showing the first ${MAX_SEARCH_HITS}.)` : note
  return ok(hits.join('\n') + more)
}

/** This much of a file's start says whether it looks binary. */
const LOOK_BYTES = 8000

function looksBinary(buf: Buffer): boolean {
  const n = Math.min(buf.length, LOOK_BYTES)
  for (let i = 0; i < n; i++) if (buf[i] === 0) return true
  return false
}

/**
 * Whether decodeFile will call a file binary whatever follows this start of it (its first LOOK_BYTES): it has a zero
 * byte, and it can't be UTF-16, since it has neither its mark nor one side of every pair free of zeros (see textEncoding).
 */
function binaryFromStart(start: Buffer): boolean {
  if (start.length >= 2 && ((start[0] === 0xff && start[1] === 0xfe) || (start[0] === 0xfe && start[1] === 0xff))) return false
  let even = false
  let odd = false
  for (let i = 0; i < start.length && !(even && odd); i++) {
    if (start[i] !== 0) continue
    if (i % 2) odd = true
    else even = true
  }
  return even && odd
}

async function readStart(abs: string): Promise<Buffer> {
  const file = await fs.open(abs, 'r')
  try {
    const { buffer, bytesRead } = await file.read(Buffer.alloc(LOOK_BYTES), 0, LOOK_BYTES, 0)
    return buffer.subarray(0, bytesRead)
  } finally {
    await file.close()
  }
}

/** What Windows-1252 (the usual "ANSI") has at the bytes 80 to 9F; its other bytes are the same as in Latin-1. */
const ANSI_80_9F = '€\x81‚ƒ„…†‡ˆ‰Š‹Œ\x8dŽ\x8f\x90‘’“”•–—˜™š›œ\x9džŸ'

/** Text as Windows-1252, or null when that has no byte for one of its characters. */
function encodeAnsi(text: string): Buffer | null {
  const out = Buffer.alloc(text.length)
  for (let i = 0; i < text.length; i++) {
    const code = text.charCodeAt(i)
    const at = ANSI_80_9F.indexOf(text[i])
    if (at < 0 && (code > 0xff || (code >= 0x80 && code <= 0x9f))) return null
    out[i] = at < 0 ? code : 0x80 + at
  }
  return out
}

/** The length of the valid UTF-8 character of two bytes or more at `i`, or 0. */
function utf8Length(b: Buffer, i: number): number {
  const c = b[i]
  const n = c >= 0xc2 && c <= 0xdf ? 2 : c >= 0xe0 && c <= 0xef ? 3 : c >= 0xf0 && c <= 0xf4 ? 4 : 0
  if (!n || i + n > b.length) return 0
  for (let k = 1; k < n; k++) if ((b[i + k] & 0xc0) !== 0x80) return 0
  const d = b[i + 1]
  // Too long a form, half of a surrogate pair, or past the last character.
  if ((c === 0xe0 && d < 0xa0) || (c === 0xed && d > 0x9f) || (c === 0xf0 && d < 0x90) || (c === 0xf4 && d > 0x8f)) return 0
  return n
}

interface DecodedFile {
  /** The file as text (a UTF-8 BOM stays in it as its first character). */
  text: string
  binary: boolean
  /** Where a character of `text` starts in the file. */
  byteAt(index: number): number
  /** New text in the file's own encoding, or null when that can't hold it. */
  encode(text: string): Buffer | null
}

/**
 * A file's text, with the way back to its bytes so that an edit can leave the others alone. UTF-16
 * (what `>` writes in Windows PowerShell 5.1) is read as such. In a file that isn't valid UTF-8, the
 * bytes that aren't are read as Windows-1252 (what its Set-Content writes): some files hold both.
 * `skipBinary`: a binary file's text isn't wanted (reading, searching), so none is worked out: that is slow for pictures.
 */
function decodeFile(buf: Buffer, opts: { skipBinary?: boolean } = {}): DecodedFile {
  const binary = looksBinary(buf)
  const bom16 = buf.length >= 2 && ((buf[0] === 0xff && buf[1] === 0xfe) || (buf[0] === 0xfe && buf[1] === 0xff))
  const wide = binary || bom16 ? textEncoding(buf) : null
  if (wide && wide.enc !== 'utf8') {
    const { enc, skip } = wide
    const swap = (b: Buffer): Buffer => (enc === 'utf16be' ? Buffer.from(b).swap16() : b)
    const text = swap(buf.subarray(skip, buf.length - ((buf.length - skip) % 2))).toString('utf16le')
    if (!text.includes('\0')) return { text, binary: false, byteAt: (i) => skip + i * 2, encode: (t) => swap(Buffer.from(t, 'utf16le')) }
  }
  if (binary && opts.skipBinary) return { text: '', binary, byteAt: () => 0, encode: () => null }
  const utf8 = buf.toString('utf8')
  // Broken bytes are read as U+FFFD, which the file may also really hold.
  if (!utf8.includes('\ufffd') || Buffer.from(utf8, 'utf8').equals(buf)) {
    return { text: utf8, binary, byteAt: (i) => Buffer.byteLength(utf8.slice(0, i)), encode: (t) => Buffer.from(t, 'utf8') }
  }
  // Runs of valid UTF-8, with a broken byte (one character) after each.
  const runs: { byte: number; char: number; text: string }[] = []
  let char = 0
  let start = 0
  let multi = 0
  let long = false
  const parts: string[] = []
  const run = (end: number): void => {
    const text = buf.toString('utf8', start, end)
    runs.push({ byte: start, char, text })
    parts.push(text)
    char += text.length
  }
  for (let i = 0; i < buf.length; ) {
    const n = buf[i] < 0x80 ? 1 : utf8Length(buf, i)
    if (n) {
      if (n > 1) multi++
      if (n > 2) long = true
      i += n
      continue
    }
    run(i)
    parts.push(buf[i] <= 0x9f ? ANSI_80_9F[buf[i] - 0x80] : String.fromCharCode(buf[i]))
    char++
    start = ++i
  }
  run(buf.length)
  // Mostly ANSI: two of its characters in a row can look like one of UTF-8 (the ß and the quote of „Spaß“).
  if (multi && !long && runs.length - 1 > multi) {
    const text = Array.from(buf, (b) => (b >= 0x80 && b <= 0x9f ? ANSI_80_9F[b - 0x80] : String.fromCharCode(b))).join('')
    return { text, binary, byteAt: (i) => i, encode: encodeAnsi }
  }
  return {
    text: parts.join(''),
    binary,
    byteAt: (i) => {
      let lo = 0
      let hi = runs.length - 1
      while (lo < hi) {
        const mid = (lo + hi + 1) >> 1
        if (runs[mid].char <= i) lo = mid
        else hi = mid - 1
      }
      const r = runs[lo]
      // Just past the run's text is its broken byte, and that is one byte.
      return r.byte + Buffer.byteLength(r.text.slice(0, i - r.char))
    },
    // Text that already has UTF-8 in it goes on that way; one with none of it is an ANSI file.
    encode: (t) => (multi ? Buffer.from(t, 'utf8') : encodeAnsi(t))
  }
}

/** A line as search_text shows it: a long one is cut around the match, so the match is always in it. */
function shownLine(line: string, at: number, length: number): string {
  if (line.length <= 300) return line
  if (at + length <= 300) return `${line.slice(0, 300)}…`
  const from = Math.max(0, at - 100)
  const to = Math.max(at + length, from + 300)
  return `${from ? '…' : ''}${line.slice(from, to)}${to < line.length ? '…' : ''}`
}

export async function searchText(
  root: string,
  args: { query?: unknown; path?: unknown; glob?: unknown }
): Promise<ToolOutcome> {
  if (typeof args.query !== 'string' || !args.query) return fail('Give the text to search for.')
  let target
  try {
    target = await resolveInProject(root, args.path)
  } catch (e) {
    return fail(explain(e, String(args.path ?? '')))
  }
  const needle = args.query.toLowerCase()
  const glob = typeof args.glob === 'string' ? args.glob.trim() : ''
  const inGlob = globMatcher(glob, true)
  let globMatched = false
  const hits: string[] = []
  const skipped = { big: 0, binary: 0, folders: 0, capped: false }

  /** One file's matching lines (at most MAX_SEARCH_HITS). */
  const searchFile = async (abs: string): Promise<string[]> => {
    const rel = toRel(root, abs)
    // A glob is meant from the project folder, or from the folder searched in.
    if (!inGlob(rel) && !(abs !== target.abs && inGlob(toRel(target.abs, abs)))) return []
    globMatched = true
    let buf: Buffer
    try {
      const st = await fs.stat(abs)
      if (st.size > MAX_SEARCH_FILE_BYTES) {
        skipped.big++
        return []
      }
      // Pictures and built files are common in a project: their start is enough to pass them over.
      if (st.size > PEEK_ABOVE_BYTES && binaryFromStart(await readStart(abs))) {
        skipped.binary++
        return []
      }
      buf = await fs.readFile(abs)
    } catch {
      return []
    }
    const file = decodeFile(buf, { skipBinary: true })
    if (file.binary) {
      skipped.binary++
      return []
    }
    const found: string[] = []
    // Most files don't have the text at all: that is told without taking them apart line by line.
    if (!file.text.toLowerCase().includes(needle)) return found
    const lines = file.text.split(/\r?\n/)
    for (let i = 0; i < lines.length && found.length < MAX_SEARCH_HITS; i++) {
      const at = lines[i].toLowerCase().indexOf(needle)
      if (at >= 0) found.push(`${rel}:${i + 1}: ${shownLine(lines[i], at, needle.length).trim()}`)
    }
    return found
  }
  // Files are read a few at a time; results keep the walk's order.
  const SEARCH_BATCH = 16
  const searchBatch = async (batch: string[]): Promise<void> => {
    for (const found of await Promise.all(batch.map(searchFile))) {
      hits.push(...found.slice(0, MAX_SEARCH_HITS - hits.length))
      if (hits.length >= MAX_SEARCH_HITS) return
    }
  }

  const st = await fs.stat(target.abs).catch(() => null)
  if (!st) return fail(`"${target.rel}" does not exist.`)
  if (st.isFile()) await searchBatch([target.abs])
  else {
    let batch: string[] = []
    for await (const { abs, entry } of walkFiles(target.abs, skipped)) {
      if (!entry.isFile()) continue
      batch.push(abs)
      if (batch.length < SEARCH_BATCH) continue
      await searchBatch(batch)
      batch = []
      if (hits.length >= MAX_SEARCH_HITS) break
    }
    if (batch.length && hits.length < MAX_SEARCH_HITS) await searchBatch(batch)
  }
  // Files too big to search, and a stopped scan, are always told. Binary files and generated folders
  // (node_modules, .git) are skipped on purpose, so they are only told when nothing was found.
  const notSearched = (all: boolean): string[] =>
    [
      skipped.big ? `${skipped.big} over ${formatSize(MAX_SEARCH_FILE_BYTES)}` : '',
      all && skipped.binary ? `${skipped.binary} not text` : '',
      all && skipped.folders ? generatedFolders(skipped.folders) : ''
    ].filter(Boolean)
  const note = (all: boolean): string =>
    (notSearched(all).length ? `\n(Not searched: ${notSearched(all).join('; ')}.)` : '') +
    (skipped.capped ? `\n(The search stopped after ${MAX_SCANNED.toLocaleString('en-US')} files and folders, so some files were not searched. Narrow it with "path" or "glob".)` : '')
  if (!hits.length && glob && !globMatched && !skipped.capped) {
    return ok(`"${args.query}" was not found, because no file was searched: no file matches the glob "${glob}".${note(true)}`)
  }
  if (!hits.length) return ok(`"${args.query}" was not found.${note(true)}`)
  const more = hits.length >= MAX_SEARCH_HITS ? `\n(Showing the first ${MAX_SEARCH_HITS} matches.)` : ''
  return ok(hits.join('\n') + more + note(false))
}

export async function readFile(
  root: string,
  args: { path?: unknown; start_line?: unknown; end_line?: unknown },
  opts: { /** read_pdf is offered: a PDF is pointed at it instead of failing as "not a text file". */ pdfHint?: boolean } = {}
): Promise<ToolOutcome> {
  let target
  try {
    target = await resolveInProject(root, args.path)
    const st = await fs.stat(target.abs)
    if (st.isDirectory()) return fail(`"${target.rel}" is a folder. Use list_files to see what is in it.`)
    if (opts.pdfHint && /\.pdf$/i.test(target.rel)) return fail(`"${target.rel}" is a PDF, which read_file can't show. Use read_pdf with the path "${target.rel}" to read its text.`)
    if (st.size > MAX_READ_BYTES) return fail(`"${target.rel}" is too large to read (${formatSize(st.size)}).`)
    const buf = await fs.readFile(target.abs)
    const file = decodeFile(buf, { skipBinary: true })
    if (file.binary) return fail(`"${target.rel}" is not a text file (${formatSize(st.size)}), so it can't be read as text.`)
    const lines = file.text.replace(/^﻿/, '').split(/\r?\n/)
    if (lines.length > 1 && lines[lines.length - 1] === '') lines.pop()
    const total = lines.length
    const start = clampInt(args.start_line, 1, 1, Math.max(1, total))
    let end = clampInt(args.end_line, Math.min(total, start + MAX_READ_LINES - 1), start, Math.min(total, start + MAX_READ_LINES - 1))
    if (!buf.length) return ok(`${target.rel} is empty.`)
    const width = String(end).length
    // Lines are capped, and so are characters: one minified line can be megabytes long.
    const fmt = (n: number): string => n.toLocaleString('en-US')
    let cut = ''
    let used = 0
    const picked: string[] = []
    for (let n = start; n <= end; n++) {
      let l = lines[n - 1]
      if (used + l.length > MAX_READ_CHARS && picked.length) {
        end = n - 1
        // The "More below" line that follows says where to go on.
        cut = `\n(Cut at about ${fmt(MAX_READ_CHARS)} characters.)`
        break
      }
      if (l.length > MAX_READ_CHARS) {
        cut = `\n(Line ${n} is ${fmt(l.length)} characters long and was cut after ${fmt(MAX_READ_CHARS)}. Use search_text to find what you need in it.)`
        l = l.slice(0, MAX_READ_CHARS)
        end = n
      }
      used += l.length
      picked.push(`${String(n).padStart(width)}| ${l}`)
      if (cut && end === n) break
    }
    const body = picked.join('\n')
    const range = start === 1 && end === total ? `${total} lines` : `lines ${start}-${end} of ${total}`
    const more = end < total ? `\n(More below: read again with start_line ${end + 1}.)` : ''
    return ok(`${target.rel} (${range}; the "N| " line numbers are not part of the file)\n${body}${cut}${more}`)
  } catch (e) {
    return fail(explain(e, target?.rel ?? String(args.path ?? '')))
  }
}

const UTF8_BOM = Buffer.from([0xef, 0xbb, 0xbf])

/** Models sometimes pass a JSON file's content as an object instead of text. */
export function fileContentText(content: unknown): string | null {
  if (typeof content === 'string') return content
  if (content && typeof content === 'object') return JSON.stringify(content, null, 2) + '\n'
  return null
}

/**
 * Writes a file in place (its permissions and links stay as they are). Opening it empties it, so when the writing then
 * fails (a full disk) the old content is put back; `old` is null for a file that wasn't there.
 */
async function overwrite(abs: string, rel: string, data: string | Buffer, old: Buffer | null): Promise<void> {
  // When it can't even be opened, nothing was changed.
  const file = await fs.open(abs, 'w')
  try {
    try {
      await file.writeFile(data)
    } finally {
      await file.close()
    }
  } catch (e) {
    const back = await (old ? fs.writeFile(abs, old) : fs.rm(abs, { force: true })).then(() => true, () => false)
    const now = !back
      ? `${old ? 'The old content could not be put back, so the' : 'The'} file is now incomplete. Tell the owner: "Undo last task" can put it back.`
      : old
        ? 'The file was put back as it was.'
        : 'The file was not created.'
    throw new PathError(`${explain(e, rel)} ${now}`)
  }
}

export async function writeFile(root: string, args: { path?: unknown; content?: unknown }): Promise<ToolOutcome> {
  let target
  try {
    target = await resolveInProject(root, args.path, { write: true })
    const content = fileContentText(args.content)
    if (content === null) return fail('write_file needs "content": the full text of the file.')
    const existed = await fs.stat(target.abs).then((s) => {
      if (s.isDirectory()) throw Object.assign(new Error('folder'), { code: 'EISDIR' })
      return true
    }, () => false)
    await fs.mkdir(dirname(target.abs), { recursive: true })
    // Keep a CRLF file CRLF when the new text has only LF, as edit_file does.
    const old = existed ? await fs.readFile(target.abs) : null
    const crlf = !!old && !content.includes('\r\n') && decodeFile(old).text.includes('\r\n')
    // Keep a UTF-8 BOM too: read_file doesn't show it, and without it Windows PowerShell 5.1 and Excel misread
    // é and the like. Not in JSON, where it is no use and many programs stop on it.
    const bom = !!old && old.subarray(0, 3).equals(UTF8_BOM) && !!content && !content.startsWith('\ufeff') && !/\.json$/i.test(target.rel)
    await overwrite(target.abs, target.rel, (bom ? '\ufeff' : '') + (crlf ? content.replace(/\n/g, '\r\n') : content), old)
    const lines = content ? content.split('\n').length - (content.endsWith('\n') ? 1 : 0) : 0
    return ok(`${existed ? 'Updated' : 'Created'} ${target.rel} (${lines} lines).`, [{ path: target.rel, change: existed ? 'changed' : 'created' }])
  } catch (e) {
    return fail(explain(e, target?.rel ?? String(args.path ?? '')))
  }
}

/** Where `needle` is found, or both places when two of them overlap. */
function occurrences(text: string, needle: string): number[] {
  const at: number[] = []
  let i = text.indexOf(needle)
  while (i >= 0) {
    at.push(i)
    i = text.indexOf(needle, i + needle.length)
  }
  if (at.length === 1) {
    const overlapping = text.indexOf(needle, at[0] + 1)
    if (overlapping >= 0) at.push(overlapping)
  }
  return at
}

/** 1-based line number of each index (ascending), counted in one pass instead of slicing the file per index. */
function linesOf(text: string, indexes: number[]): number[] {
  const out: number[] = []
  let line = 1
  let pos = 0
  for (const index of indexes) {
    for (let nl = text.indexOf('\n', pos); nl !== -1 && nl < index; nl = text.indexOf('\n', nl + 1)) {
      line++
      pos = nl + 1
    }
    out.push(line)
  }
  return out
}
const lineOf = (text: string, index: number): number => linesOf(text, [index])[0]

/** How many characters of whole lines two texts share at their start and at their end. */
function sameLines(a: string, b: string): { start: number; end: number } {
  const x = a.split('\n')
  const y = b.split('\n')
  const most = Math.min(x.length, y.length) - 1
  let first = 0
  let start = 0
  while (first < most && x[first] === y[first]) start += x[first++].length + 1
  let last = 0
  let end = 0
  // The line break before a shared line at the end stays outside it, so it is counted with the part that differs.
  while (last < most - first && x[x.length - 1 - last] === y[y.length - 1 - last]) {
    end += x[x.length - 1 - last].length + (last ? 1 : 0)
    last++
  }
  return { start, end }
}

/** The place in a text that `index` stands for in the same text with every CRLF as LF. */
function rawIndex(raw: string, index: number): number {
  let at = index
  for (let i = raw.indexOf('\r\n'); i !== -1 && i < at; i = raw.indexOf('\r\n', i + 2)) at++
  return at
}

/** The line ending used in raw[from..to), or else by the lines around it; '' in a text of one line. */
function lineEndingAt(raw: string, from: number, to: number): string {
  let nl = raw.indexOf('\n', from)
  if (nl === -1 || nl >= to) {
    const next = raw.indexOf('\n', to)
    nl = next !== -1 ? next : from > 0 ? raw.lastIndexOf('\n', from - 1) : -1
  }
  return nl === -1 ? '' : raw[nl - 1] === '\r' ? '\r\n' : '\n'
}

export async function editFile(
  root: string,
  args: { path?: unknown; old_text?: unknown; new_text?: unknown }
): Promise<ToolOutcome> {
  let target
  try {
    target = await resolveInProject(root, args.path, { write: true })
    if (typeof args.old_text !== 'string' || !args.old_text) {
      return fail('edit_file needs "old_text": an exact piece of the file to replace. To create or overwrite a whole file, use write_file.')
    }
    if (typeof args.new_text !== 'string') return fail('edit_file needs "new_text": the text to put in place of old_text (it can be empty).')
    const buf = await fs.readFile(target.abs)
    const file = decodeFile(buf)
    const raw = file.text
    // Compared without regard to line endings: read_file doesn't show them, and one file can have both kinds.
    // The places found are then looked up in the file as it is, so nothing around them changes.
    const text = raw.replace(/\r\n/g, '\n')
    const oldText = args.old_text.replace(/\r\n/g, '\n')
    const newText = args.new_text.replace(/\r\n/g, '\n')
    // Half of an emoji is not a piece of text: cutting there would break the character in the file.
    const found = /^[\udc00-\udfff]|[\ud800-\udbff]$/.test(oldText) ? [] : occurrences(text, oldText)
    if (found.length === 0) {
      const first = args.old_text.split('\n').find((l) => l.trim())?.trim()
      const near = first
        ? text
            .split(/\r?\n/)
            .map((l, i) => (l.includes(first) ? i + 1 : 0))
            .filter(Boolean)
            .slice(0, 5)
        : []
      const hint = near.length ? ` Its first line appears at line ${near.join(', ')}, so the rest must differ (spaces, tabs or other lines).` : ''
      return fail(`old_text was not found in ${target.rel}.${hint} Read the file again with read_file and copy the text exactly, without the line numbers.`)
    }
    if (found.length > 1) {
      const lines = linesOf(text, found.slice(0, 8))
      return fail(`old_text appears ${found.length} times in ${target.rel} (lines ${lines.join(', ')}). Include more of the surrounding lines so it matches only one place.`)
    }
    // Only the lines that differ are written: the same lines at the start and the end of both texts keep their own line endings.
    const same = sameLines(oldText, newText)
    const from = rawIndex(raw, found[0] + same.start)
    const to = rawIndex(raw, found[0] + oldText.length - same.end)
    const eol = lineEndingAt(raw, from, to)
    const added = newText.slice(same.start, newText.length - same.end)
    const bytes = file.encode(eol === '\r\n' ? added.replace(/\n/g, eol) : eol ? added : args.new_text.slice(same.start, args.new_text.length - same.end))
    if (!bytes) {
      return fail(
        `${target.rel} is not a UTF-8 file: it is saved in the older Windows (ANSI) encoding, which has no way to write some of the characters in new_text. Nothing was changed. Use only characters that encoding has (such as English letters and é, ö, £), or write the whole file again with write_file, which saves it as UTF-8.`
      )
    }
    await overwrite(target.abs, target.rel, Buffer.concat([buf.subarray(0, file.byteAt(from)), bytes, buf.subarray(file.byteAt(to))]), buf)
    return ok(`Edited ${target.rel} at line ${lineOf(text, found[0])}.`, [{ path: target.rel, change: 'changed' }])
  } catch (e) {
    return fail(explain(e, target?.rel ?? String(args.path ?? '')))
  }
}

/** Moves a file or folder to the Recycle Bin (never deletes permanently). */
export async function deletePath(
  root: string,
  args: { path?: unknown },
  trash: (abs: string) => Promise<void>
): Promise<ToolOutcome> {
  let target
  try {
    target = await resolveInProject(root, args.path, { write: true })
    const st = await fs.stat(target.abs)
    // A folder with a repository of its own: its history isn't in restore points, so Undo couldn't bring it back.
    if (st.isDirectory() && (await fs.lstat(join(target.abs, '.git')).then(() => true, () => false))) {
      return fail(`${target.rel}/ holds a git repository of its own (it has a .git), so it is not deleted. Ask the owner to delete it if it really should go.`)
    }
    // Deeper ones too, however big the folder is, but not in installed packages (the owner is asked, and they can be installed again).
    if (st.isDirectory() && !SKIP_DIRS.has(basename(target.abs).toLowerCase())) {
      // Build folders are looked through too: this is about what Undo can't bring back, not about what is worth a search.
      for await (const { abs, entry } of walkFiles(target.abs, undefined, Infinity, (name) => SKIP_DIRS.has(name.toLowerCase()))) {
        if (entry.name.toLowerCase() !== '.git') continue
        return fail(`${target.rel}/ holds a git repository of its own in ${toRel(root, dirname(abs))}/ (it has a .git), so it is not deleted. Ask the owner to delete it if it really should go.`)
      }
    }
    await trash(target.abs)
    return ok(`Moved ${target.rel}${st.isDirectory() ? '/' : ''} to the Recycle Bin.`, [{ path: target.rel, change: 'deleted' }])
  } catch (e) {
    return fail(explain(e, target?.rel ?? String(args.path ?? '')))
  }
}
