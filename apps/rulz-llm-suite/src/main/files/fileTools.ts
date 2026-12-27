// Built-in file tools: let a model see what is in a folder and find files by name, so it can hand
// exact paths to tools such as REA instead of guessing them. Clone sessions also get write_file and
// read_file, which only work inside the session's output folder (and, for reading, its target).
import { promises as fs, type Dirent } from 'node:fs'
import { basename, dirname, isAbsolute, join, relative, resolve } from 'node:path'
import { unquotePath } from '@shared/re'
import { cutAt } from '@shared/tools'
import type { FileToolScope } from '@shared/types'
import type { PdfReader } from '../pdf/reader'
import { readPdfTool } from '../pdf/tool'
import { runGrepInWorker } from './grepRunner'
import { NETWORK_OR_DEVICE, refuseNetworkLinks } from './localPath'
import { runWebTool, type WebToolDeps } from '../web/tools'
import { runPythonTool, type PythonDeps } from '../python/sandbox'

export const FILE_TOOLS_SERVER = 'rulz'

export interface FileToolDef {
  name: string
  description: string
  inputSchema: unknown
}

export const FILE_TOOL_DEFS: FileToolDef[] = [
  {
    name: 'list_directory',
    description:
      'List the files and folders in a folder on this computer (read-only). Folders end with "\\". Shows file sizes. ' +
      "Use it whenever you have a folder but need a file path (for example a program's .exe) instead of guessing names.",
    inputSchema: {
      type: 'object',
      properties: {
        path: { type: 'string', description: 'Absolute folder path, e.g. "C:\\Program Files\\Some App". %VARIABLES% are expanded.' },
        depth: { type: 'integer', description: 'How many folder levels to show: 1 (default) to 3.' }
      },
      required: ['path']
    }
  },
  {
    name: 'find_files',
    description:
      'Find files or folders by name under a folder on this computer (read-only). The pattern is a wildcard such as "*.exe" ' +
      'or "*model*", or plain text matched anywhere in the name. Case-insensitive.',
    inputSchema: {
      type: 'object',
      properties: {
        root: { type: 'string', description: 'Absolute folder to search in. %VARIABLES% are expanded.' },
        pattern: { type: 'string', description: 'Name pattern, e.g. "*.exe", "*.qml", "config".' },
        max_depth: { type: 'integer', description: 'How deep to search (default 8, at most 20).' },
        limit: { type: 'integer', description: 'Maximum results (default 100, at most 500).' }
      },
      required: ['root', 'pattern']
    }
  },
  {
    name: 'grep',
    description:
      'Search the text inside files under a folder (or in one file) on this computer (read-only), like grep. Plain text by default, ' +
      'not case-sensitive. Use it for JavaScript, configs and extracted sources; it skips binary files (use the REA string search for those). ' +
      'Results are "file:line: text", with paths relative to the folder.',
    inputSchema: {
      type: 'object',
      properties: {
        pattern: { type: 'string', description: 'Text to find (or a JavaScript regular expression when regex is true).' },
        path: { type: 'string', description: 'Absolute folder or file to search. %VARIABLES% are expanded.' },
        regex: { type: 'boolean', description: 'Treat pattern as a JavaScript regular expression (default false).' },
        case_sensitive: { type: 'boolean', description: 'Match upper and lower case exactly (default false).' },
        glob: { type: 'string', description: 'Only search files whose name matches, e.g. "*.js" or "*.json".' },
        context: { type: 'integer', description: 'Lines to show before and after each match (default 0, at most 5).' },
        max_depth: { type: 'integer', description: 'How deep to search (default 12, at most 20).' },
        limit: { type: 'integer', description: 'Maximum matching lines (default 100, at most 500).' }
      },
      required: ['pattern', 'path']
    }
  },
  {
    name: 'write_file',
    description:
      "Write a text file in this clone session's output folder (and only there). Folders are created as needed. " +
      'Use a path relative to the output folder, e.g. "src/parser.c". An existing file is replaced, unless append is true.',
    inputSchema: {
      type: 'object',
      properties: {
        path: { type: 'string', description: 'File path relative to the output folder (an absolute path inside it also works).' },
        content: { type: 'string', description: 'The text to write.' },
        append: { type: 'boolean', description: 'Add to the end of the file instead of replacing it (for writing a large file in parts).' }
      },
      required: ['path', 'content']
    }
  },
  {
    name: 'read_file',
    description:
      "Read a text file in this clone session's output folder, or inside the analysed target's folder. " +
      'Relative paths are relative to the output folder. Long files are shown in parts: pass offset (first line, from 1) and limit.',
    inputSchema: {
      type: 'object',
      properties: {
        path: { type: 'string', description: 'File path, relative to the output folder or absolute.' },
        offset: { type: 'integer', description: 'First line to show, from 1 (default 1).' },
        limit: { type: 'integer', description: 'Lines to show (default 400, at most 2000).' }
      },
      required: ['path']
    }
  },
  {
    name: 'read_pdf',
    description:
      'Read the text of a PDF on this computer (text only, no OCR). Pages come as "--- Page N ---"; long PDFs are read in parts, ' +
      'and the result says what to ask for next. Use query to find which pages mention something.',
    inputSchema: {
      type: 'object',
      properties: {
        path: { type: 'string', description: 'Absolute path of the PDF. %VARIABLES% are expanded.' },
        pages: { type: 'string', description: 'Pages to read or search: "3", "2-5" or "1,4-6". Default: from page 1.' },
        query: { type: 'string', description: 'Plain text to search for (not case-sensitive). Returns page numbers with short snippets instead of pages.' },
        offset: { type: 'integer', description: 'For a very long page: the character of the first page to continue from, as the previous result says.' }
      },
      required: ['path']
    }
  },
  {
    name: 'load_skill',
    description:
      'Load the full text of a skill (a written method with prompt templates) from the skills listed in the system prompt. ' +
      'Give the skill name exactly as listed. It reads no files of yours.',
    inputSchema: {
      type: 'object',
      properties: {
        name: { type: 'string', description: 'The skill name from the list, e.g. "reap-02-feature-tracing-any-program".' }
      },
      required: ['name']
    }
  }
]

/** Tools that only exist in clone sessions (they need a FileToolScope). */
export const SCOPED_FILE_TOOLS = new Set(['write_file', 'read_file'])

const MAX_LIST_ENTRIES = 500
const MAX_SCANNED = 200_000
const SEARCH_TIME_MS = 15_000

/** Expands %VAR% and checks the path is absolute and on this computer. */
export function expandPath(input: unknown, env: NodeJS.ProcessEnv = process.env): string {
  if (typeof input !== 'string' || !input.trim()) throw new Error('A path is required.')
  const expanded = input.trim().replace(/^["']|["']$/g, '').replace(/%([^%]+)%/g, (m, name: string) => {
    const key = Object.keys(env).find((k) => k.toLowerCase() === name.toLowerCase())
    return key ? (env[key] ?? m) : m
  })
  const local = `Network and device paths such as "\\\\server\\share" can't be used; give a folder on this computer, not "${input}".`
  if (NETWORK_OR_DEVICE.test(expanded)) throw new Error(local)
  if (!isAbsolute(expanded)) throw new Error(`Use an absolute path (for example "C:\\Program Files\\..."), not "${input}".`)
  const full = resolve(expanded)
  if (NETWORK_OR_DEVICE.test(full)) throw new Error(local)
  return full
}

/** Wildcard (* and ?) or plain-text name matcher, case-insensitive. */
export function nameMatcher(pattern: string): (name: string) => boolean {
  const p = pattern.trim().toLowerCase()
  if (!p) return () => true
  if (!/[*?]/.test(p)) return (n) => n.toLowerCase().includes(p)
  return (n) => wildcardMatch(p, n.toLowerCase())
}

/** Whole-string match of `pattern` (already lower case) against `text`: * is any run, ? exactly one character. Linear backtracking, no RegExp. */
function wildcardMatch(pattern: string, text: string): boolean {
  let pi = 0
  let ti = 0
  let star = -1
  let mark = 0
  while (ti < text.length) {
    if (pi < pattern.length && pattern[pi] === '*') {
      star = pi++
      mark = ti
    } else if (pi < pattern.length && (pattern[pi] === '?' || pattern[pi] === text[ti])) {
      pi++
      ti++
    } else if (star >= 0) {
      pi = star + 1
      ti = ++mark
    } else {
      return false
    }
  }
  while (pi < pattern.length && pattern[pi] === '*') pi++
  return pi === pattern.length
}

export function formatSize(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`
  const units = ['KB', 'MB', 'GB', 'TB']
  let v = bytes / 1024
  let i = 0
  while (v >= 1024 && i < units.length - 1) {
    v /= 1024
    i++
  }
  return `${v < 10 ? v.toFixed(1) : Math.round(v)} ${units[i]}`
}

const clampInt = (v: unknown, def: number, min: number, max: number): number => {
  const n = Math.round(Number(v))
  return Number.isFinite(n) ? Math.min(max, Math.max(min, n)) : def
}

/** One shared collator: localeCompare per comparison is far slower on big folders. "file2" sorts before "file10". */
const collator = new Intl.Collator(undefined, { numeric: true })
/** Above this many entries the names are left in the order Windows returns them (alphabetical on NTFS). */
const MAX_SORTED = 5000

/** Folders first, then by name. */
async function readDir(dir: string): Promise<Dirent[]> {
  const entries = await fs.readdir(dir, { withFileTypes: true })
  const dirs = entries.filter((e) => e.isDirectory())
  const files = entries.filter((e) => !e.isDirectory())
  if (entries.length <= MAX_SORTED) {
    const byName = (a: Dirent, b: Dirent): number => collator.compare(a.name, b.name)
    dirs.sort(byName)
    files.sort(byName)
  }
  return [...dirs, ...files]
}

/** A file's size. A link is not followed: one that leads to a network share would sign in to that host. */
async function sizeOf(path: string): Promise<string> {
  try {
    const st = await fs.lstat(path)
    return st.isSymbolicLink() ? 'link' : formatSize(st.size)
  } catch {
    return '?'
  }
}

function explain(err: unknown, path: string): string {
  const code = (err as NodeJS.ErrnoException).code
  if (code === 'ENOENT') return `"${path}" does not exist.`
  if (code === 'ENOTDIR') return `"${path}" is a file, not a folder.`
  if (code === 'EPERM' || code === 'EACCES') return `Access to "${path}" is denied.`
  return `Couldn't read "${path}": ${(err as Error).message}`
}

export async function listDirectory(args: { path?: unknown; depth?: unknown }): Promise<{ text: string; isError: boolean }> {
  let root: string
  try {
    root = expandPath(args.path)
    await refuseNetworkLinks(root)
  } catch (e) {
    return { text: (e as Error).message, isError: true }
  }
  const depth = clampInt(args.depth, 1, 1, 3)
  const lines: string[] = []
  let truncated = false

  const walk = async (dir: string, level: number): Promise<void> => {
    let entries: Dirent[]
    try {
      entries = await readDir(dir)
    } catch (e) {
      if (level === 1) throw e
      lines.push(`${'  '.repeat(level - 1)}(${explain(e, dir)})`)
      return
    }
    for (const e of entries) {
      if (lines.length >= MAX_LIST_ENTRIES) {
        truncated = true
        return
      }
      const indent = '  '.repeat(level - 1)
      const full = join(dir, e.name)
      if (e.isDirectory()) {
        lines.push(`${indent}${e.name}\\`)
        if (level < depth) await walk(full, level + 1)
      } else {
        lines.push(`${indent}${e.name}  (${await sizeOf(full)})`)
      }
    }
  }

  try {
    await walk(root, 1)
  } catch (e) {
    return { text: explain(e, root), isError: true }
  }
  if (!lines.length) return { text: `${root} is empty.`, isError: false }
  const note = truncated ? `\n(Stopped at ${MAX_LIST_ENTRIES} entries; list a subfolder or use find_files.)` : ''
  return { text: `${root}\n${lines.join('\n')}${note}`, isError: false }
}

export async function findFiles(
  args: {
    root?: unknown
    pattern?: unknown
    max_depth?: unknown
    limit?: unknown
  },
  signal?: AbortSignal
): Promise<{ text: string; isError: boolean }> {
  let root: string
  try {
    root = expandPath(args.root)
    await refuseNetworkLinks(root)
  } catch (e) {
    return { text: (e as Error).message, isError: true }
  }
  if (typeof args.pattern !== 'string' || !args.pattern.trim()) return { text: 'A pattern is required, e.g. "*.exe".', isError: true }
  const match = nameMatcher(args.pattern)
  const maxDepth = clampInt(args.max_depth, 8, 1, 20)
  const limit = clampInt(args.limit, 100, 1, 500)
  const deadline = Date.now() + SEARCH_TIME_MS
  const hits: string[] = []
  let scanned = 0
  let skipped = 0
  let stopped = ''

  try {
    const st = await fs.stat(root)
    if (!st.isDirectory()) return { text: `"${root}" is a file, not a folder.`, isError: true }
  } catch (e) {
    return { text: explain(e, root), isError: true }
  }

  // Breadth-first, so shallow matches (usually the interesting ones) come first.
  let level: string[] = [root]
  for (let d = 1; d <= maxDepth && level.length && !stopped; d++) {
    const next: string[] = []
    for (const dir of level) {
      if (signal?.aborted) stopped = 'the call was stopped'
      if (stopped) break
      let entries: Dirent[]
      try {
        entries = await readDir(dir)
      } catch {
        skipped++
        continue
      }
      for (const e of entries) {
        if (++scanned > MAX_SCANNED) {
          stopped = `scanned ${MAX_SCANNED.toLocaleString('en-US')} entries`
          break
        }
        const full = join(dir, e.name)
        if (match(e.name)) {
          hits.push(e.isDirectory() ? `${relative(root, full)}\\` : `${relative(root, full)}  (${await sizeOf(full)})`)
          if (hits.length >= limit) {
            stopped = `reached the limit of ${limit} results`
            break
          }
        }
        if (e.isDirectory() && !e.isSymbolicLink()) next.push(full)
      }
      if (!stopped && Date.now() > deadline) stopped = `searched for ${SEARCH_TIME_MS / 1000} seconds`
    }
    level = next
  }

  const notes: string[] = []
  if (stopped) notes.push(`Stopped early: ${stopped}. Narrow the folder or pattern for more.`)
  if (skipped) notes.push(`${skipped} folder${skipped === 1 ? '' : 's'} could not be read.`)
  const tail = notes.length ? `\n(${notes.join(' ')})` : ''
  if (!hits.length) return { text: `No names matching "${args.pattern}" under ${root}.${tail}`, isError: false }
  return { text: `Under ${root}:\n${hits.join('\n')}${tail}`, isError: false }
}

const GREP_MAX_FILE_BYTES = 20 * 1024 * 1024
const GREP_MAX_TOTAL_BYTES = 500 * 1024 * 1024
/** Longest line shown whole; a longer one (a minified bundle) is cut around each match and every match on it is reported. */
const GREP_SHOW_CHARS = 300

/** A line for the output: short lines whole, long ones (minified bundles) cut to about 300 characters around `at`. */
function shortLine(line: string, at: number): string {
  if (line.length <= GREP_SHOW_CHARS) return line
  const start = Math.max(0, Math.min(at - GREP_SHOW_CHARS / 2, line.length - GREP_SHOW_CHARS))
  const end = Math.min(line.length, start + GREP_SHOW_CHARS)
  return `${start > 0 ? '…' : ''}${line.slice(cutAt(line, start), cutAt(line, end))}${end < line.length ? '…' : ''}`
}

/** The byte order mark of UTF-16 text at the start of a file, or null. Windows writes .reg, .inf and .rc files this way. */
function utf16Mark(b: Buffer): 'le' | 'be' | null {
  if (b.length < 2) return null
  return b[0] === 0xff && b[1] === 0xfe ? 'le' : b[0] === 0xfe && b[1] === 0xff ? 'be' : null
}

/** From the start of a file: a zero byte means it is not text, except in UTF-16. */
const looksBinary = (head: Buffer): boolean => !utf16Mark(head) && head.includes(0)

/** A text file's bytes as text, without its byte order mark. */
function decodeText(b: Buffer): string {
  const mark = utf16Mark(b)
  if (mark === 'le') return b.toString('utf16le', 2)
  if (mark === 'be') return Buffer.from(b.subarray(2, 2 + ((b.length - 2) & ~1))).swap16().toString('utf16le')
  return b.toString('utf8').replace(/^\uFEFF/, '')
}

/** Adds text to a file the way the file is written: UTF-8 bytes would turn the end of a UTF-16 file into nonsense. */
async function appendText(path: string, text: string): Promise<void> {
  const head = Buffer.alloc(2)
  const fh = await fs.open(path, 'a+')
  try {
    const { bytesRead } = await fh.read(head, 0, 2, 0)
    const mark = utf16Mark(head.subarray(0, bytesRead))
    const bytes = Buffer.from(text, mark ? 'utf16le' : 'utf8')
    await fh.appendFile(mark === 'be' ? bytes.swap16() : bytes)
  } finally {
    await fh.close()
  }
}

export async function grepFiles(
  args: {
    pattern?: unknown
    path?: unknown
    regex?: unknown
    case_sensitive?: unknown
    glob?: unknown
    context?: unknown
    max_depth?: unknown
    limit?: unknown
  },
  signal?: AbortSignal
): Promise<{ text: string; isError: boolean }> {
  let root: string
  try {
    root = expandPath(args.path)
    await refuseNetworkLinks(root)
  } catch (e) {
    return { text: (e as Error).message, isError: true }
  }
  if (typeof args.pattern !== 'string' || !args.pattern) return { text: 'A pattern is required: the text to look for.', isError: true }
  const pattern = args.pattern
  const caseSensitive = args.case_sensitive === true
  // Plain text is an escaped literal run through the same RegExp path, so columns come from the original line.
  let re: RegExp
  try {
    const source = args.regex === true ? pattern : pattern.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')
    re = new RegExp(source, caseSensitive ? 'g' : 'gi')
  } catch (e) {
    return { text: `Invalid regular expression "${pattern}": ${(e as Error).message}`, isError: true }
  }
  const matchName = typeof args.glob === 'string' && args.glob.trim() ? nameMatcher(args.glob) : () => true
  const context = clampInt(args.context, 0, 0, 5)
  const maxDepth = clampInt(args.max_depth, 12, 1, 20)
  const limit = clampInt(args.limit, 100, 1, 500)
  const deadline = Date.now() + SEARCH_TIME_MS

  let st
  try {
    st = await fs.stat(root)
    // The approval check reads the path as text, so a path through a link (or a short name) must not be followed: the model
    // is told the real path and asks again with it, and that one is checked as it is.
    const real = await fs.realpath(root)
    const norm = (p: string): string => p.replace(/[\\/]+/g, '\\').replace(/\\+$/, '').toLowerCase()
    if (norm(real) !== norm(root)) return { text: `"${root}" goes through a link or short name to "${real}". Search "${real}" instead.`, isError: true }
  } catch (e) {
    return { text: explain(e, root), isError: true }
  }

  const out: string[] = []
  let matches = 0
  let scanned = 0
  let filesSearched = 0
  let binary = 0
  let tooBig = 0
  let unreadable = 0
  let totalBytes = 0
  let stopped = ''
  // The last line printed (file and line number), to know whether the next group needs a "--" before it.
  let last: { file: string; line: number } | null = null

  /** Has the call been stopped or run out of time? Records why, once. */
  const stopNow = (): boolean => {
    if (!stopped) {
      if (signal?.aborted) stopped = 'the call was stopped'
      else if (Date.now() > deadline) stopped = `searched for ${SEARCH_TIME_MS / 1000} seconds`
    }
    return !!stopped
  }

  /** Where the pattern is in `line`: the first place on a short line, up to `room` places on a long one. */
  const findHits = (line: string, room: number): number[] => {
    const long = line.length > GREP_SHOW_CHARS
    const found: number[] = []
    // The whole line at once (the worker's hard time limit covers a slow expression); a long line reports every match.
    re.lastIndex = 0
    for (let m = re.exec(line); m && found.length < room; m = re.exec(line)) {
      found.push(m.index)
      if (!long) break
      if (m[0] === '') re.lastIndex++
    }
    return found
  }

  const searchFile = async (full: string, size: number): Promise<void> => {
    if (stopNow()) return
    if (size > GREP_MAX_FILE_BYTES) {
      tooBig++
      return
    }
    let buf: Buffer
    try {
      const fh = await fs.open(full, 'r')
      try {
        // A small file comes whole with the first read (one byte more than its size shows that it has ended). A read that
        // gives less than the size, on a network drive say, is carried on.
        const first = Buffer.alloc(size < 65536 ? size + 1 : 8192)
        const { bytesRead } = await fh.read(first, 0, first.length, null)
        const got = first.subarray(0, bytesRead)
        const h = got.subarray(0, 8192)
        if (looksBinary(h)) {
          binary++
          return
        }
        buf = bytesRead < first.length && bytesRead >= size ? got : Buffer.concat([got, await fh.readFile()])
      } finally {
        await fh.close()
      }
    } catch {
      unreadable++
      return
    }
    totalBytes += buf.length
    filesSearched++
    const text = decodeText(buf)
    // Plain text that is nowhere in the file is on none of its lines. (Not for an expression: ^ and $ differ there.)
    if (args.regex !== true) {
      re.lastIndex = 0
      if (!re.test(text)) return
    }
    const lines = text.split(/\r?\n/)
    // Matching lines, each with the positions of its matches: a short line has one, a long one every match on it.
    const hitAt = new Map<number, number[]>()
    let fileHits = 0
    for (let i = 0; i < lines.length && matches + fileHits < limit; i++) {
      if (i % 2000 === 1999 && stopNow()) break
      const found = findHits(lines[i], limit - matches - fileHits)
      if (found.length) {
        hitAt.set(i, found)
        fileHits += found.length
      }
    }
    if (!fileHits) return
    const rel = full === root ? basename(full) : relative(root, full)
    const show = new Set<number>()
    for (const i of hitAt.keys()) for (let j = Math.max(0, i - context); j <= Math.min(lines.length - 1, i + context); j++) show.add(j)
    for (const i of [...show].sort((a, b) => a - b)) {
      if (context > 0 && last && (last.file !== rel || i > last.line + 1)) out.push('--')
      const at = hitAt.get(i)
      if (!at) out.push(`${rel}-${i + 1}- ${shortLine(lines[i], 0)}`)
      else if (lines[i].length <= GREP_SHOW_CHARS) out.push(`${rel}:${i + 1}: ${lines[i]}`)
      else for (const col of at) out.push(`${rel}:${i + 1}:${col + 1}: ${shortLine(lines[i], col)}`)
      last = { file: rel, line: i }
    }
    matches += fileHits
  }

  if (!st.isDirectory()) {
    if (matchName(basename(root))) await searchFile(root, st.size)
    else return { text: `"${root}" does not match the glob "${String(args.glob)}".`, isError: false }
  } else {
    // Breadth-first, like find_files, so shallow files come first.
    let level: string[] = [root]
    for (let d = 1; d <= maxDepth && level.length && !stopped; d++) {
      const next: string[] = []
      for (const dir of level) {
        if (signal?.aborted) stopped = 'the call was stopped'
        if (stopped) break
        let entries: Dirent[]
        try {
          entries = await readDir(dir)
        } catch {
          unreadable++
          continue
        }
        for (const e of entries) {
          if (++scanned > MAX_SCANNED) {
            stopped = `scanned ${MAX_SCANNED.toLocaleString('en-US')} entries`
            break
          }
          const full = join(dir, e.name)
          if (e.isDirectory()) {
            if (!e.isSymbolicLink() && e.name !== '.git') next.push(full)
            continue
          }
          if (!e.isFile() || !matchName(e.name)) continue
          let size: number
          try {
            size = (await fs.stat(full)).size
          } catch {
            unreadable++
            continue
          }
          await searchFile(full, size)
          if (matches >= limit) {
            stopped = `reached the limit of ${limit} matching lines`
            break
          }
          if (totalBytes > GREP_MAX_TOTAL_BYTES) {
            stopped = `read ${formatSize(GREP_MAX_TOTAL_BYTES)} of text`
            break
          }
          if (stopNow()) break
        }
        stopNow()
      }
      level = next
    }
  }
  if (!stopped && matches >= limit) stopped = `reached the limit of ${limit} matching lines`

  const notes: string[] = []
  if (stopped) notes.push(`Stopped early: ${stopped}. Narrow the folder, glob or pattern for more.`)
  if (binary) notes.push(`${binary} binary file${binary === 1 ? '' : 's'} skipped; use rea__search_strings on an opened binary.`)
  if (tooBig) notes.push(`${tooBig} file${tooBig === 1 ? '' : 's'} over ${formatSize(GREP_MAX_FILE_BYTES)} skipped.`)
  if (unreadable) notes.push(`${unreadable} folder${unreadable === 1 ? '' : 's'} or file${unreadable === 1 ? '' : 's'} could not be read.`)
  const tail = notes.length ? `\n(${notes.join(' ')})` : ''
  if (!matches) return { text: `No matches for "${pattern}" under ${root}.${tail}`, isError: false }
  return { text: `Under ${root}:\n${out.join('\n')}${tail}`, isError: false }
}

const MAX_WRITE_CHARS = 1_000_000
const MAX_READ_BYTES = 4 * 1024 * 1024

const isInside = (root: string, path: string): boolean => {
  const rel = relative(root, path)
  return rel === '' || (!rel.startsWith('..') && !isAbsolute(rel))
}

/** The real path of `path`, or of its nearest existing parent with the rest added (links resolved). */
async function realish(path: string): Promise<string> {
  let cur = path
  const rest: string[] = []
  for (;;) {
    try {
      return join(await fs.realpath(cur), ...rest.reverse())
    } catch {
      const up = dirname(cur)
      if (up === cur) return path
      rest.push(relative(up, cur))
      cur = up
    }
  }
}

/**
 * Resolves a path for the scoped tools: relative paths are relative to the output folder. Returns
 * the full path, or an error when it is outside every allowed root (links included).
 */
export async function resolveScoped(input: unknown, roots: string[], base: string): Promise<string> {
  if (typeof input !== 'string' || !input.trim()) throw new Error('A path is required.')
  const raw = input.trim().replace(/^["']|["']$/g, '')
  const full = isAbsolute(raw) ? expandPath(raw) : resolve(base, raw)
  await refuseNetworkLinks(full)
  const real = await realish(full)
  for (const root of roots) {
    const r = resolve(root)
    if (isInside(r, full) && isInside(await realish(r), real)) return full
  }
  throw new Error(`"${input}" is outside the output folder (${base}). Use a path inside it, such as "src/main.c".`)
}

export async function writeFile(args: { path?: unknown; content?: unknown; append?: unknown }, scope: FileToolScope): Promise<{ text: string; isError: boolean }> {
  let full: string
  try {
    full = await resolveScoped(args.path, [scope.writeRoot], resolve(scope.writeRoot))
  } catch (e) {
    return { text: (e as Error).message, isError: true }
  }
  if (typeof args.content !== 'string') return { text: 'content must be text.', isError: true }
  if (args.content.length > MAX_WRITE_CHARS) return { text: `That is ${args.content.length.toLocaleString('en-US')} characters; write at most ${MAX_WRITE_CHARS.toLocaleString('en-US')} per call (use append for the rest).`, isError: true }
  if (full === resolve(scope.writeRoot)) return { text: 'Give a file name, not the output folder itself.', isError: true }
  // The output folder may sit next to (or around) the target; never overwrite what is being analysed,
  // also not through another name for it (a junction or link, or a short name like TARGET~1).
  if (scope.target) {
    const target = resolve(scope.target)
    if (isInside(target, full) || isInside(await realish(target), await realish(full))) {
      return { text: 'That path is part of the target being analysed; write the clone somewhere else in the output folder.', isError: true }
    }
  }
  try {
    await fs.mkdir(dirname(full), { recursive: true })
    const st = await fs.stat(full).catch(() => null)
    if (st?.isDirectory()) return { text: `"${full}" is a folder.`, isError: true }
    if (args.append === true) await appendText(full, args.content)
    else await fs.writeFile(full, args.content, 'utf8')
    const size = (await fs.stat(full)).size
    const lines = args.content.split('\n').length
    return { text: `${args.append === true ? 'Added' : 'Wrote'} ${lines} line${lines === 1 ? '' : 's'} ${args.append === true ? 'to' : 'in'} ${relative(resolve(scope.writeRoot), full)} (now ${formatSize(size)}).`, isError: false }
  } catch (e) {
    return { text: explain(e, full), isError: true }
  }
}

export async function readFile(args: { path?: unknown; offset?: unknown; limit?: unknown }, scope: FileToolScope): Promise<{ text: string; isError: boolean }> {
  let full: string
  try {
    const target = resolve(scope.target)
    const st = await fs.stat(target).catch(() => null)
    // A target that is a file: its own folder is readable (config files and resources next to it).
    const targetRoot = st && !st.isDirectory() ? dirname(target) : target
    full = await resolveScoped(args.path, [scope.writeRoot, ...(scope.target ? [targetRoot] : [])], resolve(scope.writeRoot))
  } catch (e) {
    return { text: (e as Error).message, isError: true }
  }
  try {
    const st = await fs.stat(full)
    if (st.isDirectory()) return { text: `"${full}" is a folder; use list_directory.`, isError: true }
    if (st.size > MAX_READ_BYTES) return { text: `"${full}" is ${formatSize(st.size)}, too big to read as text; use the REA tools.`, isError: true }
    const buf = await fs.readFile(full)
    if (looksBinary(buf.subarray(0, 8000))) return { text: `"${full}" is a binary file; use the REA tools for it.`, isError: true }
    const lines = decodeText(buf).split(/\r?\n/)
    const offset = clampInt(args.offset, 1, 1, Math.max(1, lines.length))
    const limit = clampInt(args.limit, 400, 1, 2000)
    const part = lines.slice(offset - 1, offset - 1 + limit)
    const end = offset - 1 + part.length
    const head = lines.length > part.length ? `${full} (lines ${offset}-${end} of ${lines.length})\n` : `${full}\n`
    return { text: head + part.map((l, i) => `${String(offset + i).padStart(5)}  ${l}`).join('\n'), isError: false }
  } catch (e) {
    return { text: explain(e, full), isError: true }
  }
}

/** What the main process hands the file tools: the reader that parses PDFs off the main thread (none = no PDF reading). */
export interface FileToolDeps {
  pdf?: PdfReader
  /** Returns a loaded skill's text by name (none = no skills). It never reads anything but the skills the app holds. */
  skills?: { load(name: unknown): Promise<{ text: string; isError: boolean }> }
  /** The web tools' settings and key (0.77.0); without them web_search and fetch_url answer that they are off. */
  web?: WebToolDeps
  /** The Python sandbox (0.78.0); without it run_python answers that it is off. */
  python?: PythonDeps
}

/** Where the built grep worker file is (set by the main process at start-up). */
let grepWorkerPath: string | undefined
export function setGrepWorkerPath(path: string | undefined): void {
  grepWorkerPath = path
}

export function runFileTool(
  name: string,
  args: Record<string, unknown>,
  signal?: AbortSignal,
  scope?: FileToolScope,
  deps: FileToolDeps = {}
): Promise<{ text: string; isError: boolean }> {
  const web = runWebTool(name, args, deps.web, signal)
  if (web) return web
  const py = runPythonTool(name, args, deps.python, signal)
  if (py) return py
  if (name === 'list_directory') return listDirectory(args)
  if (name === 'find_files') return findFiles(args, signal)
  // In the app grep runs in a worker thread (a slow regular expression must not freeze the window); without a path, here.
  if (name === 'grep') return grepWorkerPath ? runGrepInWorker(args, signal, { workerPath: grepWorkerPath }) : grepFiles(args, signal)
  if (name === 'load_skill') return deps.skills ? deps.skills.load(args.name) : Promise.resolve({ text: 'No skills are available.', isError: true })
  if (name === 'read_pdf') {
    let full: string
    try {
      full = expandPath(args.path)
    } catch (e) {
      return Promise.resolve({ text: (e as Error).message, isError: true })
    }
    return readPdfTool(full, args, deps.pdf, signal)
  }
  if (SCOPED_FILE_TOOLS.has(name) && !scope?.writeRoot) return Promise.resolve({ text: `${name} only works in a clone session.`, isError: true })
  // A pasted path may keep its quotes; "C:\app" in quotes resolves as a relative path, and the
  // guard against writing to the target would then miss it.
  const clean = scope && { ...scope, writeRoot: unquotePath(scope.writeRoot), ...(scope.target ? { target: unquotePath(scope.target) } : {}) }
  if (name === 'write_file') return writeFile(args, clean!)
  if (name === 'read_file') return readFile(args, clean!)
  return Promise.resolve({ text: `Unknown tool "${name}".`, isError: true })
}
