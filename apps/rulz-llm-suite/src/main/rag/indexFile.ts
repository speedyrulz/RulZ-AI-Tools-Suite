// The index file of a document folder: one JSON document with a line per file, so that a big one is written and read in
// pieces (parsing 60 MB in one go stops the whole app for a few tenths of a second), and with the date and size of every
// file on its first line, so that an unchanged folder is recognised without reading the rest.
import { promises as fs } from 'node:fs'

export interface StoredChunk {
  text: string
  line0?: number
  line1?: number
  page?: number
}

export interface StoredFile {
  mtimeMs: number
  size: number
  chunks: StoredChunk[]
  /** An Office file of which only the start was read. */
  cut?: boolean
}

export interface IndexFile {
  version: number
  model: string
  dim: number
  files: Record<string, StoredFile>
  skipped: number
  /** Files without any text (a scanned PDF, say), so they are not read again at every update. */
  empty?: Record<string, { mtimeMs: number; size: number; skipped: boolean }>
  /** How text files were decoded (TEXT_READING in service.ts); absent in an index of 0.107.1 or older. */
  reading?: number
}

/** The first line: everything but the files, with the number of chunks and each file's date and size. */
export type IndexHead = Omit<IndexFile, 'files'> & { chunks: number; stamps: Record<string, [mtimeMs: number, size: number]> }

/** How the first line ends. An index of 0.95.4 or older is a single line and does not have it. */
const HEAD_END = ',"files":{'
const TAIL = '\n}}'
const NEWLINE = 10
const COMMA = 44
const WRITE_CHARS = 1 << 20
const HEAD_READ = 1 << 18
/** Twenty thousand files with long names stay well under this. */
const MAX_HEAD = 1 << 25
const SLICE_MS = 8

export async function writeIndex(path: string, index: IndexFile): Promise<void> {
  const { files, ...rest } = index
  const entries = Object.entries(files)
  const head: IndexHead = {
    ...rest,
    chunks: entries.reduce((n, [, f]) => n + f.chunks.length, 0),
    stamps: Object.fromEntries(entries.map(([rel, f]) => [rel, [f.mtimeMs, f.size]]))
  }
  const fh = await fs.open(path, 'w')
  try {
    let out = `${JSON.stringify(head).slice(0, -1)}${HEAD_END}\n`
    for (const [i, [rel, f]] of entries.entries()) {
      out += `${i ? ',\n' : ''}${JSON.stringify(rel)}:${JSON.stringify(f)}`
      if (out.length < WRITE_CHARS) continue
      await fh.writeFile(out)
      out = ''
    }
    await fh.writeFile(`${out}${TAIL}`)
    // On the disk before it gets its name: readHead looks at the ends of the file only.
    await fh.sync()
  } finally {
    await fh.close()
  }
}

/** Parses an index file, letting other work in between. `stamped`: it has the first line that readHead needs. Throws when it is damaged. */
export async function parseIndex(buf: Buffer): Promise<{ index: IndexFile; stamped: boolean }> {
  let nl = buf.indexOf(NEWLINE)
  const first = nl > 0 ? buf.toString('utf8', 0, nl) : ''
  if (!first.endsWith(HEAD_END)) return { index: JSON.parse(buf.toString('utf8')) as IndexFile, stamped: false }
  const { stamps: _stamps, chunks: _chunks, ...index } = JSON.parse(`${first}}}`) as IndexHead & IndexFile
  let since = performance.now()
  for (;;) {
    const from = nl + 1
    nl = buf.indexOf(NEWLINE, from)
    if (nl < 0) break
    const end = buf[nl - 1] === COMMA ? nl - 1 : nl
    if (end > from) Object.assign(index.files, JSON.parse(`{${buf.toString('utf8', from, end)}}`))
    if (performance.now() - since > SLICE_MS) {
      await new Promise((r) => setImmediate(r))
      since = performance.now()
    }
  }
  if (buf.toString('utf8', buf.length - TAIL.length) !== TAIL) throw new SyntaxError('The index file is cut off.')
  return { index, stamped: true }
}

/** Only the first line; null when there is no index, one without it, or one that is cut off. */
export async function readHead(path: string): Promise<IndexHead | null> {
  const fh = await fs.open(path, 'r').catch(() => null)
  if (!fh) return null
  try {
    const end = Buffer.alloc(TAIL.length)
    const { size } = await fh.stat()
    await fh.read(end, 0, end.length, Math.max(0, size - end.length))
    if (end.toString('utf8') !== TAIL) return null
    const parts: Buffer[] = []
    for (let at = 0; at < MAX_HEAD; ) {
      const b = Buffer.alloc(HEAD_READ)
      const { bytesRead } = await fh.read(b, 0, b.length, at)
      if (!bytesRead) return null
      at += bytesRead
      const got = b.subarray(0, bytesRead)
      const nl = got.indexOf(NEWLINE)
      parts.push(nl < 0 ? got : got.subarray(0, nl))
      if (nl < 0) continue
      const first = Buffer.concat(parts).toString('utf8')
      if (!first.endsWith(HEAD_END)) return null
      const { files: _files, ...head } = JSON.parse(`${first}}}`) as IndexHead & IndexFile
      return head
    }
    return null
  } catch {
    return null
  } finally {
    await fh.close()
  }
}
