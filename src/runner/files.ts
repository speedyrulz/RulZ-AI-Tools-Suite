import { createHash } from 'node:crypto'
import {
  appendFileSync, closeSync, createReadStream, existsSync, fsyncSync, mkdirSync, openSync, readdirSync, readFileSync, readSync, renameSync, rmSync,
  statSync, writeFileSync
} from 'node:fs'

// Files are read and written without waiting in between: the runner does one thing at a time, and nothing else can see it
// halfway. Only the SHA-256 of the results, which may be large, is worked out in the background.

const TRIES = 5
const pause = new Int32Array(new SharedArrayBuffer(4))

/** Does it again a few times while another program (an antivirus, a sync tool, the window) has the file open. */
function steady<T>(act: () => T): T {
  for (let n = 1; ; n++) {
    try {
      return act()
    } catch (e) {
      if (n >= TRIES || !['EPERM', 'EBUSY', 'EACCES'].includes((e as NodeJS.ErrnoException).code ?? '')) throw e
      Atomics.wait(pause, 0, 0, 40 * n)
    }
  }
}

/** Everything the runner writes goes through this, so that a test can end it between any two writes. */
export interface Disk {
  /** Written beside its place, flushed to the disk, then renamed: never half there. */
  writeJson(file: string, data: unknown): void
  append(file: string, text: string): void
  touch(file: string): void
  /** No error when it is not there. */
  remove(file: string): void
  mkdir(dir: string): void
}

export const realDisk: Disk = {
  writeJson(file, data) {
    const part = `${file}.tmp`
    const text = JSON.stringify(data, null, 1)
    const fd = steady(() => openSync(part, 'w'))
    try {
      writeFileSync(fd, text)
      fsyncSync(fd)
    } finally {
      closeSync(fd)
    }
    steady(() => renameSync(part, file))
  },
  append: (file, text) => steady(() => appendFileSync(file, text, 'utf8')),
  touch: (file) => steady(() => writeFileSync(file, '')),
  remove: (file) => steady(() => rmSync(file, { force: true })),
  mkdir: (dir) => void mkdirSync(dir, { recursive: true })
}

/** The JSON value in a file; undefined when there is no such file. Throws when it cannot be read, is too long or is not JSON. */
export function readJson(file: string, maxBytes = 128 * 1024 * 1024): unknown {
  try {
    return steady(() => {
      if (statSync(file).size > maxBytes) throw new Error('The file is too large.')
      return JSON.parse(readFileSync(file, 'utf8')) as unknown
    })
  } catch (e) {
    if (['ENOENT', 'ENOTDIR'].includes((e as NodeJS.ErrnoException).code ?? '')) return undefined
    throw e
  }
}

/** The names in a folder, in order; none when it is not there. */
export function namesIn(dir: string): string[] {
  try {
    return readdirSync(dir).sort()
  } catch {
    return []
  }
}

/** The SHA-256 of a file, in hex. */
export async function hashFile(file: string): Promise<string> {
  const hash = createHash('sha256')
  for await (const chunk of createReadStream(file, { highWaterMark: 1024 * 1024 })) hash.update(chunk as Buffer)
  return hash.digest('hex')
}

export const LOG_MAX = 20 * 1024 * 1024

/** A log that keeps its newest part: full, it goes on with its last half, since the reason of a crash comes last. */
export function logFile(file: string, max = LOG_MAX): (line: string) => void {
  let size = -1
  return (line) => {
    const text = `${line}\n`
    try {
      if (size < 0) size = existsSync(file) ? statSync(file).size : 0
      if (size + Buffer.byteLength(text) > max) {
        const keep = Buffer.alloc(Math.min(size, Math.floor(max / 2)))
        const fd = openSync(file, 'r')
        try {
          readSync(fd, keep, 0, keep.length, size - keep.length)
        } finally {
          closeSync(fd)
        }
        const kept = keep.subarray(keep.indexOf(10) + 1)
        writeFileSync(file, Buffer.concat([Buffer.from('(older lines were removed)\n'), kept]))
        size = statSync(file).size
      }
      appendFileSync(file, text, 'utf8')
      size += Buffer.byteLength(text)
    } catch {
      // A log that cannot be written stops no work.
    }
  }
}
