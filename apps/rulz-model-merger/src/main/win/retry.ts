// File operations that wait a moment when Windows reports a file as locked. A file another program holds open (a
// virus scanner, the search indexer, a ComfyUI that has not let go of its output yet) cannot be deleted or renamed for
// a short while: unlink and rename then fail with EBUSY, EPERM or EACCES.
import { randomBytes } from 'node:crypto'
import { promises as fs } from 'node:fs'
import { dirname, win32 } from 'node:path'

/** Error codes that mean "locked by another program right now" on Windows. */
export const LOCK_CODES: ReadonlySet<string> = new Set(['EBUSY', 'EPERM', 'EACCES'])

export interface RetryOptions {
  /** Tries in all. Default 10. */
  attempts?: number
  /** Wait between tries. Default 300 ms. */
  delayMs?: number
  /** Test hook. */
  sleep?: (ms: number) => Promise<void>
  /** More error codes (besides LOCK_CODES) that count as "try again in a moment". */
  also?: readonly string[]
}

const realSleep = (ms: number): Promise<void> => new Promise((r) => setTimeout(r, ms))

export function isLockError(e: unknown): boolean {
  const code = (e as NodeJS.ErrnoException | null)?.code
  return typeof code === 'string' && LOCK_CODES.has(code)
}

/** Runs `fn`; while it fails with a lock error, waits and tries again (about 3 s in all). Other errors are thrown at once. */
export async function retryOnLock<T>(fn: () => Promise<T>, opts: RetryOptions = {}): Promise<T> {
  const attempts = Math.max(1, opts.attempts ?? 10)
  const sleep = opts.sleep ?? realSleep
  for (let i = 1; ; i++) {
    try {
      return await fn()
    } catch (e) {
      const code = (e as NodeJS.ErrnoException | null)?.code
      if (i >= attempts || !(isLockError(e) || (typeof code === 'string' && opts.also?.includes(code)))) throw e
      await sleep(opts.delayMs ?? 300)
    }
  }
}

/**
 * Removes an (empty) folder; a missing folder counts as removed. Retried while it is locked, and while it reports
 * ENOTEMPTY: on Windows a file that was just deleted can stay "delete pending" for a moment (a virus scanner or the
 * indexer holds it open), and the folder cannot go before it does. A few tries only (6, 250 ms apart): a folder that
 * still holds a file of someone else is not worth a long wait.
 */
export async function rmdirWithRetry(path: string, opts?: RetryOptions): Promise<void> {
  await retryOnLock(
    async () => {
      try {
        await fs.rmdir(path)
      } catch (e) {
        if ((e as NodeJS.ErrnoException).code !== 'ENOENT') throw e
      }
    },
    { attempts: 6, delayMs: 250, ...opts, also: ['ENOTEMPTY'] }
  )
}

/** Deletes a file; a missing file counts as deleted. */
export async function unlinkWithRetry(path: string, opts?: RetryOptions): Promise<void> {
  await retryOnLock(async () => {
    try {
      await fs.unlink(path)
    } catch (e) {
      if ((e as NodeJS.ErrnoException).code !== 'ENOENT') throw e
    }
  }, opts)
}

/** fs.rename with retries. Note: on Windows a rename replaces an existing target. */
export async function renameWithRetry(from: string, to: string, opts?: RetryOptions): Promise<void> {
  await retryOnLock(() => fs.rename(from, to), opts)
}

/**
 * Writes a file atomically: a temp file next to it, then a rename over the old one (with retries, so a reader that
 * holds the old file open for a moment does not make the write fail). The temp file is removed when anything fails.
 */
export async function writeFileAtomic(file: string, data: string | Uint8Array, opts?: RetryOptions & { encoding?: BufferEncoding }): Promise<void> {
  await fs.mkdir(dirname(file), { recursive: true })
  const tmp = win32.join(dirname(file), `.${win32.basename(file)}.${process.pid}.${randomBytes(4).toString('hex')}.tmp`)
  try {
    await fs.writeFile(tmp, data, typeof data === 'string' ? { encoding: opts?.encoding ?? 'utf8' } : undefined)
    await renameWithRetry(tmp, file, opts)
  } catch (e) {
    await fs.rm(tmp, { force: true }).catch(() => undefined)
    throw e
  }
}
