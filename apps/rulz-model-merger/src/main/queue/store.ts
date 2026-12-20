// <userData>/queue.json: the queue's entries and its one setting. Written with tmp + rename, one write after the other.
// A file that is missing is an empty queue. A file that cannot be read as a queue is renamed to
// queue.damaged-<time>.json (never deleted) and the queue starts empty. A file of a newer format version is not read and not
// overwritten: the app says so and refuses to add jobs. Only a missing file (ENOENT) means "not there"; any other read error
// is reported, never treated as empty.
import { mkdir, readFile, rename, unlink, writeFile } from 'node:fs/promises'
import { dirname } from 'node:path'
import { QUEUE_VERSION, type QueueFile } from '@shared/queue'
import { withoutBom } from './validate'

export const NEWER_QUEUE_TEXT = 'The queue file was saved by a newer version of the app, so it is not read or changed. Update the app to use the queue.'

export interface QueueLoad {
  /** What the file held, or null when it is missing, damaged or newer. */
  file: QueueFile | null
  /** Tell the user (a damaged file was set aside, the file could not be read). */
  notice: string | null
  /** The file is of a newer version: adding and changing jobs is refused. */
  locked: string | null
}

const isObj = (v: unknown): v is Record<string, unknown> => v !== null && typeof v === 'object' && !Array.isArray(v)

export class QueueStore {
  private seq = 0
  private chain: Promise<void> = Promise.resolve()
  private locked = false

  constructor(
    private readonly file: string,
    private readonly now: () => number = Date.now
  ) {}

  async load(): Promise<QueueLoad> {
    let text: string
    try {
      text = await readFile(this.file, 'utf8')
    } catch (e) {
      if ((e as NodeJS.ErrnoException).code === 'ENOENT') return { file: null, notice: null, locked: null }
      // Unreadable (permissions, a folder in the way): not touched, and not written over either.
      this.locked = true
      const message = `The queue file could not be read (${(e as Error).message}), so the queue is not used.`
      return { file: null, notice: null, locked: message }
    }
    let raw: unknown
    try {
      raw = JSON.parse(withoutBom(text))
    } catch {
      return this.setAside('The queue file was damaged')
    }
    // The version first: a newer version may have another shape, which is not damage.
    if (isObj(raw) && typeof raw.version === 'number' && raw.version > QUEUE_VERSION) {
      this.locked = true
      return { file: null, notice: null, locked: NEWER_QUEUE_TEXT }
    }
    if (!isObj(raw) || typeof raw.version !== 'number' || !Number.isInteger(raw.version) || raw.version < 1 || !Array.isArray(raw.entries)) {
      return this.setAside('The queue file was damaged')
    }
    return { file: { version: raw.version, stopOnFailure: raw.stopOnFailure !== false, entries: raw.entries }, notice: null, locked: null }
  }

  private async setAside(what: string): Promise<QueueLoad> {
    const name = this.file.replace(/\.json$/i, '') + `.damaged-${this.now()}.json`
    try {
      await rename(this.file, name)
      return { file: null, notice: `${what}. It was kept as ${name} and the queue starts empty.`, locked: null }
    } catch (e) {
      // It could not be moved: leave it alone and do not write over it.
      this.locked = true
      return { file: null, notice: null, locked: `${what}, and it could not be set aside (${(e as Error).message}), so the queue is not used.` }
    }
  }

  /** Writes the file after the writes before it. Rejects when the write fails (the caller keeps going in memory). Refuses to
   *  write over a file that was not read as a queue. */
  save(body: Pick<QueueFile, 'stopOnFailure' | 'entries'>): Promise<void> {
    const text = `${JSON.stringify({ version: QUEUE_VERSION, app: 'RulZ Model Merger', stopOnFailure: body.stopOnFailure, entries: body.entries })}\n`
    const run = this.chain.then(async () => {
      if (this.locked) throw new Error('The queue file is not changed because it could not be read as a queue.')
      await mkdir(dirname(this.file), { recursive: true })
      const tmp = `${this.file}.${process.pid}.${++this.seq}.tmp`
      try {
        await writeFile(tmp, text, 'utf8')
        await rename(tmp, this.file)
      } catch (e) {
        await unlink(tmp).catch(() => undefined)
        throw e
      }
    })
    this.chain = run.then(
      () => undefined,
      () => undefined
    )
    return run
  }

  /** Resolves when every write handed over so far has ended (well or not). */
  whenIdle(): Promise<void> {
    return this.chain
  }
}
