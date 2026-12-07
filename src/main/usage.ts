import { cleanUsage, mergeUsage, recordUse, type Usage } from '@shared/usage'
import { readLocked, writeJson } from './store'

/** Parses what a usage.json holds. A file that is not JSON, or not an object, is an empty record. */
function parseUsage(text: string, now: number): Usage {
  try {
    return cleanUsage(JSON.parse(text), now)
  } catch {
    return {}
  }
}

/**
 * The record of when each app was last started (usage.json). A launch is never held up or failed by it: `record`
 * changes memory at once and every error of the write is swallowed.
 *
 * A file that exists but can't be read (an antivirus or sync tool holds it) is not overwritten with less: memory
 * starts empty, the starts pile up there, and before each write the file is tried again. Once it reads, the two are
 * joined and written. A `clear` made in that time drops the file's old entries at that join.
 */
export class UsageStore {
  private memory: Usage = {}
  /** The file exists but could not be read, so what is in memory is only what happened since. */
  private locked = false
  /** `clear` was called while locked: the file's old entries must not come back at the join. */
  private dropFile = false
  /** The join brought back starts from the file that nobody has been told about yet (see `record`). */
  private joined = false
  /** The last write started; every write waits for the one before it. Never rejects. */
  private tail: Promise<void> = Promise.resolve()

  constructor(
    private readonly file: string,
    private readonly now: () => number = Date.now
  ) {}

  /** Reads the file. Never rejects. */
  async init(): Promise<void> {
    try {
      const text = await readLocked(this.file)
      this.memory = parseUsage(text, this.now())
    } catch (e) {
      this.memory = {}
      this.locked = (e as NodeJS.ErrnoException)?.code !== 'ENOENT'
    }
  }

  lastUsed(id: string): number | null {
    const entry = Object.prototype.hasOwnProperty.call(this.memory, id) ? this.memory[id] : undefined
    return entry ? entry.last : null
  }

  /** A copy. */
  all(): Usage {
    return mergeUsage({}, this.memory)
  }

  /**
   * One more start of `id`. Memory is updated before this returns; the promise is for the write and never rejects.
   * It gives true when that write brought back older starts from a file that could not be read before: what
   * `lastUsed` answers has then changed for other apps too, so whoever shows the times must fetch them again.
   */
  record(id: string): Promise<boolean> {
    this.memory = recordUse(this.memory, id, this.now())
    const told = (): boolean => {
      const joined = this.joined
      this.joined = false
      return joined
    }
    // Also after a write that failed: the join happens before the write, so memory may hold the file's starts already.
    return this.enqueue().then(told, told)
  }

  /** Forgets everything. Memory is emptied before this returns; the promise rejects if the file could not be written. */
  clear(): Promise<void> {
    this.memory = {}
    if (this.locked) this.dropFile = true
    return this.enqueue()
  }

  /** Resolves when every write started so far has finished, well or not. Never rejects. */
  flush(): Promise<void> {
    return this.tail
  }

  private enqueue(): Promise<void> {
    const run = this.tail.then(() => this.write())
    this.tail = run.catch(() => undefined)
    return run
  }

  private async write(): Promise<void> {
    if (this.locked) {
      let text: string
      try {
        text = await readLocked(this.file)
      } catch (e) {
        if ((e as NodeJS.ErrnoException)?.code !== 'ENOENT') throw e // still can't be read: write nothing
        text = ''
      }
      if (!this.dropFile) {
        const file = parseUsage(text, this.now())
        this.memory = mergeUsage(file, this.memory)
        if (Object.keys(file).length > 0) this.joined = true
      }
      this.locked = false
      this.dropFile = false
    }
    await writeJson(this.file, this.memory)
  }
}
