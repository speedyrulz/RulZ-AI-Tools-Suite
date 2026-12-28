// The saved practice runs (batch runs, coding practice runs): one JSON file each, read once and written in turn.
import { readJson, writeJsonAtomic } from '../util/jsonFile'

/** What parse() gets when there is no file yet. */
export const MISSING = Symbol('missing')

/** Saved runs, newest first, in one JSON file. Writes are queued so two saves cannot overwrite each other. */
export abstract class RunStore<T extends { id: string; createdAt: number }> {
  protected runs: T[] = []
  private loaded: Promise<void> | null = null
  private queue: Promise<unknown> = Promise.resolve()
  /** The save that has not begun yet: it writes the runs as they are when it begins, so newer changes need none of their own. */
  private waiting: Promise<void> | null = null

  constructor(
    private readonly path: string,
    private readonly maxRuns: number
  ) {}

  /** The runs in the file's content (MISSING when there is no file). Nothing runs when it is first read: a run still marked so was cut off. */
  protected abstract parse(raw: unknown): T[]
  /** What the file holds for the runs as they are now. */
  protected abstract content(): unknown

  /** Reads the file once (one that can't be parsed is moved aside by readJson). */
  load(): Promise<void> {
    this.loaded ??= readJson<unknown>(this.path, MISSING).then(
      (raw) => {
        this.runs = this.parse(raw).sort((a, b) => b.createdAt - a.createdAt)
      },
      (err: unknown) => {
        // A failed read isn't kept: the next call reads the file again instead of failing until restart.
        this.loaded = null
        throw err
      }
    )
    return this.loaded
  }

  /** The runs as they are now (call load() first). */
  list(): T[] {
    return this.runs
  }

  get(id: string): T | undefined {
    return this.runs.find((r) => r.id === id)
  }

  /** Adds or replaces a run in memory at once and saves it; the promise ends when it is on disk. */
  put(run: T): Promise<void> {
    const runs = this.runs.filter((r) => r.id !== run.id)
    runs.push(run)
    runs.sort((a, b) => b.createdAt - a.createdAt)
    this.runs = runs.slice(0, this.maxRuns)
    return this.write()
  }

  remove(id: string): Promise<void> {
    this.runs = this.runs.filter((r) => r.id !== id)
    return this.write()
  }

  protected write(): Promise<void> {
    if (this.waiting) return this.waiting
    const next = this.queue
      .catch(() => undefined)
      .then(() => {
        this.waiting = null
        return writeJsonAtomic(this.path, this.content(), { compact: true })
      })
    this.waiting = next
    this.queue = next
    return next
  }

  /** Waits for queued saves (tests, quitting). */
  flush(): Promise<void> {
    return this.queue.then(
      () => undefined,
      () => undefined
    )
  }
}
