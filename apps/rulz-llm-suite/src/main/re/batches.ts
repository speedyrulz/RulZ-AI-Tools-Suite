// Saved practice batch runs (the scoreboard), one JSON file in the app's data folder.
import { clampScale } from '@shared/adapters'
import { cleanBatchRun, settleRun, type BatchRun } from '@shared/batch'
import { readJson, writeJsonAtomic } from '../util/jsonFile'

/**
 * cleanBatchRun (shared) doesn't keep the adapters a run recorded; they are cleaned and put back
 * here: at most 16 {name, scale} entries, anything else dropped.
 */
export function cleanRun(raw: unknown): BatchRun | null {
  const run = cleanBatchRun(raw)
  if (!run) return null
  const adapters = cleanAdapters((raw as { adapters?: unknown }).adapters)
  const out = adapters.length ? { ...run, adapters } : run
  if (!out.models) return out
  // A run with several models records each model's adapters the same way.
  const rawModels = (raw as { models?: unknown }).models
  const list = Array.isArray(rawModels) ? (rawModels as ({ modelId?: unknown; adapters?: unknown } | null)[]) : []
  return {
    ...out,
    models: out.models.map((m) => {
      const own = cleanAdapters(list.find((x) => x?.modelId === m.modelId)?.adapters)
      return own.length ? { ...m, adapters: own } : m
    })
  }
}

function cleanAdapters(list: unknown): { name: string; scale: number }[] {
  return Array.isArray(list)
    ? list
        .flatMap((a: { name?: unknown; scale?: unknown } | null) =>
          typeof a?.name === 'string' && a.name && typeof a.scale === 'number' && Number.isFinite(a.scale)
            ? [{ name: a.name.slice(0, 200), scale: clampScale(a.scale) }]
            : []
        )
        .slice(0, 16)
    : []
}

/** Older runs beyond this are dropped when a new one is saved. */
export const MAX_BATCH_RUNS = 200

export class BatchStore {
  private runs: BatchRun[] | null = null
  /** Reads, saves and deletes run one after another, so two saves cannot write each other's list away. */
  private queue: Promise<unknown> = Promise.resolve()

  constructor(
    private readonly path: string,
    private readonly maxRuns = MAX_BATCH_RUNS
  ) {}

  private enqueue<T>(fn: () => Promise<T>): Promise<T> {
    const next = this.queue.catch(() => undefined).then(fn)
    this.queue = next
    return next
  }

  private async load(): Promise<BatchRun[]> {
    if (!this.runs) {
      const raw = await readJson<unknown>(this.path, [])
      const list = Array.isArray(raw) ? raw : []
      // Nothing is running when the file is first read: a run still marked so was cut off.
      this.runs = list.flatMap((r) => {
        const run = cleanRun(r)
        return run ? [settleRun(run)] : []
      })
    }
    return this.runs
  }

  /** Which run the practice pool is running now (if any); the list leaves it as it is. */
  private activeId: () => string | null = () => null

  setActive(fn: () => string | null): void {
    this.activeId = fn
  }

  /**
   * Newest first. A run still marked running here was cut off (the app closed or crashed), except the one
   * the pool is running now: a window that reloads asks for the list too and must not stop that run.
   */
  list(): Promise<BatchRun[]> {
    return this.enqueue(async () => {
      const active = this.activeId()
      this.runs = (await this.load()).map((r) => (r.id === active ? r : settleRun(r)))
      return [...this.runs].sort((a, b) => b.createdAt - a.createdAt)
    })
  }

  /** One run as saved; undefined if there is none. */
  async get(id: string): Promise<BatchRun | undefined> {
    return this.enqueue(async () => (await this.load()).find((r) => r.id === id))
  }

  save(raw: unknown): Promise<void> {
    return this.enqueue(async () => {
      const run = cleanRun(raw)
      if (!run) throw new Error('Not a batch run.')
      const runs = (await this.load()).filter((r) => r.id !== run.id)
      runs.push(run)
      runs.sort((a, b) => b.createdAt - a.createdAt)
      this.runs = runs.slice(0, this.maxRuns)
      // Without indentation: every step of a run writes the whole list again.
      await writeJsonAtomic(this.path, this.runs, true)
    })
  }

  delete(id: string): Promise<void> {
    return this.enqueue(async () => {
      const runs = await this.load()
      if (!runs.some((r) => r.id === id)) return
      this.runs = runs.filter((r) => r.id !== id)
      await writeJsonAtomic(this.path, this.runs, true)
    })
  }
}
