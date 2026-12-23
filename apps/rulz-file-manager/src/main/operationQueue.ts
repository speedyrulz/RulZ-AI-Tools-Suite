// One copy, move or recycle at a time; the others wait (docs/design.md).
import { randomUUID } from 'node:crypto'
import type { OperationProgress, OperationResult } from '@shared/types'
import type { Reporter } from './operations'

export interface QueueDeps {
  /** Tells one window how its operation is doing; null when it has none any more. */
  send: (owner: number, progress: OperationProgress | null) => void
  now?: () => number
}

type Work = (report: Reporter) => Promise<OperationResult>

interface Item {
  owner: number
  progress: OperationProgress
  stop: AbortController
}

const EVERY_MS = 100

export class OperationQueue {
  private readonly items: Item[] = []
  private last: Promise<unknown> = Promise.resolve()

  constructor(private readonly deps: QueueDeps) {}

  /** True while something runs or waits. */
  get busy(): boolean {
    return this.items.length > 0
  }

  run(owner: number, kind: OperationProgress['kind'], target: string | null, work: Work): Promise<OperationResult> {
    const item: Item = {
      owner,
      stop: new AbortController(),
      progress: { id: randomUUID(), kind, target, current: '', doneFiles: 0, totalFiles: 0, doneBytes: 0, totalBytes: null }
    }
    this.items.push(item)
    // a waiting operation is shown too (nothing done yet), unless the window already shows an earlier one
    if (this.shown(owner) === item) this.deps.send(owner, { ...item.progress })
    const result = this.last.then(() => this.start(item, work))
    this.last = result.catch(() => undefined)
    return result
  }

  private shown(owner: number): Item | undefined {
    return this.items.find((i) => i.owner === owner)
  }

  private async start(item: Item, work: Work): Promise<OperationResult> {
    const now = this.deps.now ?? Date.now
    let sent = Number.NEGATIVE_INFINITY
    try {
      if (item.stop.signal.aborted) return { created: [], problems: [], cancelled: true }
      return await work({
        signal: item.stop.signal,
        progress: (change) => {
          Object.assign(item.progress, change)
          if (now() - sent < EVERY_MS && !('totalBytes' in change)) return
          sent = now()
          this.deps.send(item.owner, { ...item.progress })
        }
      })
    } finally {
      this.items.splice(this.items.indexOf(item), 1)
      const next = this.shown(item.owner)
      this.deps.send(item.owner, next ? { ...next.progress } : null)
    }
  }

  /** Only the window that started an operation can stop it. */
  cancel(owner: number, id: string): void {
    this.items.find((i) => i.owner === owner && i.progress.id === id)?.stop.abort()
  }

  cancelAll(): void {
    for (const item of this.items) item.stop.abort()
  }

  /** Resolves when nothing runs or waits any more. */
  async idle(): Promise<void> {
    while (this.busy) await this.last
  }
}
