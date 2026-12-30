// The one state of the app. The window gets a whole copy after a change, at most five times a second.
import type { AppState } from '@shared/types'

const EVERY_MS = 200

export class AppStore {
  private now: AppState
  private timer: NodeJS.Timeout | null = null
  private sentAt = Number.NEGATIVE_INFINITY
  private sentSeq: number

  constructor(
    initial: Omit<AppState, 'seq'>,
    private readonly send: (state: AppState) => void
  ) {
    this.now = { ...initial, seq: 1 }
    this.sentSeq = 0
  }

  get(): AppState {
    return this.now
  }

  update(change: Partial<Omit<AppState, 'seq'>>): void {
    this.now = { ...this.now, ...change, seq: this.now.seq + 1 }
    if (this.timer) return
    const wait = Math.max(0, this.sentAt + EVERY_MS - performance.now())
    this.timer = setTimeout(() => this.flush(), wait)
  }

  /** Sends what the window does not have yet, now. */
  flush(): void {
    if (this.timer) clearTimeout(this.timer)
    this.timer = null
    if (this.sentSeq === this.now.seq) return
    this.sentSeq = this.now.seq
    this.sentAt = performance.now()
    this.send(this.now)
  }

  stop(): void {
    if (this.timer) clearTimeout(this.timer)
    this.timer = null
  }
}
