// Keeps the computer from going to sleep by itself while there is work (a task, a practice batch, coding practice), or
// all the time phone access is on when the owner chose that. The display may still turn off. The queue has a blocker of
// its own (agent/queue.ts), which also covers the moment between two requests; two blockers side by side do no harm.
import type { SleepBlocker } from './agent/queue'

export class KeepAwake {
  private blockId: number | null = null
  /** The last start failed: it is tried again at every sync, but logged once (sync runs for every broadcast). */
  private failed = false

  constructor(
    private readonly sleep: SleepBlocker,
    /** Whether the computer has to stay awake right now. A few plain checks: it is asked at every broadcast. */
    private readonly wanted: () => boolean
  ) {}

  get held(): boolean {
    return this.blockId !== null
  }

  /** Takes or lets go of the one blocker. Never throws: it runs among the broadcast's listeners, and those after it must still be told. */
  sync(): void {
    let want: boolean
    try {
      want = this.wanted()
    } catch (e) {
      console.error('[awake] could not tell whether to keep the computer awake:', e)
      return
    }
    if (want && this.blockId === null) {
      try {
        this.blockId = this.sleep.start()
        this.failed = false
      } catch (e) {
        if (!this.failed) console.error('[awake] could not keep the computer awake:', e)
        this.failed = true
      }
    } else if (!want && this.blockId !== null) {
      const id = this.blockId
      this.blockId = null
      try {
        this.sleep.stop(id)
      } catch {
        // Already gone.
      }
    }
  }
}
